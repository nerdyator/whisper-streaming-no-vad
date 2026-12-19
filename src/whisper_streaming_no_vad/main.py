"""The service: a streaming WebSocket endpoint, health and capacity.

Run it with `uvicorn whisper_streaming_no_vad.main:create_app --factory`.
"""

import asyncio
import hmac
import logging
import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from whisper_streaming_no_vad import protocol
from whisper_streaming_no_vad.decoder import Decoder, FasterWhisperDecoder, ModelInfo
from whisper_streaming_no_vad.scheduler import Scheduler
from whisper_streaming_no_vad.settings import Settings, get_settings
from whisper_streaming_no_vad.stream import SegmentTooLongError, Stream

_log = logging.getLogger("whisper_streaming_no_vad")
_START_TIMEOUT_S = 10.0


@dataclass(slots=True)
class _State:
    settings: Settings
    scheduler: Scheduler | None = None
    info: ModelInfo | None = None
    load_error: str | None = None
    active: int = 0


def create_app(settings: Settings | None = None, decoder: Decoder | None = None) -> FastAPI:
    """`decoder` replaces the model, for tests and for other engines."""
    settings = settings or get_settings()
    logging.basicConfig(
        level=settings.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    state = _State(settings=settings)

    def use(loaded: Decoder) -> None:
        state.scheduler = Scheduler(loaded)
        state.info = loaded.info

    async def load_model() -> None:
        try:
            loaded = await asyncio.to_thread(_load, settings)
        except Exception as exc:
            state.load_error = type(exc).__name__
            _log.exception("model could not be loaded: %s", settings.model)
            return
        use(loaded)
        _log.info(
            "model loaded: %s on %s (%s)", settings.model, settings.device, settings.compute_type
        )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[None]:
        loading: asyncio.Task[None] | None = None
        if decoder is not None:
            use(decoder)
        elif settings.preload:
            # In the background: the first start downloads the model, which can take minutes.
            loading = asyncio.create_task(load_model())
        yield
        if loading is not None:
            loading.cancel()
        if state.scheduler is not None:
            await state.scheduler.close()

    app = FastAPI(title="Whisper streaming service", version="0.1.0", lifespan=lifespan)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:  # pyright: ignore[reportUnusedFunction]
        return {"status": "ok"}

    @app.get("/capacity")
    async def capacity() -> dict[str, object]:  # pyright: ignore[reportUnusedFunction]
        stats = state.scheduler.stats if state.scheduler else None
        recent = sorted(stats.recent_ms) if stats else []
        return {
            "model": settings.model,
            "device": settings.device,
            "computeType": settings.compute_type,
            "modelLoaded": state.scheduler is not None,
            "maxStreams": settings.max_streams,
            "activeStreams": state.active,
            "availableStreams": max(0, settings.max_streams - state.active),
            "decodesWaiting": stats.waiting if stats else 0,
            "medianDecodeMs": recent[len(recent) // 2] if recent else None,
        }

    @app.websocket("/v1/stream")
    async def stream(ws: WebSocket) -> None:  # pyright: ignore[reportUnusedFunction]
        await ws.accept()
        if not _authorised(ws, settings):
            await _refuse(
                ws, "unauthorized", "Missing or wrong API key.", protocol.CLOSE_UNAUTHORIZED
            )
            return
        scheduler, info = state.scheduler, state.info
        if scheduler is None or info is None:
            await _refuse(
                ws,
                "model_not_loaded",
                "The model is still loading."
                if state.load_error is None
                else "The model failed to load.",
                protocol.CLOSE_AT_CAPACITY,
                retryable=state.load_error is None,
            )
            return
        if state.active >= settings.max_streams:
            await _refuse(
                ws,
                "at_capacity",
                "Every stream is in use.",
                protocol.CLOSE_AT_CAPACITY,
                retryable=True,
            )
            return
        state.active += 1
        stream_id = uuid.uuid4().hex[:12]
        _log.info("stream opened: %s (%d active)", stream_id, state.active)
        try:
            await _serve(ws, stream_id, scheduler, info, settings)
        finally:
            state.active -= 1
            _log.info("stream closed: %s (%d active)", stream_id, state.active)

    return app


def _load(settings: Settings) -> Decoder:
    loaded = FasterWhisperDecoder(settings)
    loaded.warm_up()
    return loaded


def _authorised(ws: WebSocket, settings: Settings) -> bool:
    if not settings.api_key:
        return True
    sent = ws.headers.get("authorization", "")
    return hmac.compare_digest(sent, f"Bearer {settings.api_key}")


async def _refuse(
    ws: WebSocket, code: str, message: str, close_code: int, *, retryable: bool = False
) -> None:
    error = protocol.Error.model_validate(
        {"code": code, "message": message, "retryable": retryable}
    )
    await ws.send_text(error.to_wire())
    await ws.close(close_code)


async def _serve(
    ws: WebSocket, stream_id: str, scheduler: Scheduler, info: ModelInfo, settings: Settings
) -> None:
    async def send(message: protocol.Message) -> None:
        await ws.send_text(message.to_wire())

    try:
        first = await asyncio.wait_for(ws.receive_text(), _START_TIMEOUT_S)
        start = protocol.parse_client_message(first)
        if not isinstance(start, protocol.Start):
            raise ValueError("the first message must be start")
    except (TimeoutError, ValueError, KeyError):
        await _refuse(
            ws,
            "invalid_message",
            "The first message must be a valid start.",
            protocol.CLOSE_PROTOCOL_ERROR,
        )
        return
    except WebSocketDisconnect:
        return

    stream = Stream(stream_id, start, scheduler, settings, send)
    await send(protocol.Ready(model=info.model, device=info.device, compute_type=info.compute_type))
    try:
        while True:
            message = await ws.receive()
            if message["type"] == "websocket.disconnect":
                await stream.abort()
                return
            if (chunk := message.get("bytes")) is not None:
                stream.on_audio(chunk)
                continue
            parsed = protocol.parse_client_message(message.get("text") or "")
            if isinstance(parsed, protocol.SegmentEnd):
                stream.on_segment_end()
            elif isinstance(parsed, protocol.Close):
                await stream.finish()
                await ws.close(1000)
                return
            else:
                raise ValueError("start was already sent")
    except SegmentTooLongError:
        await stream.abort()
        await _refuse(
            ws,
            "segment_too_long",
            f"A segment may not exceed {settings.max_segment_s} s. End segments with segment.end.",
            protocol.CLOSE_PROTOCOL_ERROR,
        )
    except ValueError:
        await stream.abort()
        await _refuse(
            ws, "invalid_message", "Message not understood.", protocol.CLOSE_PROTOCOL_ERROR
        )
    except WebSocketDisconnect:
        await stream.abort()
    except Exception:
        _log.exception("stream failed: %s", stream_id)
        await stream.abort()
