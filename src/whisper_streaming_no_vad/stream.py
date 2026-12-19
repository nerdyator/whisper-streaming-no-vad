"""One client stream: segment buffers, partial cadence, LocalAgreement and finals."""

import asyncio
import contextlib
import logging
import time
from collections.abc import Awaitable, Callable

from whisper_streaming_no_vad import protocol
from whisper_streaming_no_vad.agreement import LocalAgreement
from whisper_streaming_no_vad.decoder import DecodeRequest
from whisper_streaming_no_vad.protocol import BYTES_PER_MS
from whisper_streaming_no_vad.scheduler import Scheduler
from whisper_streaming_no_vad.settings import Settings

_log = logging.getLogger(__name__)

Send = Callable[[protocol.Message], Awaitable[None]]


class SegmentTooLongError(Exception):
    """The client kept sending audio without ending the segment."""


class Stream:
    """The service's side of one stream. It never logs or stores what was said."""

    def __init__(
        self,
        stream_id: str,
        start: protocol.Start,
        scheduler: Scheduler,
        settings: Settings,
        send: Send,
    ) -> None:
        self.id = stream_id
        self._start = start
        self._scheduler = scheduler
        self._settings = settings
        self._send = send
        self._segment = 1  # the segment now receiving audio
        self._audio = bytearray()
        self._odd_byte = b""
        self._agreement = LocalAgreement()
        self._decoded_bytes = 0  # how much of the segment the last partial covered
        self._snapshot_of = (0, 0)  # segment and byte count of the last partial's audio
        self._more_audio = asyncio.Event()
        self._partials: asyncio.Task[None] | None = None
        self._finals: set[asyncio.Task[None]] = set()
        if start.partials:
            self._partials = asyncio.create_task(self._partial_loop())

    # --- from the client -----------------------------------------------------------------

    def on_audio(self, chunk: bytes) -> None:
        data = self._odd_byte + chunk
        if len(data) % 2:
            data, self._odd_byte = data[:-1], data[-1:]
        else:
            self._odd_byte = b""
        self._audio += data
        if len(self._audio) > self._settings.max_segment_s * 1000 * BYTES_PER_MS:
            raise SegmentTooLongError
        self._more_audio.set()

    def on_segment_end(self) -> None:
        """Close the open segment and decode its final. Audio after this is a new segment."""
        segment, audio = self._segment, bytes(self._audio)
        self._segment += 1
        self._audio = bytearray()
        self._odd_byte = b""
        self._agreement = LocalAgreement()
        self._decoded_bytes = 0
        task = asyncio.create_task(self._final(segment, audio))
        self._finals.add(task)
        task.add_done_callback(self._finals.discard)

    async def finish(self) -> None:
        """Wait for the finals in progress, then stop."""
        if self._finals:
            await asyncio.gather(*self._finals, return_exceptions=True)
        await self.abort()

    async def abort(self) -> None:
        tasks = [task for task in (self._partials, *self._finals) if task is not None]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    # --- decoding ------------------------------------------------------------------------

    def _request(self, pcm16: bytes, *, final: bool) -> DecodeRequest:
        return DecodeRequest(
            pcm16=pcm16,
            language=self._start.language,
            prompt=self._start.prompt,
            hotwords=self._start.hotwords,
            final=final,
        )

    async def _final(self, segment: int, audio: bytes) -> None:
        audio_ms = len(audio) // BYTES_PER_MS
        if audio_ms < self._settings.min_segment_ms:
            # Too short to hold a word, and Whisper invents text for clips like this.
            await self._send(
                protocol.Final(segment=segment, text="", audio_ms=audio_ms, decode_ms=0)
            )
            return
        started = time.perf_counter()
        try:
            result = await self._scheduler.final(self._request(audio, final=True))
        except asyncio.CancelledError:
            raise
        except Exception:
            _log.exception("final decode failed: stream=%s segment=%d", self.id, segment)
            await self._send(
                protocol.Error(
                    code="decode_failed",
                    message=f"The final for segment {segment} could not be decoded.",
                    retryable=True,
                )
            )
            return
        await self._send(
            protocol.Final(
                segment=segment,
                text=result.text,
                words=[
                    protocol.WordTiming(
                        word=word.word,
                        start_ms=word.start_ms,
                        end_ms=word.end_ms,
                        probability=round(word.probability, 4),
                    )
                    for word in result.words
                ],
                confidence=result.confidence if result.text else None,
                audio_ms=audio_ms,
                decode_ms=round((time.perf_counter() - started) * 1000),
            )
        )

    def _snapshot(self) -> DecodeRequest | None:
        """The open segment's audio, taken when a worker is free so the decode is fresh."""
        if not self._audio:
            self._snapshot_of = (0, 0)
            return None
        self._snapshot_of = (self._segment, len(self._audio))
        return self._request(bytes(self._audio), final=False)

    async def _partial_loop(self) -> None:
        interval = self._settings.partial_interval_ms * BYTES_PER_MS
        minimum = self._settings.partial_min_audio_ms * BYTES_PER_MS
        while True:
            await self._more_audio.wait()
            self._more_audio.clear()
            if len(self._audio) < max(minimum, self._decoded_bytes + interval):
                continue
            try:
                result = await self._scheduler.partial(self.id, self._snapshot)
            except asyncio.CancelledError:
                raise
            except Exception:
                _log.exception("partial decode failed: stream=%s", self.id)
                continue
            segment, covered = self._snapshot_of
            if result is None or segment != self._segment:
                continue  # the segment ended while this was decoding: its final replaces it
            self._decoded_bytes = covered
            if self._agreement.update(result.text):
                with contextlib.suppress(Exception):
                    await self._send(
                        protocol.Partial(
                            segment=self._segment,
                            text=self._agreement.confirmed_text,
                            tentative=self._agreement.tentative_text,
                            audio_ms=covered // BYTES_PER_MS,
                        )
                    )
            # Audio that arrived during the decode counts towards the next one.
            if len(self._audio) >= self._decoded_bytes + interval:
                self._more_audio.set()
