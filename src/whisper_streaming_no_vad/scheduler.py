"""Shares one model between every stream.

Decodes run one at a time on a worker thread (or a few, with `workers`). Two rules keep it
fair and keep the text that matters fast:

- **Finals go first.** A final is what the client is waiting for; a partial is a preview.
- **Partials are decoded as late as possible.** A stream has at most one partial waiting, and
  its audio is collected when the decode starts, not when it was requested. A busy service
  therefore produces fewer, fresher partials instead of a growing queue of stale ones.
"""

import asyncio
import contextlib
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from whisper_streaming_no_vad.decoder import Decoder, DecodeRequest, DecodeResult

# Called when a partial's turn comes. Returns the audio to decode now, or None if the segment
# has ended in the meantime and the partial is no longer wanted.
RequestSource = Callable[[], DecodeRequest | None]


@dataclass(slots=True)
class _Job:
    source: RequestSource
    done: "asyncio.Future[DecodeResult | None]"


@dataclass(slots=True)
class Stats:
    finals: int = 0
    partials: int = 0
    last_final_ms: int = 0
    last_partial_ms: int = 0
    waiting: int = 0
    recent_ms: deque[int] = field(default_factory=lambda: deque[int](maxlen=50))


class Scheduler:
    def __init__(self, decoder: Decoder, workers: int = 1) -> None:
        self._decoder = decoder
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="decode")
        self._finals: deque[_Job] = deque()
        self._partials: dict[str, _Job] = {}  # one per stream, oldest request first
        self._wake = asyncio.Event()
        self._workers = [asyncio.create_task(self._work()) for _ in range(workers)]
        self.stats = Stats()

    async def final(self, request: DecodeRequest) -> DecodeResult:
        job = _Job(lambda: request, asyncio.get_running_loop().create_future())
        self._finals.append(job)
        self._wake.set()
        result = await job.done
        assert result is not None
        return result

    async def partial(self, stream_id: str, source: RequestSource) -> DecodeResult | None:
        """Decode the stream's current audio when a worker is free. One at a time per stream."""
        if stream_id in self._partials:
            raise RuntimeError("a partial is already waiting for this stream")
        job = _Job(source, asyncio.get_running_loop().create_future())
        self._partials[stream_id] = job
        self._wake.set()
        try:
            return await job.done
        finally:
            if self._partials.get(stream_id) is job:
                del self._partials[stream_id]

    async def close(self) -> None:
        for worker in self._workers:
            worker.cancel()
        await asyncio.gather(*self._workers, return_exceptions=True)
        for job in (*self._finals, *self._partials.values()):
            job.done.cancel()
        self._pool.shutdown(wait=False, cancel_futures=True)

    def _next(self) -> tuple[_Job, bool] | None:
        if self._finals:
            return self._finals.popleft(), True
        for stream_id in self._partials:
            return self._partials.pop(stream_id), False
        return None

    async def _work(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            self.stats.waiting = len(self._finals) + len(self._partials)
            picked = self._next()
            if picked is None:
                self._wake.clear()
                await self._wake.wait()
                continue
            job, is_final = picked
            if job.done.cancelled():
                continue
            request = job.source()
            if request is None:
                job.done.set_result(None)
                continue
            started = time.perf_counter()
            try:
                result = await loop.run_in_executor(self._pool, self._decoder.decode, request)
            except asyncio.CancelledError:
                job.done.cancel()
                raise
            except Exception as exc:
                with contextlib.suppress(asyncio.InvalidStateError):
                    job.done.set_exception(exc)
                continue
            took_ms = round((time.perf_counter() - started) * 1000)
            self.stats.recent_ms.append(took_ms)
            if is_final:
                self.stats.finals += 1
                self.stats.last_final_ms = took_ms
            else:
                self.stats.partials += 1
                self.stats.last_partial_ms = took_ms
            with contextlib.suppress(asyncio.InvalidStateError):
                job.done.set_result(result)
