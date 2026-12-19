"""One model shared by every stream: finals first, partials fresh and one per stream."""

import asyncio

import pytest

from tests.scripted import ScriptedDecoder, audio
from whisper_streaming_no_vad.decoder import DecodeRequest, DecodeResult
from whisper_streaming_no_vad.scheduler import Scheduler


def request(ms: int, *, final: bool) -> DecodeRequest:
    return DecodeRequest(audio(ms), language="en", prompt=None, hotwords=None, final=final)


async def test_a_final_overtakes_partials_that_were_waiting_first() -> None:
    decoder = ScriptedDecoder(delay_s=0.05)
    scheduler = Scheduler(decoder)
    busy = asyncio.create_task(scheduler.partial("a", lambda: request(1000, final=False)))
    await asyncio.sleep(0.01)  # the worker is now inside that decode
    waiting = [
        asyncio.create_task(scheduler.partial(name, lambda: request(500, final=False)))
        for name in ("b", "c")
    ]
    final = asyncio.create_task(scheduler.final(request(2000, final=True)))
    await asyncio.gather(busy, final, *waiting)

    order = [(r.final, len(r.pcm16)) for r in decoder.requests]
    assert order[0] == (False, 32_000), "the decode already running is not interrupted"
    assert order[1] == (True, 64_000), "then the final, ahead of both waiting partials"
    assert scheduler.stats.finals == 1 and scheduler.stats.partials == 3
    await scheduler.close()


async def test_a_partial_decodes_the_audio_there_is_when_its_turn_comes() -> None:
    decoder = ScriptedDecoder(delay_s=0.05)
    scheduler = Scheduler(decoder)
    buffered = {"ms": 500}
    busy = asyncio.create_task(scheduler.final(request(1000, final=True)))
    await asyncio.sleep(0.01)
    partial = asyncio.create_task(
        scheduler.partial("a", lambda: request(buffered["ms"], final=False))
    )
    buffered["ms"] = 1500  # more audio arrives while the partial waits its turn
    await asyncio.gather(busy, partial)
    assert len(decoder.requests[-1].pcm16) == 1500 * 32, "fresh audio, not a stale snapshot"
    await scheduler.close()


async def test_a_partial_whose_segment_has_ended_is_skipped_without_a_decode() -> None:
    decoder = ScriptedDecoder()
    scheduler = Scheduler(decoder)
    assert await scheduler.partial("a", lambda: None) is None
    assert decoder.requests == []
    await scheduler.close()


async def test_one_stream_cannot_queue_two_partials() -> None:
    scheduler = Scheduler(ScriptedDecoder(delay_s=0.05))
    blocker = asyncio.create_task(scheduler.final(request(1000, final=True)))
    await asyncio.sleep(0.01)
    first = asyncio.create_task(scheduler.partial("a", lambda: request(500, final=False)))
    await asyncio.sleep(0)
    with pytest.raises(RuntimeError, match="already waiting"):
        await scheduler.partial("a", lambda: request(500, final=False))
    await asyncio.gather(blocker, first)
    await scheduler.close()


async def test_waiting_partials_are_served_in_the_order_they_asked() -> None:
    decoder = ScriptedDecoder(delay_s=0.02)
    scheduler = Scheduler(decoder)
    blocker = asyncio.create_task(scheduler.final(request(4000, final=True)))
    await asyncio.sleep(0.005)
    lengths = {"a": 250, "b": 500, "c": 750}
    tasks: list[asyncio.Task[DecodeResult | None]] = []
    for name, ms in lengths.items():
        tasks.append(
            asyncio.create_task(scheduler.partial(name, lambda ms=ms: request(ms, final=False)))
        )
        await asyncio.sleep(0)
    await asyncio.gather(blocker, *tasks)
    assert [len(r.pcm16) // 32 for r in decoder.requests[1:]] == [250, 500, 750]
    await scheduler.close()


async def test_a_failed_decode_reaches_its_caller_and_the_worker_carries_on() -> None:
    decoder = ScriptedDecoder(fail_finals=True)
    scheduler = Scheduler(decoder)
    with pytest.raises(RuntimeError, match="fell over"):
        await scheduler.final(request(1000, final=True))
    result = await scheduler.partial("a", lambda: request(1000, final=False))
    assert result is not None and result.text
    await scheduler.close()
