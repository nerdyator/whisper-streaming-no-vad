"""Stream a WAV file (or the microphone) to whisper-streaming-no-vad and print what comes back.

    uv run --with websockets python examples/stream.py examples/sample.wav
    uv run --with websockets --with sounddevice python examples/stream.py --mic

The client owns endpointing, so this example has its own, very simple voice detection: a
segment ends after 600 ms below an energy threshold. Real clients should use a proper voice
activity detector (for example Silero VAD).
"""

import argparse
import asyncio
import contextlib
import json
import math
import os
import struct
import sys
import time
import wave
from collections.abc import AsyncIterator

import websockets

RATE = 16_000
CHUNK_MS = 100
CHUNK_BYTES = RATE * 2 * CHUNK_MS // 1000
SILENCE_RMS = 300  # out of 32768; raise it in a noisy room
HANGOVER_MS = 600


def rms(chunk: bytes) -> float:
    count = len(chunk) // 2
    samples = struct.unpack(f"<{count}h", chunk[: count * 2])
    return math.sqrt(sum(s * s for s in samples) / max(1, count))


async def from_file(path: str) -> AsyncIterator[bytes]:
    with wave.open(path) as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (RATE, 1, 2):
            sys.exit("The file must be 16 kHz mono 16-bit PCM WAV.")
        started = time.monotonic()
        sent = 0
        while chunk := wav.readframes(CHUNK_BYTES // 2):
            yield chunk
            sent += 1
            # At the pace of speech, so that partials have time to appear.
            await asyncio.sleep(max(0.0, started + sent * CHUNK_MS / 1000 - time.monotonic()))


async def from_microphone() -> AsyncIterator[bytes]:
    import sounddevice

    queue: asyncio.Queue[bytes] = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def callback(data: bytes, _frames: int, _time: object, _status: object) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, bytes(data))

    with sounddevice.RawInputStream(
        samplerate=RATE, channels=1, dtype="int16", blocksize=CHUNK_BYTES // 2, callback=callback
    ):
        print("Listening. Press Ctrl+C to stop.", file=sys.stderr)
        while True:
            yield await queue.get()


async def send(ws: websockets.ClientConnection, audio: AsyncIterator[bytes]) -> None:
    speaking, quiet_ms = False, 0
    async for chunk in audio:
        loud = rms(chunk) > SILENCE_RMS
        if loud:
            speaking, quiet_ms = True, 0
        elif speaking:
            quiet_ms += CHUNK_MS
        if speaking:
            await ws.send(chunk)  # silence between segments is not sent
            if quiet_ms >= HANGOVER_MS:
                await ws.send(json.dumps({"type": "segment.end"}))
                speaking = False
    if speaking:
        await ws.send(json.dumps({"type": "segment.end"}))
    await ws.send(json.dumps({"type": "close"}))


async def receive(ws: websockets.ClientConnection) -> None:
    async for raw in ws:
        message = json.loads(raw)
        if message["type"] == "ready":
            print(f"[model {message['model']} on {message['device']}]", file=sys.stderr)
        elif message["type"] == "partial":
            shown = f"{message['text']} \033[2m{message['tentative']}\033[0m"
            print(f"\r\033[K  {message['segment']}: {shown}", end="", flush=True)
        elif message["type"] == "final":
            print(f"\r\033[K{message['segment']}: {message['text']}", flush=True)
        elif message["type"] == "error":
            print(f"\nerror {message['code']}: {message['message']}", file=sys.stderr)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("wav", nargs="?", help="16 kHz mono WAV file")
    parser.add_argument("--mic", action="store_true", help="use the microphone instead")
    parser.add_argument("--url", default="ws://localhost:9000/v1/stream")
    parser.add_argument("--language", default="en")
    parser.add_argument("--prompt", help='vocabulary, for example "Glossary: okapi, tapir."')
    args = parser.parse_args()
    if not args.mic and not args.wav:
        parser.error("give a WAV file or --mic")

    key = os.environ.get("WHISPER_API_KEY")
    headers = {"Authorization": f"Bearer {key}"} if key else None
    async with websockets.connect(args.url, additional_headers=headers) as ws:
        start = {"type": "start", "language": args.language}
        if args.prompt:
            start["prompt"] = args.prompt
        await ws.send(json.dumps(start))
        audio = from_microphone() if args.mic else from_file(args.wav)
        await asyncio.gather(send(ws, audio), receive(ws))


if __name__ == "__main__":
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(main())
