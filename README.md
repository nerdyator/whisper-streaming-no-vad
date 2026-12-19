# whisper-streaming-no-vad

Streaming speech recognition with [faster-whisper](https://github.com/SYSTRAN/faster-whisper),
over one WebSocket, where **the client decides where each segment ends**.

- **Live partials.** While audio arrives the segment is decoded about every 500 ms. A word is
  shown once two decodes in a row agree on it (LocalAgreement-2), and is never taken back.
- **Finals on demand.** `segment.end` gets a beam-search final with word timings and a
  confidence, covering every byte sent before it. The service never ends a segment itself.
- **One model, many streams, fairly.** Decodes share one model. Finals go ahead of partials,
  and a waiting partial decodes the newest audio when its turn comes, so a busy machine sends
  fewer, fresher partials instead of falling behind.
- **Admission control.** `WHISPER_MAX_STREAMS`, a `/capacity` endpoint, and an optional API key.
- **Private by default.** Audio and text are never logged or stored.

The protocol is in [`docs/protocol.md`](docs/protocol.md).

## Why another Whisper server

Other streaming Whisper servers run their own voice detection and decide when a sentence is
over. If your client already knows (it runs its own voice detection, has a push-to-talk
button, or must cut audio identically for several engines), a server that disagrees will drop
or misplace the last word of a sentence. This service has one rule: segments end when the
client says so.

## Run it

With Docker (CPU, int8):

```bash
docker build -t whisper-streaming-no-vad .
docker run -p 9000:9000 -e WHISPER_MODEL=small -v whisper-models:/models whisper-streaming-no-vad
```

On an NVIDIA GPU, build `Dockerfile.gpu` and run with `--gpus all -e WHISPER_MODEL=large-v3-turbo`.

Without Docker (Python 3.12, [uv](https://docs.astral.sh/uv/)):

```bash
uv sync --extra inference
WHISPER_MODEL=small uv run uvicorn whisper_streaming_no_vad.main:create_app --factory --port 9000
```

The model downloads on first start. Health checks answer at once; streams are refused with a
retryable `model_not_loaded` until the model is ready (see `/capacity`).

Then stream the sample file:

```bash
uv run --with websockets python examples/stream.py examples/sample.wav
```

## Choosing a model

Measured on an Apple M3 laptop, time for one partial decode of a 4-second clip:

| Model | CPU, int8 | Apple GPU (`mps`), float16 |
|---|---|---|
| `base` | 0.5 s | 0.3 s |
| `small` | 1.1 s | 0.55 s |
| `distil-large-v3` | about 30 s | 4.4 s |
| `large-v3-turbo` | about 15 s | 4.6 s |

The CPU figures for the two large models were taken with other work running and vary a lot;
they are slow either way. For live partials a decode must take well under the 500 ms between them, so on a laptop use
`base` or `small`. Use `large-v3-turbo` on an NVIDIA GPU (`WHISPER_DEVICE=cuda`,
`WHISPER_COMPUTE_TYPE=float16`). The `mps` device is experimental in CTranslate2 and works only
natively on macOS, not in Docker.

## Configuration

All from environment variables.

| Variable | Default | Meaning |
|---|---|---|
| `WHISPER_MODEL` | `large-v3-turbo` | Any faster-whisper model name, or a path to a converted model |
| `WHISPER_DEVICE` | `cpu` | `cpu`, `cuda` or `mps` |
| `WHISPER_COMPUTE_TYPE` | `int8` | `int8` on a CPU, `float16` on a GPU |
| `WHISPER_CPU_THREADS` | `0` | 0 lets CTranslate2 choose |
| `WHISPER_MODEL_DIR` | Hugging Face cache | Where models are downloaded to |
| `WHISPER_MAX_STREAMS` | `2` | Streams served at once; more are refused with `at_capacity` |
| `WHISPER_PARTIAL_INTERVAL_MS` | `500` | New audio needed before the next partial decode |
| `WHISPER_PARTIAL_MIN_AUDIO_MS` | `600` | No partial on less audio than this |
| `WHISPER_MIN_SEGMENT_MS` | `200` | Shorter segments get an empty final without a decode |
| `WHISPER_MAX_SEGMENT_S` | `30` | Longest segment before the stream is refused |
| `WHISPER_FINAL_BEAM_SIZE` | `5` | Beam size of the final decode |
| `WHISPER_NO_SPEECH_THRESHOLD` | `0.6` | Text the model rates above this as "not speech" is dropped |
| `WHISPER_SUSPECT_LOGPROB_THRESHOLD` | `-1.0` | With the next setting: drops invented text for quiet tails |
| `WHISPER_SUSPECT_NO_SPEECH_THRESHOLD` | `0.3` | |
| `WHISPER_API_KEY` | unset | If set, clients must send `Authorization: Bearer <key>` |
| `WHISPER_PRELOAD` | `true` | Load the model at start |

## Development

```bash
uv sync
uv run pytest        # no model needed: the tests use a scripted decoder
uv run ruff check . && uv run ruff format --check . && uv run pyright
```

The model sits behind a small `Decoder` interface (`src/whisper_streaming_no_vad/decoder.py`), so
another engine can be plugged in with `create_app(decoder=...)`.

## Credits

LocalAgreement-n is from Macháček, Dabre and Bojar, "Turning Whisper into Real-Time
Transcription System" (2023). The sample audio was generated with the Piper voice
`en_US-ljspeech-medium`, trained on the public-domain LJ Speech dataset.

## Licence

[MIT](LICENSE).
