# Streaming protocol, version 1

One WebSocket connection is one stream: one speaker, one sequence of segments. The client
sends audio and decides where each segment ends. The service never ends a segment on its own.

Endpoint: `ws://HOST:PORT/v1/stream` (`wss://` behind a TLS proxy).

## Why the client ends segments

Most streaming speech servers run their own voice activity detection and decide when a
sentence is over. That is a problem when the client already knows: a dictation app that
runs its own voice detection, a push-to-talk button, or a client that must cut audio
identically for several engines. If the server's idea of the end differs, the last word of a
sentence can be dropped or attached to the next one. Here the client's `segment.end` is the
only thing that ends a segment, and the final always covers every byte sent before it.

## Audio

- Mono, 16 kHz, signed 16-bit little-endian PCM, no header.
- Sent as binary WebSocket frames of any length. 100 ms (3,200 bytes) is a good size.
- Send only the audio you want transcribed. Leave long silences out: Whisper tends to invent
  text for them.

## Messages from the client

JSON text frames.

| Message | Fields | Meaning |
|---|---|---|
| `start` | `language?`, `prompt?`, `hotwords?`, `partials?` | Must be the first message. `language` is an ISO 639-1 code such as `en`; without it the model detects the language for each decode. `prompt` is text the model treats as having come before: use it for vocabulary ("Glossary: ...") and style. `hotwords` is an alternative way to favour words, ignored when `prompt` is set. `partials: false` turns partials off and saves their decodes |
| `segment.end` | none | The current segment is complete. Its `final` follows. Audio sent after this starts the next segment |
| `close` | none | Nothing more will be sent. The service sends the finals still being decoded, then closes with 1000 |

## Messages from the service

| Message | Fields | Meaning |
|---|---|---|
| `ready` | `protocolVersion`, `model`, `device`, `computeType`, `sampleRateHz` | Answer to `start`. Names the model actually loaded |
| `partial` | `segment`, `text`, `tentative`, `audioMs` | Text for the open segment so far. `text` holds the words two decodes in a row agreed on (LocalAgreement-2): it only ever grows within a segment and is never taken back. `tentative` is what the latest decode added beyond that; it may change |
| `final` | `segment`, `text`, `words[]`, `confidence?`, `audioMs`, `decodeMs` | The segment's text from a beam-search decode. Replaces every partial for the segment. `words[]` has `word`, `startMs`, `endMs` (from the start of the segment) and `probability`. `confidence` is between 0 and 1, absent if `text` is empty |
| `error` | `code`, `message`, `retryable` | See below |

Segments are numbered from 1 in the order the client ended them. Finals come back in that
order. A segment shorter than `WHISPER_MIN_SEGMENT_MS` (200 ms) gets an empty final without a
decode.

## Errors and close codes

| `code` | When | `retryable` | Then |
|---|---|---|---|
| `at_capacity` | Every stream (`WHISPER_MAX_STREAMS`) is in use | yes | Closed with 4429 |
| `model_not_loaded` | The model is still loading, or failed to load | yes while loading | Closed with 4429 |
| `unauthorized` | `WHISPER_API_KEY` is set and the client did not send `Authorization: Bearer <key>` | no | Closed with 4401 |
| `invalid_message` | The first message was not a valid `start`, or a later message was not understood | no | Closed with 4400 |
| `segment_too_long` | A segment passed `WHISPER_MAX_SEGMENT_S` (30 s) without `segment.end` | no | Closed with 4400 |
| `decode_failed` | The model failed on one segment's final | yes | The stream stays open |

A refusal is sent as soon as the socket opens, before the client's `start` is read.

## Example

```
→ {"type": "start", "language": "en", "prompt": "Glossary: okapi, tapir."}
← {"type": "ready", "protocolVersion": 1, "model": "small", "device": "cpu", "computeType": "int8", "sampleRateHz": 16000}
→ (binary audio, 100 ms at a time)
← {"type": "partial", "segment": 1, "text": "The okapi", "tentative": "lives", "audioMs": 1200}
→ (more audio)
→ {"type": "segment.end"}
← {"type": "final", "segment": 1, "text": "The okapi lives in the forest.", "words": [...], "confidence": 0.93, "audioMs": 2400, "decodeMs": 610}
→ {"type": "close"}
← (close 1000)
```

## Versioning

`ready.protocolVersion` is 1. A change that an existing client could misread gets a new
version number. New optional fields and new message types may be added within a version;
clients should ignore what they do not know.
