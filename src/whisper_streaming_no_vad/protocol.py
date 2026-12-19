"""The streaming protocol, version 1. See docs/protocol.md in this package.

One WebSocket is one stream. The client sends JSON control messages as text frames and audio
as binary frames (mono PCM16 little-endian at 16 kHz, any chunk size). The client decides
where each segment ends; the service never does.
"""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter
from pydantic.alias_generators import to_camel

PROTOCOL_VERSION = 1
SAMPLE_RATE_HZ = 16_000
BYTES_PER_MS = SAMPLE_RATE_HZ * 2 // 1000

CLOSE_PROTOCOL_ERROR = 4400
CLOSE_UNAUTHORIZED = 4401
CLOSE_AT_CAPACITY = 4429


class Message(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="forbid")

    def to_wire(self) -> str:
        return self.model_dump_json(by_alias=True, exclude_none=True)


# --- client to server ---------------------------------------------------------------------


class Start(Message):
    """First message on a stream."""

    type: Literal["start"] = "start"
    # ISO 639-1 code such as `en`. None lets the model detect it for each decode.
    language: str | None = Field(default=None, min_length=2, max_length=8)
    # Text the model treats as what came before: use it for domain vocabulary and style.
    prompt: str | None = Field(default=None, max_length=2000)
    # Words to favour, as one string. Ignored by the model when `prompt` is set.
    hotwords: str | None = Field(default=None, max_length=2000)
    # Set false to receive finals only and save the partial decodes.
    partials: bool = True


class SegmentEnd(Message):
    """The current segment is complete: send its final. The next audio starts a new segment."""

    type: Literal["segment.end"] = "segment.end"


class Close(Message):
    """Nothing more will be sent. The service closes after the finals in progress."""

    type: Literal["close"] = "close"


ClientMessage = Annotated[Start | SegmentEnd | Close, Field(discriminator="type")]
_client_adapter: TypeAdapter[Start | SegmentEnd | Close] = TypeAdapter(ClientMessage)


def parse_client_message(text: str) -> Start | SegmentEnd | Close:
    """Raises `ValueError` for anything that is not a valid client message."""
    return _client_adapter.validate_json(text)


# --- server to client ---------------------------------------------------------------------


class Ready(Message):
    type: Literal["ready"] = "ready"
    protocol_version: int = PROTOCOL_VERSION
    model: str
    device: str
    compute_type: str
    sample_rate_hz: int = SAMPLE_RATE_HZ


class Partial(Message):
    """Text for the open segment so far. `text` only ever grows within a segment."""

    type: Literal["partial"] = "partial"
    segment: int
    # Words two consecutive decodes agreed on. Never taken back.
    text: str
    # What the latest decode added beyond `text`. It may change in the next partial.
    tentative: str = ""
    audio_ms: int


class WordTiming(Message):
    word: str
    start_ms: int
    end_ms: int
    probability: float


class Final(Message):
    """The segment's final text. Replaces every partial sent for it."""

    type: Literal["final"] = "final"
    segment: int
    text: str
    words: list[WordTiming] = Field(default_factory=list[WordTiming])
    # Between 0 and 1. Absent when the segment had no text.
    confidence: float | None = None
    audio_ms: int
    decode_ms: int


class Error(Message):
    type: Literal["error"] = "error"
    code: Literal[
        "at_capacity",
        "unauthorized",
        "invalid_message",
        "segment_too_long",
        "model_not_loaded",
        "decode_failed",
    ]
    message: str
    retryable: bool = False


def describe(message: Any) -> str:
    """A log-safe description of a message: its type, never its text."""
    return str(getattr(message, "type", type(message).__name__))
