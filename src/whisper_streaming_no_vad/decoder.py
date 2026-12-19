"""The model behind an interface, so the streaming logic can be tested without one."""

import math
from dataclasses import dataclass, field
from typing import Any, Protocol

from whisper_streaming_no_vad.settings import Settings


@dataclass(frozen=True, slots=True)
class DecodeRequest:
    pcm16: bytes  # mono PCM16 little-endian at 16 kHz: the whole segment so far
    language: str | None
    prompt: str | None
    hotwords: str | None
    final: bool  # a final is decoded with a beam and word timestamps


@dataclass(frozen=True, slots=True)
class Word:
    word: str
    start_ms: int
    end_ms: int
    probability: float


@dataclass(frozen=True, slots=True)
class DecodeResult:
    text: str
    words: tuple[Word, ...] = field(default=())
    confidence: float | None = None


@dataclass(frozen=True, slots=True)
class ModelInfo:
    model: str
    device: str
    compute_type: str


class Decoder(Protocol):
    info: ModelInfo

    def decode(self, request: DecodeRequest) -> DecodeResult:
        """Transcribe one segment. Blocking: the scheduler calls it from a worker thread."""
        ...


class FasterWhisperDecoder:
    """faster-whisper (CTranslate2). Imported lazily: the unit tests do not install it."""

    def __init__(self, settings: Settings) -> None:
        from faster_whisper import (  # pyright: ignore[reportMissingImports, reportMissingTypeStubs]
            WhisperModel,  # pyright: ignore[reportUnknownVariableType]
        )

        self.info = ModelInfo(settings.model, settings.device, settings.compute_type)
        self._beam_size = settings.final_beam_size
        self._settings = settings
        self._model: Any = WhisperModel(
            settings.model,
            device=settings.device,
            compute_type=settings.compute_type,
            cpu_threads=settings.cpu_threads,
            download_root=settings.model_dir,
        )

    def warm_up(self) -> None:
        """The first decode is slow. Do it before the first client arrives."""
        silence = bytes(16_000 * 2)
        self.decode(DecodeRequest(silence, language="en", prompt=None, hotwords=None, final=False))

    def decode(self, request: DecodeRequest) -> DecodeResult:
        import numpy as np

        audio: Any = np.frombuffer(request.pcm16, dtype="<i2").astype(np.float32) / 32768.0
        segments, _info = self._model.transcribe(
            audio,
            language=request.language,
            initial_prompt=request.prompt,
            hotwords=request.hotwords,
            beam_size=self._beam_size if request.final else 1,
            word_timestamps=request.final,
            without_timestamps=not request.final,
            # Each segment stands alone, and the client has already removed the silence.
            condition_on_previous_text=False,
            vad_filter=False,
            # No fallback to sampling: the same audio always gives the same text, and a
            # sampled retry is where much invented text comes from.
            temperature=0.0,
        )
        segments = spoken(list(segments), self._settings)
        text = " ".join(segment.text.strip() for segment in segments).strip()
        words = tuple(
            Word(
                word=word.word.strip(),
                start_ms=round(word.start * 1000),
                end_ms=round(word.end * 1000),
                probability=float(word.probability),
            )
            for segment in segments
            for word in (segment.words or ())
        )
        return DecodeResult(text=text, words=words, confidence=_confidence(segments, words))


def spoken(segments: list[Any], settings: Settings) -> list[Any]:
    """Drop the pieces of a decode that the model itself marks as probably invented.

    Whisper sometimes adds a piece of text ("You", "Thank you very much.") for the quiet
    tail of a clip, more often when a prompt is given. Such a piece stands out twice: the
    model rates it as possibly not speech, and gives its words a very low likelihood. The
    model's own filter needs a no-speech rating above 0.6 and a low likelihood together,
    and the pieces seen in practice sit just under that (0.58). Here the client has already
    cut the silence away, so the bar can be lower:

    - a no-speech rating above `no_speech_threshold` is enough by itself;
    - so is a likelihood below `suspect_logprob_threshold` together with a no-speech rating
      above `suspect_no_speech_threshold`.

    Real speech that the model is unsure of has a low likelihood but a no-speech rating near
    zero, and is kept.
    """

    def invented(segment: Any) -> bool:
        if segment.no_speech_prob > settings.no_speech_threshold:
            return True
        return (
            segment.avg_logprob < settings.suspect_logprob_threshold
            and segment.no_speech_prob > settings.suspect_no_speech_threshold
        )

    return [segment for segment in segments if not invented(segment)]


def _confidence(segments: list[Any], words: tuple[Word, ...]) -> float | None:
    """Mean word probability; without words, from the mean token log-probability."""
    if words:
        return round(sum(word.probability for word in words) / len(words), 4)
    if not segments or not any(segment.text.strip() for segment in segments):
        return None
    mean_logprob = sum(segment.avg_logprob for segment in segments) / len(segments)
    return round(min(1.0, math.exp(mean_logprob)), 4)
