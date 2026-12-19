"""A decoder that "hears" a fixed script, for testing the service without a model.

It behaves like Whisper in the one way that matters for streaming: the newest word of a
partial decode is unreliable. A partial returns every word the audio covers so far and gets
the last one wrong; a final returns them all, correctly, with timings.
"""

import threading
import time
from dataclasses import dataclass, field

from whisper_streaming_no_vad.decoder import DecodeRequest, DecodeResult, ModelInfo, Word
from whisper_streaming_no_vad.protocol import BYTES_PER_MS

SCRIPT = ["zebrafish", "quokka", "pangolin", "axolotl", "narwhal", "okapi", "tapir", "wombat"]
MS_PER_WORD = 250


@dataclass
class ScriptedDecoder:
    delay_s: float = 0.0
    fail_finals: bool = False
    info: ModelInfo = field(default_factory=lambda: ModelInfo("scripted", "cpu", "none"))
    requests: list[DecodeRequest] = field(default_factory=list[DecodeRequest])
    lock: threading.Lock = field(default_factory=threading.Lock)

    def decode(self, request: DecodeRequest) -> DecodeResult:
        with self.lock:
            self.requests.append(request)
        if self.delay_s:
            time.sleep(self.delay_s)
        heard = SCRIPT[: len(request.pcm16) // BYTES_PER_MS // MS_PER_WORD]
        if not request.final:
            guess = [*heard[:-1], heard[-1][:3] + "?"] if heard else []
            return DecodeResult(text=" ".join(guess))
        if self.fail_finals:
            raise RuntimeError("the model fell over")
        words = tuple(
            Word(word, index * MS_PER_WORD, (index + 1) * MS_PER_WORD, 0.9)
            for index, word in enumerate(heard)
        )
        return DecodeResult(text=" ".join(heard), words=words, confidence=0.9 if heard else None)

    def finals(self) -> list[DecodeRequest]:
        return [request for request in self.requests if request.final]


def audio(ms: int) -> bytes:
    """Silence of the given length: the scripted decoder only measures it."""
    return bytes(ms * BYTES_PER_MS)
