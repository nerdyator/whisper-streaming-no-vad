"""The parts of the model wrapper that can be tested without a model."""

from dataclasses import dataclass

from whisper_streaming_no_vad.decoder import spoken
from whisper_streaming_no_vad.settings import Settings

SETTINGS = Settings(preload=False)


@dataclass
class Piece:
    text: str
    no_speech_prob: float
    avg_logprob: float


def test_invented_text_for_a_quiet_tail_is_dropped() -> None:
    """Measured with a real model on a clip with 0.8 s of quiet after the speech."""
    real = Piece(" The cyst measures 12 millimeters.", 0.05, -0.33)
    thank_you = Piece(" Thank you very much.", 0.58, -1.33)  # under the model's own 0.6 bar
    repeated = Piece(" Dr. Dr. Dr.", 0.89, -1.00)
    assert spoken([real, thank_you], SETTINGS) == [real]
    assert spoken([real, repeated], SETTINGS) == [real]
    assert spoken([thank_you], SETTINGS) == [], "a clip of nothing but invention gives no text"


def test_real_speech_the_model_is_unsure_of_is_kept() -> None:
    """A low likelihood alone is not a reason: hard words and accents look like this."""
    unsure = Piece(" The SIST measures 12 millimeters.", 0.03, -0.66)
    very_unsure = Piece(" choledocholithiasis", 0.02, -1.40)
    assert spoken([unsure, very_unsure], SETTINGS) == [unsure, very_unsure]


def test_the_thresholds_are_configurable() -> None:
    piece = Piece(" You", 0.58, -1.20)
    lenient = Settings(preload=False, suspect_no_speech_threshold=0.9)
    assert spoken([piece], lenient) == [piece]
    strict = Settings(preload=False, no_speech_threshold=0.5)
    assert spoken([Piece(" fine.", 0.55, -0.2)], strict) == []
