"""Settings, all from environment variables with the `WHISPER_` prefix."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="WHISPER_", extra="ignore")

    # --- Model
    # Any faster-whisper model name (`small`, `large-v3-turbo`, `distil-large-v3`, ...) or a
    # path to a converted model directory.
    model: str = "large-v3-turbo"
    # `cpu`, `cuda`, or `mps` (Apple GPU; experimental in CTranslate2, native macOS only).
    device: str = "cpu"
    # CTranslate2 compute type: `int8` on CPU, `float16` on a GPU.
    compute_type: str = "int8"
    cpu_threads: int = 0  # 0 lets CTranslate2 choose
    # Where models are downloaded to. None uses the Hugging Face cache in the home directory.
    model_dir: str | None = None
    # Load the model when the service starts. Turn off only for tests.
    preload: bool = True

    # --- Streams
    max_streams: int = 2
    # A partial decode is requested once this much new audio has arrived. If the previous
    # decode is still running the request waits, so a slow machine decodes less often.
    partial_interval_ms: int = 500
    # No partial is attempted on less audio than this: Whisper invents text for tiny clips.
    partial_min_audio_ms: int = 600
    # A segment shorter than this gets an empty final without a decode.
    min_segment_ms: int = 200
    # The client owns endpointing and must end segments; beyond this the stream is refused.
    max_segment_s: int = 30
    final_beam_size: int = 5
    # Pieces of a decode the model marks as probably invented are dropped (decoder.spoken):
    # a no-speech rating above the first value, or a likelihood below the second together
    # with a no-speech rating above the third.
    no_speech_threshold: float = 0.6
    suspect_logprob_threshold: float = -1.0
    suspect_no_speech_threshold: float = 0.3

    # --- Access
    # If set, clients must send `Authorization: Bearer <key>`. Unset: no authentication,
    # which is only safe on a private network.
    api_key: str | None = None
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    return Settings()
