"""Runtime settings, read from environment variables."""

import os
import tempfile
from dataclasses import dataclass, field

# Origins allowed by default during local development. "null" is the origin
# browsers send when frontend/index.html is opened directly from disk.
DEFAULT_ALLOWED_ORIGINS = (
    "http://localhost:3000",
    "http://localhost:5500",
    "http://localhost:8080",
    "http://127.0.0.1:5500",
    "http://127.0.0.1:8080",
    "null",
)


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


def _list_env(name: str, default: tuple[str, ...]) -> list[str]:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return list(default)
    return [item.strip() for item in raw.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    model_name: str = "facebook/bart-large-mnli"
    allowed_origins: list[str] = field(default_factory=lambda: list(DEFAULT_ALLOWED_ORIGINS))
    max_text_length: int = 2000
    inference_timeout_seconds: int = 30
    max_concurrent_inferences: int = 2
    log_level: str = "INFO"
    # Where "Did this help?" votes are appended. On a free Hugging Face Space
    # the disk is wiped on restart, so treat this as short-term storage.
    feedback_path: str = os.path.join(tempfile.gettempdir(), "emotiondecoder-feedback.jsonl")
    # Development convenience: when set to the frontend folder, the API also
    # serves the page at /app/, so both share one address (used in Codespaces).
    serve_frontend_dir: str = ""

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            model_name=os.getenv("MODEL_NAME", cls.model_name),
            allowed_origins=_list_env("ALLOWED_ORIGINS", DEFAULT_ALLOWED_ORIGINS),
            max_text_length=_int_env("MAX_TEXT_LENGTH", cls.max_text_length),
            inference_timeout_seconds=_int_env("INFERENCE_TIMEOUT_SECONDS", cls.inference_timeout_seconds),
            max_concurrent_inferences=_int_env("MAX_CONCURRENT_INFERENCES", cls.max_concurrent_inferences),
            log_level=os.getenv("LOG_LEVEL", cls.log_level).upper(),
            feedback_path=os.getenv("FEEDBACK_PATH") or cls.feedback_path,
            serve_frontend_dir=os.getenv("SERVE_FRONTEND_DIR", cls.serve_frontend_dir),
        )
