from __future__ import annotations

import os
import math
from dataclasses import dataclass, field, replace
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


class ConfigurationError(ValueError):
    """Controlled configuration validation error."""


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(f"{name} must be an integer") from exc
    return value


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(f"{name} must be a number") from exc
    if not math.isfinite(value):
        raise ConfigurationError(f"{name} must be finite")
    return value


@dataclass(frozen=True)
class Settings:
    # --- Gemini ---
    api_key: str = field(default="", repr=False)
    gemini_data_processing_acknowledged: bool = field(default=False, repr=False)
    embed_model: str = "gemini-embedding-001"
    gen_model: str = "gemini-2.5-flash"
    embed_dim: int = 768
    embed_batch_size: int = 32
    embed_min_interval: float = 0.7  # seconds between embedding calls (free-tier friendly)
    max_retries: int = 6

    # --- Storage ---
    data_dir: Path = BASE_DIR / "data"

    # --- Semantic chunking ---
    chunking_strategy: str = "semantic"
    breakpoint_percentile: float = 90.0  # split where sentence-to-sentence distance is in top (100-p)%
    buffer_size: int = 1                 # neighbouring sentences merged when embedding each sentence
    min_chunk_chars: int = 300
    max_chunk_chars: int = 1800
    overlap_sentences: int = 1

    # --- Retrieval ---
    top_k: int = 5
    fusion: str = "rrf"        # "rrf" | "weighted"
    alpha: float = 0.5         # 1.0 = dense only, 0.0 = BM25 only
    rrf_k: int = 60
    candidate_multiplier: int = 4

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @classmethod
    def from_env(cls) -> "Settings":
        data_dir = Path(os.getenv("DATA_DIR", str(BASE_DIR / "data")))
        if not data_dir.is_absolute():
            data_dir = (BASE_DIR / data_dir).resolve()
        else:
            data_dir = data_dir.expanduser().resolve(strict=False)
        settings = cls(
            api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "",
            embed_model=os.getenv("GEMINI_EMBED_MODEL", cls.embed_model),
            gen_model=os.getenv("GEMINI_GEN_MODEL", cls.gen_model),
            embed_dim=_env_int("EMBED_DIM", cls.embed_dim),
            embed_batch_size=_env_int("EMBED_BATCH_SIZE", cls.embed_batch_size),
            embed_min_interval=_env_float("EMBED_MIN_INTERVAL", cls.embed_min_interval),
            data_dir=data_dir,
            chunking_strategy=os.getenv("CHUNKING_STRATEGY", cls.chunking_strategy),
            breakpoint_percentile=_env_float("BREAKPOINT_PERCENTILE", cls.breakpoint_percentile),
            buffer_size=_env_int("BUFFER_SIZE", cls.buffer_size),
            min_chunk_chars=_env_int("MIN_CHUNK_CHARS", cls.min_chunk_chars),
            max_chunk_chars=_env_int("MAX_CHUNK_CHARS", cls.max_chunk_chars),
            overlap_sentences=_env_int("OVERLAP_SENTENCES", cls.overlap_sentences),
            max_retries=_env_int("MAX_RETRIES", cls.max_retries),
            top_k=_env_int("TOP_K", cls.top_k),
            alpha=_env_float("ALPHA", cls.alpha),
            candidate_multiplier=_env_int("CANDIDATE_MULTIPLIER", cls.candidate_multiplier),
            rrf_k=_env_int("RRF_K", cls.rrf_k),
        )
        if settings.embed_dim <= 0:
            raise ConfigurationError("EMBED_DIM must be greater than zero")
        if settings.embed_batch_size <= 0:
            raise ConfigurationError("EMBED_BATCH_SIZE must be greater than zero")
        if settings.embed_min_interval < 0:
            raise ConfigurationError("EMBED_MIN_INTERVAL must be non-negative")
        if settings.max_retries < 1:
            raise ConfigurationError("MAX_RETRIES must be at least 1")
        if settings.top_k < 1:
            raise ConfigurationError("TOP_K must be greater than zero")
        if not math.isfinite(settings.alpha) or not 0.0 <= settings.alpha <= 1.0:
            raise ConfigurationError("ALPHA must be between 0.0 and 1.0")
        if settings.candidate_multiplier < 1:
            raise ConfigurationError("CANDIDATE_MULTIPLIER must be greater than zero")
        if settings.rrf_k < 1:
            raise ConfigurationError("RRF_K must be greater than zero")
        if not settings.embed_model.strip():
            raise ValueError("GEMINI_EMBED_MODEL must not be empty")
        if not settings.gen_model.strip():
            raise ValueError("GEMINI_GEN_MODEL must not be empty")
        strategy_aliases = {
            "fixed_size": "fixed",
            "character": "fixed",
            "recursive_character": "recursive",
        }
        normalized_strategy = strategy_aliases.get(
            settings.chunking_strategy.strip().lower(),
            settings.chunking_strategy.strip().lower(),
        )
        if normalized_strategy not in {"fixed", "sentence", "recursive", "semantic"}:
            raise ConfigurationError("CHUNKING_STRATEGY must be fixed, sentence, recursive, or semantic")
        settings = replace(settings, chunking_strategy=normalized_strategy)
        if not math.isfinite(settings.breakpoint_percentile) or not (
            50 <= settings.breakpoint_percentile <= 99
        ):
            raise ConfigurationError("breakpoint_percentile must be between 50 and 99")
        if settings.buffer_size < 0:
            raise ConfigurationError("BUFFER_SIZE must be non-negative")
        if settings.overlap_sentences < 0:
            raise ConfigurationError("OVERLAP_SENTENCES must be non-negative")
        if settings.min_chunk_chars < 1 or settings.max_chunk_chars < settings.min_chunk_chars:
            raise ConfigurationError("Invalid chunk size range")
        return settings
