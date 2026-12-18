from __future__ import annotations

import os
import math
from dataclasses import dataclass, field, replace
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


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
            embed_dim=int(os.getenv("EMBED_DIM", cls.embed_dim)),
            embed_batch_size=int(os.getenv("EMBED_BATCH_SIZE", cls.embed_batch_size)),
            embed_min_interval=float(os.getenv("EMBED_MIN_INTERVAL", cls.embed_min_interval)),
            data_dir=data_dir,
            chunking_strategy=os.getenv("CHUNKING_STRATEGY", cls.chunking_strategy),
            breakpoint_percentile=float(
                os.getenv("BREAKPOINT_PERCENTILE", cls.breakpoint_percentile)
            ),
            buffer_size=int(os.getenv("BUFFER_SIZE", cls.buffer_size)),
            min_chunk_chars=int(
                os.getenv("MIN_CHUNK_CHARS", cls.min_chunk_chars)
            ),
            max_chunk_chars=int(
                os.getenv("MAX_CHUNK_CHARS", cls.max_chunk_chars)
            ),
            overlap_sentences=int(
                os.getenv("OVERLAP_SENTENCES", cls.overlap_sentences)
            ),
            max_retries=int(os.getenv("MAX_RETRIES", cls.max_retries)),
        )
        if settings.embed_dim <= 0:
            raise ValueError("EMBED_DIM must be greater than zero")
        if settings.embed_batch_size <= 0:
            raise ValueError("EMBED_BATCH_SIZE must be greater than zero")
        if settings.embed_min_interval < 0:
            raise ValueError("EMBED_MIN_INTERVAL must be non-negative")
        if settings.max_retries < 1:
            raise ValueError("MAX_RETRIES must be at least 1")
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
            raise ValueError("CHUNKING_STRATEGY must be fixed, sentence, recursive, or semantic")
        settings = replace(settings, chunking_strategy=normalized_strategy)
        if not math.isfinite(settings.breakpoint_percentile) or not (
            50 <= settings.breakpoint_percentile <= 99
        ):
            raise ValueError("breakpoint_percentile must be between 50 and 99")
        if settings.buffer_size < 0:
            raise ValueError("BUFFER_SIZE must be non-negative")
        if settings.overlap_sentences < 0:
            raise ValueError("OVERLAP_SENTENCES must be non-negative")
        if settings.min_chunk_chars < 1 or settings.max_chunk_chars < settings.min_chunk_chars:
            raise ValueError("Invalid chunk size range")
        return settings
