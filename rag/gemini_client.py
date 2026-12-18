"""Thin wrapper around the google-genai SDK: embeddings + generation with free-tier-safe retries."""
from __future__ import annotations

import logging
import re
import time
from typing import Callable, Iterator, Optional

import numpy as np
from google import genai
from google.genai import errors, types

from .config import Settings
from .privacy import GeminiConsentRequired, require_gemini_consent

log = logging.getLogger(__name__)

_RETRY_HINT = re.compile(r"retry(?:\s+in|Delay\W+)\s*([\d.]+)\s*s", re.IGNORECASE)


class GeminiClientError(RuntimeError):
    """Safe, user-facing Gemini API error."""


class GeminiClient:
    def __init__(self, settings: Settings):
        api_key = settings.api_key
        require_gemini_consent(
            getattr(settings, "gemini_data_processing_acknowledged", False)
        )
        if not isinstance(api_key, str) or not api_key:
            raise ValueError("GEMINI_API_KEY is missing. Put it in .env or enter it in the UI.")
        if api_key.strip() != api_key:
            raise ValueError("GEMINI_API_KEY is invalid.")
        if any(ord(char) < 33 or ord(char) > 126 for char in api_key):
            raise ValueError("GEMINI_API_KEY is invalid.")
        if api_key.lower() in {"your_api_key_here", "changeme", "replace-me"}:
            raise ValueError("GEMINI_API_KEY is missing. Put in .env or enter it in the UI.")
        self.s = settings
        self.dim = settings.embed_dim
        try:
            self.client = genai.Client(api_key=settings.api_key)
        except Exception:
            raise GeminiClientError("Gemini client initialization failed.") from None
        self._last_embed_call = 0.0

    @staticmethod
    def _safe_api_error(exc: Exception) -> GeminiClientError:
        code = getattr(exc, "code", None)
        if code in (401, 403):
            return GeminiClientError("Gemini authentication failed.")
        if code == 429:
            return GeminiClientError("Gemini rate limit reached. Please retry later.")
        if code in (408, 504):
            return GeminiClientError("Gemini request timed out.")
        if code in (500, 502, 503):
            return GeminiClientError("Gemini service is temporarily unavailable.")
        if isinstance(exc, (TimeoutError, ConnectionError)):
            return GeminiClientError("Gemini request timed out or the network was unavailable.")
        return GeminiClientError("Gemini request failed.")

    # ------------------------------------------------------------------ retry helpers
    @staticmethod
    def _retryable(exc: Exception) -> bool:
        return getattr(exc, "code", None) in (429, 500, 503, 504)

    @staticmethod
    def _server_delay(exc: Exception) -> Optional[float]:
        m = _RETRY_HINT.search(str(exc))
        return float(m.group(1)) + 1.0 if m else None

    def _call(self, fn: Callable):
        delay = 2.0
        for attempt in range(self.s.max_retries):
            try:
                return fn()
            except errors.APIError as e:
                if not self._retryable(e) or attempt == self.s.max_retries - 1:
                    raise self._safe_api_error(e) from None
                wait = self._server_delay(e) or delay
                log.warning(
                    "Gemini API status=%s retrying_in=%.1fs attempt=%d",
                    getattr(e, "code", "unknown"),
                    wait,
                    attempt + 1,
                )
                time.sleep(wait)
                delay = min(delay * 2, 60)
            except (TimeoutError, ConnectionError, OSError) as exc:
                log.warning("Gemini API request failed status=network")
                raise self._safe_api_error(exc) from None
            except Exception:
                log.warning("Gemini API request failed status=unknown")
                raise GeminiClientError("Gemini request failed.") from None

    # ------------------------------------------------------------------ embeddings
    def embed(
        self,
        texts: list[str],
        task_type: str = "RETRIEVAL_DOCUMENT",
        progress: Optional[Callable[[int, int], None]] = None,
    ) -> np.ndarray:
        """Return L2-normalised float32 embeddings, shape (len(texts), dim).

        task_type: RETRIEVAL_DOCUMENT | RETRIEVAL_QUERY | SEMANTIC_SIMILARITY
        """
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        vectors: list[list[float]] = []
        bs = self.s.embed_batch_size
        for i in range(0, len(texts), bs):
            batch = texts[i : i + bs]
            wait = self.s.embed_min_interval - (time.monotonic() - self._last_embed_call)
            if wait > 0:
                time.sleep(wait)
            resp = self._call(
                lambda b=batch: self.client.models.embed_content(
                    model=self.s.embed_model,
                    contents=b,
                    config=types.EmbedContentConfig(
                        task_type=task_type, output_dimensionality=self.dim
                    ),
                )
            )
            self._last_embed_call = time.monotonic()
            vectors.extend(e.values for e in resp.embeddings)
            if progress:
                progress(min(i + bs, len(texts)), len(texts))

        arr = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms  # truncated MRL embeddings must be re-normalised

    # ------------------------------------------------------------------ generation
    def _gen_config(self, system: Optional[str], temperature: float):
        return types.GenerateContentConfig(system_instruction=system, temperature=temperature)

    def generate(self, prompt: str, system: Optional[str] = None, temperature: float = 0.0) -> str:
        resp = self._call(
            lambda: self.client.models.generate_content(
                model=self.s.gen_model, contents=prompt, config=self._gen_config(system, temperature)
            )
        )
        return (resp.text or "").strip()

    def generate_stream(
        self, prompt: str, system: Optional[str] = None, temperature: float = 0.2
    ) -> Iterator[str]:
        delay = 2.0
        for attempt in range(self.s.max_retries):
            started = False
            try:
                stream = self.client.models.generate_content_stream(
                    model=self.s.gen_model, contents=prompt, config=self._gen_config(system, temperature)
                )
                for chunk in stream:
                    if chunk.text:
                        started = True
                        yield chunk.text
                return
            except errors.APIError as e:
                if started or not self._retryable(e) or attempt == self.s.max_retries - 1:
                    raise self._safe_api_error(e) from None
                wait = self._server_delay(e) or delay
                log.warning(
                    "Gemini streaming API status=%s retrying_in=%.1fs",
                    getattr(e, "code", "unknown"),
                    wait,
                )
                time.sleep(wait)
                delay = min(delay * 2, 60)
            except (TimeoutError, ConnectionError, OSError) as exc:
                log.warning("Gemini streaming API request failed status=network")
                raise self._safe_api_error(exc) from None
            except Exception:
                log.warning("Gemini streaming API request failed status=unknown")
                raise GeminiClientError("Gemini request failed.") from None
