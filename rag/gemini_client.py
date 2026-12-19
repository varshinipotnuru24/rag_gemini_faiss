"""Thin wrapper around the google-genai SDK: embeddings + generation with free-tier-safe retries."""

from __future__ import annotations

import logging
import re
import random
import time
from email.utils import parsedate_to_datetime
from datetime import datetime, timezone
from typing import Callable, Iterator, Optional

import numpy as np
from google import genai
from google.genai import types

from .config import Settings
from .privacy import require_gemini_consent

log = logging.getLogger(__name__)

_RETRY_HINT = re.compile(
    r"retry(?:\s+in|Delay\W+)\s*([\d.]+)\s*s",
    re.IGNORECASE
)


class GeminiClientError(RuntimeError):
    """Safe, user-facing Gemini API error."""


class GeminiClient:

    def __init__(self, settings: Settings):
        api_key = settings.api_key

        require_gemini_consent(
            getattr(settings, "gemini_data_processing_acknowledged", False)
        )

        if not isinstance(api_key, str) or not api_key:
            raise ValueError(
                "GEMINI_API_KEY is missing. Put it in .env or enter it in the UI."
            )

        if api_key.strip() != api_key:
            raise ValueError("GEMINI_API_KEY is invalid.")

        if any(ord(char) < 33 or ord(char) > 126 for char in api_key):
            raise ValueError("GEMINI_API_KEY is invalid.")

        if api_key.lower() in {
            "your_api_key_here",
            "changeme",
            "replace-me"
        }:
            raise ValueError(
                "GEMINI_API_KEY is missing. Put in .env or enter it in the UI."
            )

        self.s = settings
        self.dim = settings.embed_dim

        try:
            self.client = genai.Client(api_key=settings.api_key)
        except Exception:
            raise GeminiClientError(
                "Gemini client initialization failed."
            ) from None

        self._last_embed_call = 0.0

    @staticmethod
    def _safe_api_error(exc: Exception) -> GeminiClientError:
        code = getattr(exc, "code", None)

        if code in (401, 403):
            return GeminiClientError("Gemini authentication failed.")

        if code == 429:
            return GeminiClientError(
                "Gemini rate limit reached. Please retry later."
            )

        if code in (408, 504):
            return GeminiClientError("Gemini request timed out.")

        if code in (500, 502, 503):
            return GeminiClientError(
                "Gemini service is temporarily unavailable."
            )

        if isinstance(exc, (TimeoutError, ConnectionError)):
            return GeminiClientError(
                "Gemini request timed out or the network was unavailable."
            )

        return GeminiClientError("Gemini request failed.")

    # Retry helpers

    @staticmethod
    def _retryable(exc: Exception) -> bool:
        code = getattr(exc, "code", None)

        if code in (401, 403, 400, 422):
            return False

        if code is not None:
            try:
                code = int(code)
            except (TypeError, ValueError):
                return isinstance(
                    exc,
                    (TimeoutError, ConnectionError, OSError)
                )

            return code in (408, 429, 500, 502, 503, 504)

        return isinstance(
            exc,
            (TimeoutError, ConnectionError, OSError)
        )

    @staticmethod
    def _server_delay(exc: Exception) -> Optional[float]:
        match = _RETRY_HINT.search(str(exc))
        return float(match.group(1)) + 1.0 if match else None

    @staticmethod
    def _retry_after(exc: Exception) -> Optional[float]:
        candidates = []

        response = getattr(exc, "response", None)

        if response is not None:
            candidates.append(getattr(response, "headers", None))

        candidates.append(getattr(exc, "headers", None))

        retry_after = getattr(exc, "retry_after", None)

        if retry_after is not None:
            candidates.append({"Retry-After": str(retry_after)})

        for headers in candidates:
            if not headers:
                continue

            try:
                value = (
                    headers.get("Retry-After")
                    or headers.get("retry-after")
                )
            except AttributeError:
                continue

            if value is None:
                continue

            try:
                seconds = float(value)

                if seconds >= 0:
                    return seconds

            except (TypeError, ValueError):
                try:
                    retry_date = parsedate_to_datetime(str(value))

                    if retry_date.tzinfo is None:
                        retry_date = retry_date.replace(
                            tzinfo=timezone.utc
                        )

                    return max(
                        0.0,
                        (
                            retry_date - datetime.now(timezone.utc)
                        ).total_seconds()
                    )

                except (TypeError, ValueError, OverflowError):
                    continue

        return None

    def _retry_delay(self, exc: Exception, attempt: int) -> float:
        retry_after = self._retry_after(exc)

        if retry_after is not None:
            return retry_after + random.uniform(0.0, 0.25)

        server_delay = self._server_delay(exc)

        if server_delay is not None:
            return server_delay

        base = min(60.0, 2.0 ** attempt)

        return base * random.uniform(0.5, 1.5)

    def _call(self, fn: Callable):
        max_attempts = max(1, int(self.s.max_retries))

        for attempt in range(max_attempts):
            try:
                return fn()

            except Exception as exc:
                response = getattr(exc, "response", None)

                status = (
                    getattr(exc, "code", None)
                    or getattr(exc, "status_code", None)
                    or getattr(response, "status_code", None)
                    or "unknown"
                )

                log.error(
                    "GEMINI_DIAGNOSTIC exception_type=%s status=%s",
                    type(exc).__name__,
                    status
                )

                if (
                    not self._retryable(exc)
                    or attempt >= max_attempts - 1
                ):
                    raise self._safe_api_error(exc) from None

                wait = min(self._retry_delay(exc, attempt), 60.0)

                log.warning(
                    "Gemini API retry status=%s wait=%.1fs attempt=%d",
                    status,
                    wait,
                    attempt + 1
                )

                time.sleep(wait)

    # Embeddings

    def embed(
        self,
        texts: list[str],
        task_type: str = "RETRIEVAL_DOCUMENT",
        progress: Optional[Callable[[int, int], None]] = None,
    ) -> np.ndarray:

        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        vectors: list[list[float]] = []
        bs = self.s.embed_batch_size

        for i in range(0, len(texts), bs):
            batch = texts[i:i + bs]

            wait = (
                self.s.embed_min_interval
                - (time.monotonic() - self._last_embed_call)
            )

            if wait > 0:
                time.sleep(wait)

            resp = self._call(
                lambda b=batch: self.client.models.embed_content(
                    model=self.s.embed_model,
                    contents=b,
                    config=types.EmbedContentConfig(
                        task_type=task_type,
                        output_dimensionality=self.dim,
                    ),
                )
            )

            self._last_embed_call = time.monotonic()

            embeddings = getattr(resp, "embeddings", None)

            if embeddings is None:
                raise GeminiClientError(
                    "Gemini returned invalid embeddings: missing embedding list."
                )

            if len(embeddings) != len(batch):
                raise GeminiClientError(
                    "Gemini returned invalid embeddings: count does not match input."
                )

            for embedding in embeddings:
                values = getattr(embedding, "values", None)

                if values is None:
                    raise GeminiClientError(
                        "Gemini returned invalid embeddings: empty embedding."
                    )

                try:
                    raw = np.asarray(values)

                except Exception:
                    raise GeminiClientError(
                        "Gemini returned invalid embeddings: non-numeric values."
                    ) from None

                if raw.ndim != 1 or raw.size == 0:
                    raise GeminiClientError(
                        "Gemini returned invalid embeddings: empty embedding."
                    )

                if raw.size != self.dim:
                    raise GeminiClientError(
                        "Gemini returned invalid embeddings: wrong dimension."
                    )

                if not np.issubdtype(raw.dtype, np.number):
                    raise GeminiClientError(
                        "Gemini returned invalid embeddings: non-numeric values."
                    )

                if np.issubdtype(raw.dtype, np.complexfloating):
                    raise GeminiClientError(
                        "Gemini returned invalid embeddings: non-numeric values."
                    )

                try:
                    vector = np.ascontiguousarray(
                        raw,
                        dtype=np.float32
                    )

                except (TypeError, ValueError, OverflowError):
                    raise GeminiClientError(
                        "Gemini returned invalid embeddings: non-numeric values."
                    ) from None

                if not np.isfinite(vector).all():
                    raise GeminiClientError(
                        "Gemini returned invalid embeddings: non-finite values."
                    )

                vectors.append(vector)

            if progress:
                progress(
                    min(i + bs, len(texts)),
                    len(texts)
                )

        arr = np.asarray(vectors, dtype=np.float32)

        norms = np.linalg.norm(
            arr,
            axis=1,
            keepdims=True
        )

        norms[norms == 0] = 1.0

        return arr / norms

    # Generation

    def _gen_config(
        self,
        system: Optional[str],
        temperature: float
    ):
        return types.GenerateContentConfig(
            system_instruction=system,
            temperature=temperature
        )

    def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.0
    ) -> str:

        resp = self._call(
            lambda: self.client.models.generate_content(
                model=self.s.gen_model,
                contents=prompt,
                config=self._gen_config(system, temperature)
            )
        )

        return (resp.text or "").strip()

    def generate_stream(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.2
    ) -> Iterator[str]:

        max_attempts = max(1, int(self.s.max_retries))

        for attempt in range(max_attempts):
            started = False

            try:
                stream = self.client.models.generate_content_stream(
                    model=self.s.gen_model,
                    contents=prompt,
                    config=self._gen_config(system, temperature)
                )

                for chunk in stream:
                    if chunk.text:
                        started = True
                        yield chunk.text

                return

            except Exception as exc:
                response = getattr(exc, "response", None)

                status = (
                    getattr(exc, "code", None)
                    or getattr(exc, "status_code", None)
                    or getattr(response, "status_code", None)
                    or "unknown"
                )

                log.error(
                    "GEMINI_DIAGNOSTIC exception_type=%s status=%s",
                    type(exc).__name__,
                    status
                )

                if (
                    started
                    or not self._retryable(exc)
                    or attempt >= max_attempts - 1
                ):
                    raise self._safe_api_error(exc) from None

                wait = min(
                    self._retry_delay(exc, attempt),
                    60.0
                )

                log.warning(
                    "Gemini streaming retry status=%s wait=%.1fs attempt=%d",
                    status,
                    wait,
                    attempt + 1
                )

                time.sleep(wait)