"""Semantic chunking.

Algorithm
---------
1. Split text into sentences.
2. Embed every sentence together with `buffer_size` neighbours on each side
   (a sliding window gives smoother, less noisy similarity signals).
3. Compute the cosine distance between consecutive windows.
4. Place a breakpoint wherever the distance is above the `breakpoint_percentile`
   percentile -> topic shifts become chunk boundaries.
5. Enforce size limits: merge tiny groups, split oversized ones.
6. Optionally prepend `overlap_sentences` sentences of the previous chunk for context.
"""
from __future__ import annotations

import re
from typing import Callable, Literal, Optional

import numpy as np

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_PARA_SPLIT = re.compile(r"\n\s*\n")
_RECURSIVE_SENTENCE_END = re.compile(
    r'[.!?][\'"”’)\]}]*(?=\s|$)'
)

EmbedFn = Callable[[list[str]], np.ndarray]  # must return L2-normalised rows

ChunkingStrategy = Literal["fixed", "sentence", "recursive", "semantic"]


class FixedSizeChunker:
    """Split text deterministically by character count."""

    def __init__(self, chunk_size: int = 1000, overlap: int = 100):
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
            raise TypeError("chunk_size must be a positive integer")
        if chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer")
        if isinstance(overlap, bool) or not isinstance(overlap, int):
            raise TypeError("overlap must be a non-negative integer smaller than chunk_size")
        if overlap < 0 or overlap >= chunk_size:
            raise ValueError("overlap must be non-negative and smaller than chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap

    def split(self, text: str) -> list[str]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if not text or text.isspace():
            return []

        chunks: list[str] = []
        start = 0
        step = self.chunk_size - self.overlap
        if step <= 0:
            raise RuntimeError("fixed chunk stride must be positive")

        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            chunks.append(text[start:end])
            if end == len(text):
                break
            start += step
        return chunks


class SentenceChunker:
    """Group complete sentences up to a maximum character size."""

    def __init__(
        self,
        min_chunk_chars: int = 300,
        max_chunk_chars: int = 1800,
        overlap_sentences: int = 1,
    ):
        if isinstance(min_chunk_chars, bool) or not isinstance(min_chunk_chars, int):
            raise TypeError("min_chunk_chars must be a positive integer")
        if min_chunk_chars < 1:
            raise ValueError("min_chunk_chars must be greater than zero")
        if isinstance(max_chunk_chars, bool) or not isinstance(max_chunk_chars, int):
            raise TypeError("max_chunk_chars must be a positive integer")
        if max_chunk_chars < 1:
            raise ValueError("max_chunk_chars must be greater than zero")
        if max_chunk_chars < min_chunk_chars:
            raise ValueError("max_chunk_chars must be >= min_chunk_chars")
        if isinstance(overlap_sentences, bool) or not isinstance(overlap_sentences, int):
            raise TypeError("overlap_sentences must be a non-negative integer")
        if overlap_sentences < 0:
            raise ValueError("overlap_sentences must be non-negative")
        self.min_chars = min_chunk_chars
        self.max_chars = max_chunk_chars
        self.overlap = overlap_sentences

    def split(self, text: str) -> list[str]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        sentences = split_sentences(text, self.max_chars)
        if not sentences:
            return []
        groups: list[list[str]] = []
        current: list[str] = []
        for sentence in sentences:
            if current and _chars(current + [sentence]) > self.max_chars:
                groups.append(current)
                current = []
            current.append(sentence)
        if current:
            groups.append(current)

        merged: list[list[str]] = []
        for group in groups:
            if (
                merged
                and (_chars(merged[-1]) < self.min_chars or _chars(group) < self.min_chars)
                and _chars(merged[-1] + group) <= self.max_chars
            ):
                merged[-1] = merged[-1] + group
            else:
                merged.append(group)
        if (
            len(merged) > 1
            and _chars(merged[-1]) < self.min_chars
            and _chars(merged[-2] + merged[-1]) <= self.max_chars
        ):
            merged[-2] = merged[-2] + merged.pop()

        chunks: list[str] = []
        for i, group in enumerate(merged):
            prefix: list[str] = []
            if i > 0 and self.overlap:
                available = merged[i - 1][-self.overlap:]
                for candidate_count in range(len(available), 0, -1):
                    candidate_prefix = available[-candidate_count:]
                    if _chars(candidate_prefix + group) <= self.max_chars:
                        prefix = candidate_prefix
                        break
            chunks.append(" ".join(prefix + group).strip())
        return chunks


class RecursiveCharacterChunker:
    """Recursively split on paragraphs, lines, sentences, then whitespace."""

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 100,
        separators: Optional[list[str]] = None,
        *,
        overlap: Optional[int] = None,
    ):
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
            raise TypeError("chunk_size must be a positive integer")
        if chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer")

        if overlap is not None:
            if chunk_overlap != 100 and chunk_overlap != overlap:
                raise ValueError("overlap and chunk_overlap must not conflict")
            chunk_overlap = overlap
        if isinstance(chunk_overlap, bool) or not isinstance(chunk_overlap, int):
            raise TypeError("overlap must be a non-negative integer smaller than chunk_size")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be non-negative and smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        if separators is None:
            self.separators = ["\n\n", "\n", ". ", " ", ""]
        else:
            if not isinstance(separators, list):
                raise TypeError("separators must be a list of strings")
            if any(not isinstance(separator, str) for separator in separators):
                raise TypeError("separators must contain only strings")
            if "" in separators and separators[-1] != "":
                raise ValueError("the character separator '' must be last")
            self.separators = separators or [""]

    def split(self, text: str) -> list[str]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if not text or text.isspace():
            return []

        chunks: list[str] = []
        start = 0
        text_length = len(text)

        while start < text_length:
            if text_length - start <= self.chunk_size:
                chunks.append(text[start:text_length])
                break

            window_end = start + self.chunk_size
            end = self._natural_boundary(text, start, window_end)
            chunks.append(text[start:end])

            if end >= text_length:
                break
            start = end - self.chunk_overlap
            if start < 0:
                start = 0
        return chunks

    def _natural_boundary(self, text: str, start: int, window_end: int) -> int:
        lower = start + self.chunk_overlap

        for separator in self.separators:
            if separator == "":
                break

            if separator in {"\n\n", "\n"}:
                pos = text.rfind(separator, lower, window_end)
                if pos >= lower:
                    end = pos + len(separator)
                    if end - start > self.chunk_overlap:
                        return end
                continue

            if separator in {". ", "! ", "? ", ".\n", "!\n", "?\n"}:
                matches = list(
                    _RECURSIVE_SENTENCE_END.finditer(text, lower, window_end)
                )
                if matches:
                    end = matches[-1].end()
                    if end <= window_end and end - start > self.chunk_overlap:
                        return end
                continue

            pos = text.rfind(separator, lower, window_end)
            if pos >= lower:
                end = pos + len(separator)
                if end <= window_end and end - start > self.chunk_overlap:
                    return end

        return window_end


def _chars(sentences: list[str]) -> int:
    return sum(len(s) for s in sentences) + max(len(sentences) - 1, 0)


def split_sentences(text: str, max_chars: int = 1800) -> list[str]:
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if isinstance(max_chars, bool) or not isinstance(max_chars, int):
        raise TypeError("max_chars must be a positive integer")
    if max_chars <= 0:
        raise ValueError("max_chars must be greater than zero")
    if not text or text.isspace():
        return []

    sentences: list[str] = []
    for para in _PARA_SPLIT.split(text):
        para = re.sub(r"\s+", " ", para).strip()
        if not para:
            continue

        pieces: list[str] = []
        start = 0
        for match in _RECURSIVE_SENTENCE_END.finditer(para):
            end = match.end()
            if end > start:
                pieces.append(para[start:end].strip())
                start = end
                while start < len(para) and para[start].isspace():
                    start += 1
        if start < len(para):
            pieces.append(para[start:].strip())

        for sentence in pieces:
            if not sentence:
                continue
            while len(sentence) > max_chars:
                cut = sentence.rfind(" ", 0, max_chars)
                cut = cut if cut > 0 else max_chars
                pieces_chunk = sentence[:cut].strip()
                if pieces_chunk:
                    sentences.append(pieces_chunk)
                sentence = sentence[cut:].strip()
            if sentence:
                sentences.append(sentence)
    return sentences


class SemanticChunker:
    def __init__(
        self,
        embed_fn: EmbedFn,
        *,
        breakpoint_percentile: float = 90.0,
        buffer_size: int = 1,
        min_chunk_chars: int = 300,
        max_chunk_chars: int = 1800,
        overlap_sentences: int = 1,
    ):
        if not callable(embed_fn):
            raise TypeError("embed_fn must be callable")

        if isinstance(breakpoint_percentile, bool) or not isinstance(
            breakpoint_percentile, (int, float)
        ):
            raise TypeError("breakpoint_percentile must be a number")
        percentile = float(breakpoint_percentile)
        if not np.isfinite(percentile):
            raise ValueError("breakpoint_percentile must be finite")
        if not 0.0 <= percentile <= 100.0:
            raise ValueError("breakpoint_percentile must be between 0 and 100")

        integer_parameters = {
            "buffer_size": (buffer_size, 0),
            "min_chunk_chars": (min_chunk_chars, 1),
            "max_chunk_chars": (max_chunk_chars, 1),
            "overlap_sentences": (overlap_sentences, 0),
        }
        for name, (value, minimum) in integer_parameters.items():
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value < minimum:
                raise ValueError(
                    f"{name} must be {'non-negative' if minimum == 0 else 'greater than zero'}"
                )
        if min_chunk_chars > max_chunk_chars:
            raise ValueError("min_chunk_chars must be <= max_chunk_chars")

        self.embed_fn = embed_fn
        self.percentile = percentile
        self.buffer = buffer_size
        self.min_chars = min_chunk_chars
        self.max_chars = max_chunk_chars
        self.overlap = overlap_sentences

    # ------------------------------------------------------------------ public
    def split(self, text: str) -> list[str]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if not text or text.isspace():
            return []
        sentences = split_sentences(text, self.max_chars)
        if not sentences:
            return []
        if len(sentences) < 3:
            chunks = [" ".join(sentences)]
            return self._fit_rendered_chunks(chunks)
        groups = self._semantic_groups(sentences)
        groups = self._enforce_sizes(groups)
        return self._render(groups)

    # ------------------------------------------------------------------ internals
    def _semantic_groups(self, sentences: list[str]) -> list[list[str]]:
        n, b = len(sentences), self.buffer
        windows = [" ".join(sentences[max(0, i - b) : min(n, i + b + 1)]) for i in range(n)]
        try:
            emb = np.asarray(self.embed_fn(windows))
        except Exception as exc:
            raise RuntimeError("Embedding function failed") from exc

        if emb.ndim != 2:
            raise ValueError("Embedding output must be a 2-dimensional numeric array")
        if emb.shape[0] != n:
            raise ValueError(
                f"Embedding output must contain {n} embeddings, got {emb.shape[0]}"
            )
        if emb.shape[1] == 0:
            raise ValueError("Embedding vectors must have a positive dimension")
        if np.issubdtype(emb.dtype, np.complexfloating):
            raise TypeError("Embedding output must contain real numeric values")
        if not np.issubdtype(emb.dtype, np.number):
            raise TypeError("Embedding output must contain numeric values")

        try:
            emb = np.ascontiguousarray(emb, dtype=np.float32)
        except (TypeError, ValueError, OverflowError) as exc:
            raise TypeError("Embedding output must contain float-compatible values") from exc
        if not np.isfinite(emb).all():
            raise ValueError("Embedding output contains NaN or infinite values")

        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        safe_norms = np.where(norms == 0.0, 1.0, norms)
        emb = emb / safe_norms
        distances = 1.0 - np.einsum("ij,ij->i", emb[:-1], emb[1:])
        threshold = np.percentile(distances, self.percentile)

        groups: list[list[str]] = []
        current = [sentences[0]]
        for i, d in enumerate(distances):
            if d > threshold:
                groups.append(current)
                current = []
            current.append(sentences[i + 1])
        groups.append(current)
        return groups

    def _enforce_sizes(self, groups: list[list[str]]) -> list[list[str]]:
        # 1) split oversized groups
        sized: list[list[str]] = []
        sized_lens: list[int] = []
        for g in groups:
            cur: list[str] = []
            cur_len = 0
            for s in g:
                s_len = len(s)
                if cur and cur_len + 1 + s_len > self.max_chars:
                    sized.append(cur)
                    sized_lens.append(cur_len)
                    cur = []
                    cur_len = 0
                cur_len = cur_len + 1 + s_len if cur else s_len
                cur.append(s)
            if cur:
                sized.append(cur)
                sized_lens.append(cur_len)

        # 2) merge undersized groups into neighbours (without exceeding max)
        merged: list[list[str]] = []
        merged_lens: list[int] = []
        for g, g_len in zip(sized, sized_lens):
            if (
                merged
                and merged_lens[-1] < self.min_chars
                and merged_lens[-1] + 1 + g_len <= self.max_chars
            ):
                merged[-1].extend(g)
                merged_lens[-1] += 1 + g_len
            else:
                merged.append(g)
                merged_lens.append(g_len)
        if (
            len(merged) > 1
            and merged_lens[-1] < self.min_chars
            and merged_lens[-2] + 1 + merged_lens[-1] <= self.max_chars
        ):
            merged[-2].extend(merged.pop())
        return merged

    def _render(self, groups: list[list[str]]) -> list[str]:
        chunks: list[str] = []
        for i, g in enumerate(groups):
            prefix: list[str] = []
            if i > 0 and self.overlap > 0:
                previous_sentences = groups[i - 1]
                max_count = min(self.overlap, len(previous_sentences))
                if max_count > 0:
                    base_len = _chars(g)
                    has_base = bool(g)
                    best_count = 0
                    prefix_len = 0
                    for offset in range(1, max_count + 1):
                        sentence = previous_sentences[-offset]
                        prefix_len = (
                            len(sentence)
                            if offset == 1
                            else prefix_len + 1 + len(sentence)
                        )
                        total_len = (
                            prefix_len + 1 + base_len if has_base else prefix_len
                        )
                        if total_len <= self.max_chars:
                            best_count = offset
                        else:
                            break
                    if best_count > 0:
                        prefix = previous_sentences[-best_count:]

            combined = prefix + g if prefix else g
            chunks.extend(self._pack_sentences(combined))
        return chunks

    def _pack_sentences(self, sentences: list[str]) -> list[str]:
        chunks: list[str] = []
        current: list[str] = []
        current_len = 0

        for sentence in sentences:
            sentence_len = len(sentence)
            if sentence_len > self.max_chars:
                if current:
                    chunks.append(" ".join(current))
                    current = []
                    current_len = 0
                chunks.extend(
                    sentence[offset:offset + self.max_chars]
                    for offset in range(0, sentence_len, self.max_chars)
                )
                continue

            candidate_len = current_len + 1 + sentence_len if current else sentence_len
            if candidate_len <= self.max_chars:
                current.append(sentence)
                current_len = candidate_len
                continue

            if current:
                chunks.append(" ".join(current))
            current = [sentence]
            current_len = sentence_len
        if current:
            chunks.append(" ".join(current))
        return chunks

    def _fit_rendered_chunks(self, chunks: list[str]) -> list[str]:
        fitted: list[str] = []
        for chunk in chunks:
            start = 0
            while start < len(chunk):
                fitted.append(chunk[start:start + self.max_chars])
                start += self.max_chars
        return fitted


def create_chunker(
    strategy: str,
    *,
    embed_fn: Optional[EmbedFn] = None,
    breakpoint_percentile: float = 90.0,
    buffer_size: int = 1,
    min_chunk_chars: int = 300,
    max_chunk_chars: int = 1800,
    overlap_sentences: int = 1,
    chunk_size: Optional[int] = None,
    overlap: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
):
    """Create a chunker from a strategy name."""
    if not isinstance(strategy, str):
        raise TypeError("strategy must be a string")
    normalized_name = strategy.strip().lower()
    if not normalized_name:
        raise ValueError("chunking strategy must not be empty")

    aliases = {
        "fixed": "fixed",
        "fixed_size": "fixed",
        "character": "fixed",
        "sentence": "sentence",
        "recursive_character": "recursive",
        "recursive": "recursive",
        "semantic": "semantic",
    }
    normalized = aliases.get(normalized_name)
    if normalized is None:
        raise ValueError(
            f"Unknown chunking strategy '{normalized_name}'. "
            "Choose fixed, sentence, recursive, or semantic."
        )

    if isinstance(overlap_sentences, bool) or not isinstance(overlap_sentences, int):
        raise TypeError("overlap_sentences must be an integer")
    if overlap_sentences < 0:
        raise ValueError("overlap_sentences must be non-negative")

    if normalized in {"sentence", "semantic"}:
        if isinstance(min_chunk_chars, bool) or not isinstance(min_chunk_chars, int):
            raise TypeError("min_chunk_chars must be an integer")
        if isinstance(max_chunk_chars, bool) or not isinstance(max_chunk_chars, int):
            raise TypeError("max_chunk_chars must be an integer")
        if min_chunk_chars < 1:
            raise ValueError("min_chunk_chars must be greater than zero")
        if max_chunk_chars < min_chunk_chars:
            raise ValueError("max_chunk_chars must be >= min_chunk_chars")

    character_size = chunk_size if chunk_size is not None else max_chunk_chars
    character_overlap = overlap if overlap is not None else chunk_overlap
    if normalized in {"fixed", "recursive"}:
        if isinstance(character_size, bool) or not isinstance(character_size, int):
            raise TypeError("chunk_size must be an integer")
        if character_size < 1:
            raise ValueError("chunk_size must be greater than zero")
        if overlap is not None and chunk_overlap is not None and overlap != chunk_overlap:
            raise ValueError("overlap and chunk_overlap must not conflict")
        if character_overlap is None:
            character_overlap = min(
                overlap_sentences * 100,
                character_size - 1,
            )
        if isinstance(character_overlap, bool) or not isinstance(character_overlap, int):
            raise TypeError("overlap must be an integer")
        if character_overlap < 0 or character_overlap >= character_size:
            raise ValueError(
                "overlap must be non-negative and smaller than chunk_size"
            )

    if normalized == "fixed":
        return FixedSizeChunker(
            chunk_size=character_size,
            overlap=character_overlap,
        )
    if normalized == "sentence":
        return SentenceChunker(
            min_chunk_chars=min_chunk_chars,
            max_chunk_chars=max_chunk_chars,
            overlap_sentences=overlap_sentences,
        )
    if normalized == "recursive":
        return RecursiveCharacterChunker(
            chunk_size=character_size,
            chunk_overlap=character_overlap,
        )
    if embed_fn is None:
        raise ValueError("An embedding function is required for semantic chunking")
    return SemanticChunker(
        embed_fn,
        breakpoint_percentile=breakpoint_percentile,
        buffer_size=buffer_size,
        min_chunk_chars=min_chunk_chars,
        max_chunk_chars=max_chunk_chars,
        overlap_sentences=overlap_sentences,
    )


def chunk_text(
    text: str,
    strategy: str = "recursive",
    *,
    embed_fn: Optional[EmbedFn] = None,
    **kwargs,
) -> list[str]:
    """Convenience function for chunking text with a named strategy."""
    return create_chunker(
        strategy,
        embed_fn=embed_fn,
        **kwargs,
    ).split(text)
