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
        if min_chunk_chars < 1:
            raise ValueError("min_chunk_chars must be greater than zero")
        if max_chunk_chars < min_chunk_chars:
            raise ValueError("max_chunk_chars must be >= min_chunk_chars")
        if overlap_sentences < 0:
            raise ValueError("overlap_sentences must be non-negative")
        self.min_chars = min_chunk_chars
        self.max_chars = max_chunk_chars
        self.overlap = overlap_sentences

    def split(self, text: str) -> list[str]:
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

        if len(groups) > 1:
            for i in range(len(groups) - 1):
                if _chars(groups[i]) < self.min_chars:
                    continue

        chunks = []
        for i, group in enumerate(groups):
            prefix = groups[i - 1][-self.overlap:] if i > 0 and self.overlap else []
            chunks.append(" ".join(prefix + group).strip())
        return chunks


class RecursiveCharacterChunker:
    """Recursively split on paragraphs, lines, sentences, then whitespace."""

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 100,
        separators: Optional[list[str]] = None,
    ):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be non-negative and smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", ". ", " ", ""]

    def split(self, text: str) -> list[str]:
        text = text.strip()
        if not text:
            return []
        pieces = self._split_text(text, self.separators)
        return self._merge(pieces)

    def _split_text(self, text: str, separators: list[str]) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text]
        separator = separators[0] if separators else ""
        remaining = separators[1:] if separators else []
        if separator:
            parts = text.split(separator)
        else:
            parts = [text[i:i + self.chunk_size] for i in range(0, len(text), self.chunk_size)]

        result: list[str] = []
        for part in parts:
            if len(part) <= self.chunk_size:
                result.append(part.strip())
            elif remaining:
                result.extend(self._split_text(part, remaining))
            else:
                result.extend(part[i:i + self.chunk_size].strip()
                              for i in range(0, len(part), self.chunk_size))
        return [p for p in result if p]

    def _merge(self, pieces: list[str]) -> list[str]:
        chunks: list[str] = []
        current = ""
        for piece in pieces:
            candidate = f"{current} {piece}".strip() if current else piece
            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                current = piece
        if current:
            chunks.append(current)

        if self.chunk_overlap and len(chunks) > 1:
            overlapped = []
            for i, chunk in enumerate(chunks):
                if i == 0:
                    overlapped.append(chunk)
                    continue
                tail = chunks[i - 1][-self.chunk_overlap:].strip()
                merged = f"{tail} {chunk}".strip()
                overlapped.append(merged if len(merged) <= self.chunk_size * 2 else chunk)
            chunks = overlapped
        return chunks


def _chars(sentences: list[str]) -> int:
    return sum(len(s) for s in sentences) + max(len(sentences) - 1, 0)


def split_sentences(text: str, max_chars: int = 1800) -> list[str]:
    sentences: list[str] = []
    for para in _PARA_SPLIT.split(text):
        para = re.sub(r"\s+", " ", para).strip()
        if not para:
            continue
        for s in _SENT_SPLIT.split(para):
            s = s.strip()
            if not s:
                continue
            while len(s) > max_chars:  # hard-split pathological sentences
                cut = s.rfind(" ", 0, max_chars)
                cut = cut if cut > 0 else max_chars
                sentences.append(s[:cut].strip())
                s = s[cut:].strip()
            if s:
                sentences.append(s)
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
        self.embed_fn = embed_fn
        self.percentile = breakpoint_percentile
        self.buffer = buffer_size
        self.min_chars = min_chunk_chars
        self.max_chars = max_chunk_chars
        self.overlap = overlap_sentences

    # ------------------------------------------------------------------ public
    def split(self, text: str) -> list[str]:
        sentences = split_sentences(text, self.max_chars)
        if not sentences:
            return []
        if len(sentences) < 3:
            return [" ".join(sentences)]
        groups = self._semantic_groups(sentences)
        groups = self._enforce_sizes(groups)
        return self._render(groups)

    # ------------------------------------------------------------------ internals
    def _semantic_groups(self, sentences: list[str]) -> list[list[str]]:
        n, b = len(sentences), self.buffer
        windows = [" ".join(sentences[max(0, i - b) : min(n, i + b + 1)]) for i in range(n)]
        emb = self.embed_fn(windows)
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
        for g in groups:
            cur: list[str] = []
            for s in g:
                if cur and _chars(cur + [s]) > self.max_chars:
                    sized.append(cur)
                    cur = []
                cur.append(s)
            if cur:
                sized.append(cur)

        # 2) merge undersized groups into neighbours (without exceeding max)
        merged: list[list[str]] = []
        for g in sized:
            if merged and _chars(merged[-1]) < self.min_chars and _chars(merged[-1] + g) <= self.max_chars:
                merged[-1] = merged[-1] + g
            else:
                merged.append(g)
        if len(merged) > 1 and _chars(merged[-1]) < self.min_chars and _chars(merged[-2] + merged[-1]) <= self.max_chars:
            merged[-2] = merged[-2] + merged.pop()
        return merged

    def _render(self, groups: list[list[str]]) -> list[str]:
        chunks = []
        for i, g in enumerate(groups):
            prefix = groups[i - 1][-self.overlap :] if (i > 0 and self.overlap > 0) else []
            chunks.append(" ".join(prefix + g))
        return chunks


def create_chunker(
    strategy: str,
    *,
    embed_fn: Optional[EmbedFn] = None,
    breakpoint_percentile: float = 90.0,
    buffer_size: int = 1,
    min_chunk_chars: int = 300,
    max_chunk_chars: int = 1800,
    overlap_sentences: int = 1,
):
    """Create a chunker from a strategy name."""
    strategy = strategy.strip().lower()
    aliases = {
        "fixed_size": "fixed",
        "character": "fixed",
        "sentence": "sentence",
        "recursive_character": "recursive",
        "recursive": "recursive",
        "semantic": "semantic",
    }
    normalized = aliases.get(strategy)
    if normalized is None:
        raise ValueError(
            f"Unknown chunking strategy '{strategy}'. "
            "Choose fixed, sentence, recursive, or semantic."
        )
    if normalized == "fixed":
        return FixedSizeChunker(
            chunk_size=max_chunk_chars,
            overlap=min(overlap_sentences * 100, max_chunk_chars - 1),
        )
    if normalized == "sentence":
        return SentenceChunker(
            min_chunk_chars=min_chunk_chars,
            max_chunk_chars=max_chunk_chars,
            overlap_sentences=overlap_sentences,
        )
    if normalized == "recursive":
        return RecursiveCharacterChunker(
            chunk_size=max_chunk_chars,
            chunk_overlap=min(overlap_sentences * 100, max_chunk_chars - 1),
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
