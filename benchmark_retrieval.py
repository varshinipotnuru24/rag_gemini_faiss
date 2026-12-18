"""Standalone benchmark for HybridRetriever (dense, sparse BM25, and hybrid).

Uses synthetic corpus text and pre-generated L2-normalized float32 embeddings so
remote Gemini API latency is excluded and setup time is separated from measured
retrieval latency.

Run from the `rag_gemini_faiss` directory:
    python benchmark_retrieval.py
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import statistics
import tempfile
import time
import tracemalloc
from dataclasses import replace
from pathlib import Path
from typing import Callable

import numpy as np

from rag.config import Settings
from rag.retrieval import HybridRetriever
from rag.store import VectorStore

DEFAULT_SIZES = (1000, 5000, 10000)
DEFAULT_DIM = 768
DEFAULT_COLD_ITERS = 5
DEFAULT_WARM_ITERS = 50
DEFAULT_WARMUP = 5
CHUNKS_PER_DOC = 500
WORDS_PER_CHUNK = 50
VOCAB_SIZE = 2500
NUM_QUERIES = 20


class FakeEmbedClient:
    """Deterministic embedding stub backed by precomputed unit vectors."""

    def __init__(self, query_vectors: dict[str, np.ndarray]):
        self._query_vectors = query_vectors

    def embed(
        self,
        texts: list[str],
        task_type: str = "RETRIEVAL_QUERY",
    ) -> np.ndarray:
        rows = [self._query_vectors[text] for text in texts]
        return np.stack(rows, axis=0)


def _normalize_rows(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    safe_norms = np.where(norms == 0.0, np.float32(1.0), norms)
    return np.ascontiguousarray(vectors / safe_norms, dtype=np.float32)


def _build_synthetic_vocabulary(vocab_size: int) -> tuple[list[str], np.ndarray]:
    vocab = [f"term{i:04d}" for i in range(vocab_size)]
    # Zipf-like weights so terms span common, medium, and rare document frequencies.
    ranks = np.arange(1, vocab_size + 1, dtype=np.float64)
    probs = 1.0 / np.power(ranks, 0.85)
    probs /= probs.sum()
    return vocab, probs


def _build_queries(
    rng: np.random.Generator,
    vocab: list[str],
    probs: np.ndarray,
    dim: int,
    num_queries: int,
) -> tuple[list[str], dict[str, np.ndarray]]:
    queries: list[str] = []
    vectors = _normalize_rows(rng.standard_normal((num_queries, dim), dtype=np.float32))
    query_vectors: dict[str, np.ndarray] = {}

    for i in range(num_queries):
        q_len = 3 + (i % 4)  # 3 to 6 terms per query
        idx = rng.choice(len(vocab), size=q_len, replace=True, p=probs)
        query = " ".join(vocab[j] for j in idx)
        # Ensure unique keys in case of accidental collision.
        if query in query_vectors:
            query = f"{query} {vocab[i % len(vocab)]}"
        queries.append(query)
        query_vectors[query] = vectors[i]

    return queries, query_vectors


def _populate_store(
    store: VectorStore,
    n_chunks: int,
    dim: int,
    vocab: list[str],
    probs: np.ndarray,
    rng: np.random.Generator,
) -> float:
    start = time.perf_counter()
    token_matrix = rng.choice(
        len(vocab),
        size=(n_chunks, WORDS_PER_CHUNK),
        replace=True,
        p=probs,
    )
    embeddings = _normalize_rows(rng.standard_normal((n_chunks, dim), dtype=np.float32))

    doc_num = 0
    for offset in range(0, n_chunks, CHUNKS_PER_DOC):
        end = min(offset + CHUNKS_PER_DOC, n_chunks)
        pieces = [
            {
                "chunk_idx": local_idx,
                "page": (local_idx // 5) + 1,
                "text": " ".join(vocab[j] for j in token_matrix[offset + local_idx]),
            }
            for local_idx in range(end - offset)
        ]
        name = f"synthetic_{doc_num:03d}.txt"
        sha256 = hashlib.sha256(f"{n_chunks}:{name}".encode("utf-8")).hexdigest()
        store.add_document(
            name=name,
            sha256=sha256,
            pieces=pieces,
            embeddings=embeddings[offset:end],
        )
        doc_num += 1

    return (time.perf_counter() - start) * 1000.0


def _summarize(samples_ms: list[float]) -> tuple[float, float]:
    median_ms = statistics.median(samples_ms)
    p95_ms = float(np.percentile(samples_ms, 95))
    return median_ms, p95_ms


def _measure_timings(
    fn: Callable[[int], object],
    iterations: int,
    warmup: int = 0,
) -> tuple[float, float]:
    for i in range(warmup):
        fn(i)
    samples_ms: list[float] = []
    for i in range(iterations):
        start = time.perf_counter()
        fn(i)
        samples_ms.append((time.perf_counter() - start) * 1000.0)
    return _summarize(samples_ms)


def _measure_memory(fn: Callable[[], object]) -> tuple[float, float]:
    """Return (retained_delta_bytes, peak_bytes) for a single invocation."""
    gc.collect()
    tracemalloc.start()
    try:
        before, _ = tracemalloc.get_traced_memory()
        fn()
        after, peak = tracemalloc.get_traced_memory()
        return float(max(after - before, 0)), float(max(peak - before, 0))
    finally:
        tracemalloc.stop()


def benchmark_size(
    size: int,
    *,
    dim: int,
    cold_iters: int,
    warm_iters: int,
    warmup: int,
    settings: Settings,
    seed: int,
) -> dict[str, float]:
    rng = np.random.default_rng(seed + size)
    vocab, probs = _build_synthetic_vocabulary(VOCAB_SIZE)
    queries, query_vectors = _build_queries(rng, vocab, probs, dim, NUM_QUERIES)
    client = FakeEmbedClient(query_vectors)
    fetch_k = max(settings.top_k * settings.candidate_multiplier, 20)

    with tempfile.TemporaryDirectory() as tmpdir:
        store = VectorStore(Path(tmpdir) / "index", dim)
        try:
            setup_ms = _populate_store(store, size, dim, vocab, probs, rng)

            # 1) Cold BM25 initialization (fresh HybridRetriever per iteration).
            def cold_init(_: int) -> None:
                cold_retriever = HybridRetriever(store, client, settings)
                cold_retriever._ensure_bm25()

            cold_med_ms, cold_p95_ms = _measure_timings(cold_init, cold_iters)

            # Separate tracemalloc pass so tracing overhead does not skew timings.
            mem_holder: list[HybridRetriever] = []

            def cold_init_mem() -> None:
                r = HybridRetriever(store, client, settings)
                r._ensure_bm25()
                mem_holder.append(r)

            bm25_retained_bytes, bm25_peak_bytes = _measure_memory(cold_init_mem)
            mem_holder.clear()
            gc.collect()

            # 2) Warm retrieval measurements (BM25 pre-initialized before timing).
            retriever = HybridRetriever(store, client, settings)
            retriever._ensure_bm25()

            dense_med_ms, dense_p95_ms = _measure_timings(
                lambda i: retriever._dense(queries[i % len(queries)], fetch_k),
                warm_iters,
                warmup=warmup,
            )
            sparse_med_ms, sparse_p95_ms = _measure_timings(
                lambda i: retriever._sparse(queries[i % len(queries)], fetch_k),
                warm_iters,
                warmup=warmup,
            )
            hybrid_med_ms, hybrid_p95_ms = _measure_timings(
                lambda i: retriever.retrieve(queries[i % len(queries)]),
                warm_iters,
                warmup=warmup,
            )

            _, dense_peak_bytes = _measure_memory(
                lambda: retriever._dense(queries[0], fetch_k)
            )
            _, sparse_peak_bytes = _measure_memory(
                lambda: retriever._sparse(queries[0], fetch_k)
            )
            _, hybrid_peak_bytes = _measure_memory(
                lambda: retriever.retrieve(queries[0])
            )

            return {
                "size": size,
                "setup_ms": setup_ms,
                "cold_med_ms": cold_med_ms,
                "cold_p95_ms": cold_p95_ms,
                "dense_med_ms": dense_med_ms,
                "dense_p95_ms": dense_p95_ms,
                "sparse_med_ms": sparse_med_ms,
                "sparse_p95_ms": sparse_p95_ms,
                "hybrid_med_ms": hybrid_med_ms,
                "hybrid_p95_ms": hybrid_p95_ms,
                "bm25_retained_mb": bm25_retained_bytes / (1024 * 1024),
                "bm25_peak_mb": bm25_peak_bytes / (1024 * 1024),
                "dense_peak_kb": dense_peak_bytes / 1024,
                "sparse_peak_kb": sparse_peak_bytes / 1024,
                "hybrid_peak_kb": hybrid_peak_bytes / 1024,
            }
        finally:
            store.close()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark HybridRetriever.")
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=list(DEFAULT_SIZES),
        help="Corpus chunk counts to benchmark (default: 1000 5000 10000).",
    )
    parser.add_argument("--dim", type=int, default=DEFAULT_DIM)
    parser.add_argument("--cold-iters", type=int, default=DEFAULT_COLD_ITERS)
    parser.add_argument("--warm-iters", type=int, default=DEFAULT_WARM_ITERS)
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--fusion", choices=("rrf", "weighted"), default="rrf")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    settings = replace(
        Settings(),
        embed_dim=args.dim,
        top_k=args.top_k,
        alpha=args.alpha,
        fusion=args.fusion,
    )

    print("\nHYBRID RETRIEVAL BENCHMARK (synthetic data, stubbed embeddings)")
    print(
        f"dim={args.dim}, top_k={args.top_k}, "
        f"fetch_k={max(settings.top_k * settings.candidate_multiplier, 20)}, "
        f"alpha={args.alpha}, fusion={args.fusion}, "
        f"cold_iters={args.cold_iters}, warm_iters={args.warm_iters}, warmup={args.warmup}"
    )
    print("=" * 108)
    print(
        f"{'Chunks':>8} | {'Setup (ms)':>10} | "
        f"{'Cold BM25 med/p95':>19} | {'Dense med/p95':>15} | "
        f"{'Sparse med/p95':>16} | {'Hybrid med/p95':>16}"
    )
    print("-" * 108)

    results: list[dict[str, float]] = []
    for size in args.sizes:
        row = benchmark_size(
            size,
            dim=args.dim,
            cold_iters=args.cold_iters,
            warm_iters=args.warm_iters,
            warmup=args.warmup,
            settings=settings,
            seed=args.seed,
        )
        results.append(row)
        print(
            f"{row['size']:>8,} | {row['setup_ms']:>10.1f} | "
            f"{row['cold_med_ms']:>8.2f} / {row['cold_p95_ms']:>7.2f} | "
            f"{row['dense_med_ms']:>6.2f} / {row['dense_p95_ms']:>6.2f} | "
            f"{row['sparse_med_ms']:>6.2f} / {row['sparse_p95_ms']:>6.2f} | "
            f"{row['hybrid_med_ms']:>6.2f} / {row['hybrid_p95_ms']:>6.2f}"
        )

    print("=" * 108)
    print("\nPYTHON MEMORY USAGE (tracemalloc, separate pass)")
    print("-" * 92)
    print(
        f"{'Chunks':>8} | {'BM25 retained (MiB)':>19} | {'BM25 peak (MiB)':>15} | "
        f"{'Dense (KiB)':>11} | {'Sparse (KiB)':>12} | {'Hybrid (KiB)':>12}"
    )
    print("-" * 92)
    for row in results:
        print(
            f"{row['size']:>8,} | {row['bm25_retained_mb']:>19.2f} | "
            f"{row['bm25_peak_mb']:>15.2f} | {row['dense_peak_kb']:>11.1f} | "
            f"{row['sparse_peak_kb']:>12.1f} | {row['hybrid_peak_kb']:>12.1f}"
        )
    print("-" * 92)
    print("Note: Remote Gemini API latency is excluded; tracemalloc tracks Python allocations only.")


if __name__ == "__main__":
    main()
