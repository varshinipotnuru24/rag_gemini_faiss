import statistics
import tempfile
import time
from pathlib import Path

import numpy as np

from rag.store import VectorStore


DIM = 768
SIZES = [1000, 5000, 10000]
REPEATS = 5


def create_vectors(count):
    rng = np.random.default_rng(42)
    vectors = rng.random((count, DIM), dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.ascontiguousarray(vectors / norms)


def measure(operation):
    results = []

    for _ in range(REPEATS):
        start = time.perf_counter()
        operation()
        results.append((time.perf_counter() - start) * 1000)

    return statistics.median(results)


def run():
    print("\nCORPUS FINGERPRINT BENCHMARK")
    print("=" * 60)
    print(f"{'Chunks':<15}{'Fingerprint time (ms)':<25}")
    print("-" * 60)

    for size in SIZES:
        with tempfile.TemporaryDirectory() as temp:
            store = VectorStore(Path(temp) / "index", DIM)

            try:
                vectors = create_vectors(size)

                pieces = [
                    {
                        "text": f"Sample chunk number {i}",
                        "chunk_idx": i,
                        "page": None,
                    }
                    for i in range(size)
                ]

                store.add_document(
                    "benchmark.txt",
                    "benchmark-digest",
                    pieces,
                    vectors,
                )

                elapsed = measure(store._corpus_fingerprint)

                print(f"{size:<15}{elapsed:<25.2f}")

            finally:
                store.close()

    print("=" * 60)
    print("Benchmark completed.")


if __name__ == "__main__":
    run()