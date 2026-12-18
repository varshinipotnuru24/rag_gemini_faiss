
import statistics
import tempfile
import time
from pathlib import Path

import faiss
import numpy as np

from rag.store import VectorStore


DIM = 768
SIZES = [1000, 5000, 10000]
REPEATS = 5
BATCH_SIZE = 100


def create_vectors(count, seed=42):
    rng = np.random.default_rng(seed)
    vectors = rng.random((count, DIM), dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.ascontiguousarray(vectors / norms)


def benchmark(operation):
    timings = []

    for _ in range(REPEATS):
        start = time.perf_counter()
        operation()
        timings.append((time.perf_counter() - start) * 1000)

    return statistics.median(timings)


def run():
    print("\nFAISS OPERATION BENCHMARK")
    print("=" * 75)
    print(
        f"{'Vectors':<12}"
        f"{'Clone (ms)':<15}"
        f"{'Add 100 (ms)':<18}"
        f"{'Write (ms)':<15}"
    )
    print("-" * 75)

    for size in SIZES:
        with tempfile.TemporaryDirectory() as temp:
            store = VectorStore(Path(temp) / "index", DIM)

            try:
                vectors = create_vectors(size)

                ids = np.arange(1, size + 1, dtype=np.int64)

                store.index.add_with_ids(vectors, ids)

                new_vectors = create_vectors(BATCH_SIZE, seed=100)
                new_ids = np.arange(size + 1, size + BATCH_SIZE + 1,
                                    dtype=np.int64)

                candidate = [None]

                clone_time = benchmark(
                    lambda: candidate.__setitem__(
                        0, faiss.clone_index(store.index)
                    )
                )

                add_time = benchmark(
                    lambda: faiss.clone_index(store.index).add_with_ids(
                        new_vectors, new_ids
                    )
                )

                def write_index():
                    cloned = faiss.clone_index(store.index)
                    fd, filename = tempfile.mkstemp(dir=temp)
                    import os
                    os.close(fd)

                    try:
                        faiss.write_index(cloned, filename)
                    finally:
                        Path(filename).unlink(missing_ok=True)

                write_time = benchmark(write_index)

                print(
                    f"{size:<12}"
                    f"{clone_time:<15.2f}"
                    f"{add_time:<18.2f}"
                    f"{write_time:<15.2f}"
                )

            finally:
                store.close()

    print("=" * 75)
    print("Benchmark completed.")


if __name__ == "__main__":
    run()
