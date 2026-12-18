"""Benchmark VectorStore mutation latency and sampled RSS growth.

Data preparation (chunk dictionaries and embedding arrays) happens outside the
timed region. The measured time therefore focuses on VectorStore operations.
"""

import statistics
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import psutil

from rag.store import VectorStore


DIM = 768
CHUNK_SIZES = [1000, 5000, 10000]
MUTATION_CHUNKS = 100
REPEATS = 3


def create_pieces(count, label="Benchmark"):
    return [
        {
            "text": f"{label} chunk {i}",
            "chunk_idx": i,
            "page": 1,
        }
        for i in range(count)
    ]


def create_embeddings(count, seed=42):
    rng = np.random.default_rng(seed)
    vectors = rng.random((count, DIM), dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.ascontiguousarray(vectors / norms, dtype=np.float32)


def measure_operation(operation):
    """Measure operation latency and sampled process RSS increase."""
    process = psutil.Process()
    baseline_memory = process.memory_info().rss
    peak_memory = [baseline_memory]
    stop_event = threading.Event()

    def monitor():
        while not stop_event.is_set():
            try:
                current = process.memory_info().rss
                peak_memory[0] = max(peak_memory[0], current)
            except psutil.Error:
                pass
            stop_event.wait(0.001)

    monitor_thread = threading.Thread(target=monitor, daemon=True)
    monitor_thread.start()

    start = time.perf_counter()
    try:
        operation()
    finally:
        elapsed = time.perf_counter() - start
        stop_event.set()
        monitor_thread.join()

    memory_increase_mb = max(
        0, peak_memory[0] - baseline_memory
    ) / (1024 * 1024)

    return elapsed * 1000, memory_increase_mb


def run_benchmark():
    print("\nMUTATION PERFORMANCE BENCHMARK")
    print("=" * 78)
    print(
        f"{'Vectors':<12}"
        f"{'Operation':<15}"
        f"{'Time (ms)':<15}"
        f"{'Peak RSS increase (MB)':<25}"
    )
    print("-" * 78)

    for size in CHUNK_SIZES:
        # Prepare all large input data before starting any timed operation.
        base_pieces = create_pieces(size, "Base")
        base_embeddings = create_embeddings(size, seed=100 + size)

        mutation_pieces = create_pieces(MUTATION_CHUNKS, "Mutation")
        mutation_embeddings = create_embeddings(
            MUTATION_CHUNKS, seed=200 + size
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            store = VectorStore(Path(temp_dir) / "index", DIM)

            try:
                # Initial corpus setup is intentionally outside the benchmark.
                store.add_document(
                    "base.txt",
                    "base-hash",
                    base_pieces,
                    base_embeddings,
                )

                for operation_name in ("add", "replace", "delete"):
                    times = []
                    memory_increases = []

                    for repeat in range(REPEATS):
                        if operation_name == "add":
                            # Unique document names avoid duplicate/no-op adds.
                            document_name = f"extra-{repeat}.txt"
                            document_hash = f"extra-hash-{repeat}"

                            def operation(
                                name=document_name,
                                digest=document_hash,
                            ):
                                store.add_document(
                                    name,
                                    digest,
                                    mutation_pieces,
                                    mutation_embeddings,
                                )

                        elif operation_name == "replace":
                            # Reuse precomputed same-sized replacement data.
                            replacement_hash = f"replacement-hash-{repeat}"

                            def operation(digest=replacement_hash):
                                store.add_document(
                                    "base.txt",
                                    digest,
                                    base_pieces,
                                    base_embeddings,
                                    force=True,
                                )

                        else:
                            # Prepare the document before timing its deletion.
                            document_name = f"delete-{repeat}.txt"
                            document_hash = f"delete-hash-{repeat}"
                            store.add_document(
                                document_name,
                                document_hash,
                                mutation_pieces,
                                mutation_embeddings,
                            )

                            def operation(name=document_name):
                                store.delete_document(name)

                        elapsed, memory = measure_operation(operation)
                        times.append(elapsed)
                        memory_increases.append(memory)

                    print(
                        f"{size:<12}"
                        f"{operation_name:<15}"
                        f"{statistics.median(times):<15.2f}"
                        f"{statistics.median(memory_increases):<25.2f}"
                    )

            finally:
                store.close()

    print("=" * 78)
    print("Benchmark completed.")
    print(
        "Note: RSS is sampled every 1 ms, so very brief allocation peaks "
        "may not be captured."
    )
    print(
        "Times include VectorStore validation, SQLite work, FAISS candidate "
        "handling, persistence, and integrity metadata updates."
    )


if __name__ == "__main__":
    run_benchmark()
