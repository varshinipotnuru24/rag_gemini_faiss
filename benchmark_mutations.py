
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


def create_pieces(count):
    return [
        {
            "text": f"Benchmark chunk {i}",
            "chunk_idx": i,
            "page": 1,
        }
        for i in range(count)
    ]


def create_embeddings(count):
    rng = np.random.default_rng(42)
    vectors = rng.random((count, DIM), dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / norms


def measure_operation(operation):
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

    monitor_thread = threading.Thread(target=monitor)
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
    process = psutil.Process()

    print("\nFAISS MUTATION PERFORMANCE BASELINE")
    print("=" * 75)
    print(
        f"{'Vectors':<12}"
        f"{'Operation':<15}"
        f"{'Time (ms)':<15}"
        f"{'Peak RSS increase (MB)':<25}"
    )
    print("-" * 75)

    for size in CHUNK_SIZES:
        with tempfile.TemporaryDirectory() as temp_dir:
            store = VectorStore(
                Path(temp_dir) / "index",
                DIM,
            )

            try:
                # Prepare the initial corpus.
                store.add_document(
                    "base.txt",
                    "base-hash",
                    create_pieces(size),
                    create_embeddings(size),
                )

                for operation_name in ("add", "replace", "delete"):
                    times = []
                    memory_increases = []

                    for repeat in range(REPEATS):
                        if operation_name == "add":
                            def operation():
                                store.add_document(
                                    f"extra-{repeat}.txt",
                                    f"extra-hash-{repeat}",
                                    create_pieces(MUTATION_CHUNKS),
                                    create_embeddings(MUTATION_CHUNKS),
                                )

                        elif operation_name == "replace":
                            def operation():
                                store.add_document(
                                    "base.txt",
                                    f"replacement-hash-{repeat}",
                                    create_pieces(size),
                                    create_embeddings(size),
                                    force=True,
                                )

                        else:
                            # Add a small document before measuring deletion.
                            store.add_document(
                                f"delete-{repeat}.txt",
                                f"delete-hash-{repeat}",
                                create_pieces(MUTATION_CHUNKS),
                                create_embeddings(MUTATION_CHUNKS),
                            )

                            def operation():
                                store.delete_document(
                                    f"delete-{repeat}.txt"
                                )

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

    print("=" * 75)
    print("Benchmark completed.")


if __name__ == "__main__":
    run_benchmark()
