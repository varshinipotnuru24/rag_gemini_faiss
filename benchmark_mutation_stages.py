"""
Stage-level profiling for VectorStore mutations.

Run from the project root:
    python benchmark_mutation_stages.py

This script creates disposable benchmark stores under .benchmark_stage_data.
It does not modify rag/store.py or your real data/index.
"""
from __future__ import annotations

import shutil
import statistics
import time
from pathlib import Path
from typing import Callable

import numpy as np

from rag.store import VectorStore


DIM = 128
SIZES = (1_000, 5_000, 10_000)
REPEATS = 3
ROOT = Path(".benchmark_stage_data")
RNG_SEED = 20261219

# Methods are timed independently. Nested stages are not double-counted.
TIMED_METHODS = (
    "_revalidate_after_write_transaction",
    "_advance_generation",
    "_clone_candidate",
    "_write_candidate_temp",
    "_file_sha256",
    "_commit_transaction",
)


def make_payload(count: int, dim: int, seed: int) -> tuple[list[dict], np.ndarray]:
    rng = np.random.default_rng(seed)
    vectors = rng.random((count, dim), dtype=np.float32)
    # Keep deterministic non-empty text; text size is intentionally modest.
    pieces = [
        {"chunk_idx": i, "page": None, "text": f"benchmark chunk {i}"}
        for i in range(count)
    ]
    return pieces, vectors


def install_timers(store: VectorStore) -> dict[str, dict[str, float | int]]:
    stats: dict[str, dict[str, float | int]] = {
        name: {"seconds": 0.0, "calls": 0} for name in TIMED_METHODS
    }
    for name in TIMED_METHODS:
        original = getattr(store, name)

        def make_wrapper(method_name: str, method: Callable):
            def wrapper(*args, **kwargs):
                started = time.perf_counter()
                try:
                    return method(*args, **kwargs)
                finally:
                    stats[method_name]["seconds"] += time.perf_counter() - started
                    stats[method_name]["calls"] += 1
            return wrapper

        setattr(store, name, make_wrapper(name, original))
    return stats


def run_one_case(operation: str, size: int, repeat: int) -> tuple[float, dict]:
    case_dir = ROOT / f"{operation}_{size}_{repeat}"
    if case_dir.exists():
        shutil.rmtree(case_dir)

    store = VectorStore(case_dir, DIM)
    try:
        # Seed outside the measured operation so setup is not included.
        if operation == "add":
            base_pieces, base_vectors = make_payload(size, DIM, 100 + repeat)
            store.add_document(
                "base.txt", f"base-{repeat}", base_pieces, base_vectors
            )
            target_pieces, target_vectors = make_payload(100, DIM, 200 + repeat)
            target_name = "new.txt"
            target_sha = f"new-{repeat}"
        elif operation == "replace":
            base_pieces, base_vectors = make_payload(size, DIM, 100 + repeat)
            store.add_document(
                "target.txt", f"old-{repeat}", base_pieces, base_vectors
            )
            target_pieces, target_vectors = make_payload(size, DIM, 300 + repeat)
            target_name = "target.txt"
            target_sha = f"replacement-{repeat}"
        elif operation == "delete":
            base_pieces, base_vectors = make_payload(size, DIM, 100 + repeat)
            store.add_document(
                "target.txt", f"target-{repeat}", base_pieces, base_vectors
            )
            target_pieces = []
            target_vectors = np.empty((0, DIM), dtype=np.float32)
            target_name = "target.txt"
            target_sha = ""
        else:
            raise ValueError(operation)

        stats = install_timers(store)
        started = time.perf_counter()
        if operation == "delete":
            store.delete_document(target_name)
        else:
            store.add_document(
                target_name,
                target_sha,
                target_pieces,
                target_vectors,
                force=(operation == "replace"),
            )
        total_seconds = time.perf_counter() - started

        # Anything not represented by the timed methods includes SQL document/
        # chunk work, FAISS remove/add, Python orchestration, and other I/O.
        measured_seconds = sum(float(v["seconds"]) for v in stats.values())
        stats["unattributed_residual"] = {
            "seconds": max(0.0, total_seconds - measured_seconds),
            "calls": 1,
        }
        return total_seconds, stats
    finally:
        store.close()


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    print("\nVECTORSTORE MUTATION STAGE PROFILE")
    print("=" * 112)
    print("Each row is the median of independent disposable-store runs.")
    print("Times are milliseconds; residual is not pure FAISS time.")
    print()

    for size in SIZES:
        for operation in ("add", "replace", "delete"):
            totals: list[float] = []
            stage_samples: dict[str, list[float]] = {
                name: [] for name in (*TIMED_METHODS, "unattributed_residual")
            }
            call_counts: dict[str, list[int]] = {
                name: [] for name in (*TIMED_METHODS, "unattributed_residual")
            }

            for repeat in range(REPEATS):
                total, stats = run_one_case(operation, size, repeat)
                totals.append(total * 1000)
                for name in stage_samples:
                    stage_samples[name].append(
                        float(stats[name]["seconds"]) * 1000
                    )
                    call_counts[name].append(int(stats[name]["calls"]))

            print(f"\nCorpus size: {size:,} | Operation: {operation.upper()}")
            print(f"  Total mutation: {statistics.median(totals):9.2f} ms")
            for name in (*TIMED_METHODS, "unattributed_residual"):
                median_ms = statistics.median(stage_samples[name])
                calls = round(statistics.median(call_counts[name]))
                print(f"  {name:39s} {median_ms:9.2f} ms  ({calls} calls)")

    print("\nNotes:")
    print("- _advance_generation includes the corpus fingerprint calculation.")
    print("- _revalidate timing shows whether the write-path validation is costly.")
    print("- _write_candidate_temp includes FAISS serialization and its file handling.")
    print("- _file_sha256 measures the persisted FAISS file hash.")
    print("- Residual includes SQL inserts/deletes, FAISS remove/add, and orchestration.")
    print("- The script is diagnostic; run it on an otherwise idle machine.")
    print(f"- Disposable benchmark files are in: {ROOT.resolve()}")


if __name__ == "__main__":
    main()
