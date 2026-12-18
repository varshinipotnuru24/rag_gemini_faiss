#!/usr/bin/env python
"""CLI ingestion.

Examples:
    python ingest.py data/sample                 # ingest a folder (recursive)
    python ingest.py report.pdf notes.md         # ingest specific files
    python ingest.py --list                      # list indexed documents
    python ingest.py --delete report.pdf         # remove a document
    python ingest.py data/sample --force         # re-ingest even if unchanged
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rag.config import Settings
from rag.gemini_client import GeminiClient
from rag.loaders import SUPPORTED_EXTENSIONS
from rag.pipeline import IngestionPipeline
from rag.store import VectorStore
from rag.privacy import confirm_gemini_processing_cli


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", help="Files or folders to ingest")
    ap.add_argument("--force", action="store_true", help="Re-ingest unchanged files")
    ap.add_argument("--list", action="store_true", help="List indexed documents")
    ap.add_argument("--delete", metavar="NAME", help="Delete a document by name")
    ap.add_argument("--percentile", type=float, help="Semantic breakpoint percentile (default 90)")
    ap.add_argument(
        "--chunking",
        choices=["fixed", "sentence", "recursive", "semantic"],
        default=None,
        help="Chunking strategy (default from CHUNKING_STRATEGY)",
    )
    ap.add_argument(
        "--acknowledge-gemini",
        action="store_true",
        help="Acknowledge that document text may be sent to Google's Gemini API",
    )
    args = ap.parse_args()

    s = Settings.from_env()
    store = VectorStore(s.index_dir, s.embed_dim, data_root=s.data_dir)

    if args.list:
        for d in store.list_documents():
            print(f"{d['name']:50s} {d['n_chunks']:5d} chunks   {d['created_at']}")
        print(store.stats())
        store.close()
        return 0

    if args.delete:
        deleted = store.delete_document(args.delete)
        store.close()
        print("Deleted." if deleted else "Not found.")
        return 0

    if not args.paths:
        ap.print_help()
        store.close()
        return 1

    if args.percentile is not None:
        from dataclasses import replace
        if not 50 <= args.percentile <= 99:
            ap.error("--percentile must be between 50 and 99")
        s = replace(s, breakpoint_percentile=args.percentile)
    if args.chunking is not None:
        s = replace(s, chunking_strategy=args.chunking)

    files: list[Path] = []
    for p in map(Path, args.paths):
        if p.is_dir():
            files += [f for f in sorted(p.rglob("*")) if f.suffix.lower() in SUPPORTED_EXTENSIONS]
        elif p.exists():
            files.append(p)
        else:
            print(f"! not found: {p}")

    if files:
        acknowledged = args.acknowledge_gemini or confirm_gemini_processing_cli()
        if not acknowledged:
            print("Gemini data-processing acknowledgement was not provided. Ingestion cancelled.")
            store.close()
            return 2
        s = replace(s, gemini_data_processing_acknowledged=True)

    try:
        pipeline = IngestionPipeline(store, GeminiClient(s), s)
        for f in files:
            last = {"stage": ""}

            def progress(stage: str, frac: float) -> None:
                if stage != last["stage"]:
                    last["stage"] = stage
                    print(f"   {frac * 100:5.1f}%  {stage}", flush=True)

            print(f"-> {f}")
            try:
                res = pipeline.ingest_path(f, force=args.force, progress=progress)
                print(f"   {res.status}: {res.n_chunks} chunks")
            except Exception as e:  # keep going on bad files
                print(f"   ERROR: {type(e).__name__}")

        print(store.stats())
        return 0
    finally:
        store.close()


if __name__ == "__main__":
    sys.exit(main())
