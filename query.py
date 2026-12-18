#!/usr/bin/env python
"""CLI question answering.   python query.py "What is semantic chunking?" [--top-k 5] [--alpha 0.5]"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace

from rag.config import ConfigurationError, Settings
from rag.gemini_client import GeminiClient, GeminiClientError
from rag.pipeline import RAGPipeline
from rag.privacy import GeminiConsentRequired, confirm_gemini_processing_cli
from rag.store import VectorStore


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--alpha", type=float, default=0.5, help="1=dense only, 0=BM25 only")
    ap.add_argument("--fusion", choices=["rrf", "weighted"], default="rrf")
    ap.add_argument("--retrieve-only", action="store_true", help="Skip generation (saves quota)")
    ap.add_argument(
        "--acknowledge-gemini",
        action="store_true",
        help="Acknowledge that text may be sent to Google's Gemini API",
    )
    args = ap.parse_args(argv)

    if isinstance(args.top_k, bool) or args.top_k <= 0:
        print("ERROR: --top-k must be a positive integer.")
        return 2
    if args.alpha != args.alpha or args.alpha < 0.0 or args.alpha > 1.0:
        print("ERROR: --alpha must be between 0.0 and 1.0.")
        return 2

    try:
        s = Settings.from_env()
    except ConfigurationError as exc:
        print(f"ERROR: Configuration error: {exc}")
        return 2
    except Exception:
        print("ERROR: Configuration could not be loaded.")
        return 2
    gemini_needed = not args.retrieve_only or args.alpha > 0.0

    if gemini_needed and not args.acknowledge_gemini:
        try:
            acknowledged = confirm_gemini_processing_cli()
        except (EOFError, KeyboardInterrupt):
            acknowledged = False
        if not acknowledged:
            print("Gemini data-processing acknowledgement was not provided. Operation cancelled.")
            return 2
        s = replace(s, gemini_data_processing_acknowledged=True)
    elif gemini_needed:
        s = replace(s, gemini_data_processing_acknowledged=True)

    store = None
    try:
        try:
            store = VectorStore(s.index_dir, s.embed_dim, data_root=s.data_dir)
        except Exception:
            print("ERROR: Unable to initialize the local vector store.")
            return 1

        if gemini_needed:
            try:
                client = GeminiClient(s)
            except GeminiConsentRequired:
                print("Gemini data-processing acknowledgement is required.")
                return 2
            except ValueError as exc:
                message = str(exc)
                if "GEMINI_API_KEY" in message:
                    print("ERROR: Gemini API configuration is missing or invalid.")
                else:
                    print("ERROR: Gemini configuration is invalid.")
                return 1
            except GeminiClientError as exc:
                print(f"ERROR: {exc}")
                return 1
            except Exception:
                print("ERROR: Gemini client initialization failed.")
                return 1
        else:
            client = None

        rag = RAGPipeline(store, client, s)
        try:
            hits = rag.retrieve(
                args.question,
                top_k=args.top_k,
                alpha=args.alpha,
                fusion=args.fusion,
            )
        except GeminiClientError as exc:
            print(f"ERROR: Retrieval failed: {exc}")
            return 1
        except Exception:
            print("ERROR: Retrieval failed due to a local database or vector search error.")
            return 1

        if not args.retrieve_only:
            print("\n--- Answer ---")
            try:
                for piece in rag.stream_answer(args.question, hits):
                    print(piece, end="", flush=True)
                print()
            except GeminiClientError as exc:
                print(f"\nERROR: Answer generation failed: {exc}")
                return 1
            except Exception:
                print("\nERROR: Answer generation failed.")
                return 1

        print("\n--- Sources ---")
        for i, h in enumerate(hits, 1):
            page = f" p.{h.chunk.page}" if h.chunk.page else ""
            print(
                f"[{i}] {h.chunk.doc_name}{page} "
                f"score={h.score:.4f}  dense#{h.dense_rank}  bm25#{h.bm25_rank}"
            )
            print(f"    {h.chunk.text[:200].replace(chr(10), ' ')}...")
        return 0
    finally:
        if store is not None:
            try:
                store.close()
            except Exception:
                pass


if __name__ == "__main__":
    sys.exit(main())
