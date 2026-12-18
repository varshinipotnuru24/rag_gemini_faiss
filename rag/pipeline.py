"""High-level pipelines: ingestion (load -> semantic chunk -> embed -> persist) and RAG question answering."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Optional

from .chunking import create_chunker
from .config import Settings
from .loaders import load_file
from .retrieval import Hit, HybridRetriever
from .store import VectorStore

ProgressFn = Callable[[str, float], None]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@dataclass
class IngestResult:
    name: str
    status: str  # "ingested" | "skipped" | "empty"
    n_chunks: int = 0


# ============================================================================ ingestion
class IngestionPipeline:
    def __init__(self, store: VectorStore, client, settings: Settings):
        self.store, self.client, self.s = store, client, settings

    def ingest_path(
        self,
        path: str | Path,
        name: Optional[str] = None,
        force: bool = False,
        progress: Optional[ProgressFn] = None,
    ) -> IngestResult:
        progress = progress or (lambda stage, frac: None)
        path = Path(path)
        name = name or path.name
        digest = sha256_file(path)

        existing = self.store.get_document(name)
        if existing and existing["sha256"] == digest and not force:
            return IngestResult(name, "skipped", existing["n_chunks"])

        progress("Reading file", 0.02)
        segments = load_file(path)

        chunker = create_chunker(
            self.s.chunking_strategy,
            embed_fn=lambda texts: self.client.embed(texts, "SEMANTIC_SIMILARITY"),
            breakpoint_percentile=self.s.breakpoint_percentile,
            buffer_size=self.s.buffer_size,
            min_chunk_chars=self.s.min_chunk_chars,
            max_chunk_chars=self.s.max_chunk_chars,
            overlap_sentences=self.s.overlap_sentences,
        )

        pieces: list[dict] = []
        for i, seg in enumerate(segments):
            progress(f"Semantic chunking ({i + 1}/{len(segments)})", 0.05 + 0.55 * i / max(len(segments), 1))
            for text in chunker.split(seg.text):
                pieces.append({"text": text, "page": seg.page})
        if not pieces:
            return IngestResult(name, "empty", 0)
        for i, p in enumerate(pieces):
            p["chunk_idx"] = i

        progress("Embedding chunks", 0.65)
        embeddings = self.client.embed(
            [p["text"] for p in pieces],
            "RETRIEVAL_DOCUMENT",
            progress=lambda done, total: progress("Embedding chunks", 0.65 + 0.3 * done / total),
        )

        progress("Saving to FAISS + SQLite", 0.97)
        self.store.add_document(name, digest, pieces, embeddings)
        progress("Done", 1.0)
        return IngestResult(name, "ingested", len(pieces))


# ============================================================================ question answering
SYSTEM_PROMPT = (
    "You are a precise assistant that answers questions using ONLY the provided context excerpts.\n"
    "- Cite the excerpts you use inline like [1], [2].\n"
    "- If the context does not contain the answer, say you could not find it in the documents; do not guess.\n"
    "- Be concise and well-structured. Use Markdown where it helps."
)


class RAGPipeline:
    def __init__(self, store: VectorStore, client, settings: Settings):
        self.store, self.client, self.s = store, client, settings
        self.retriever = HybridRetriever(store, client, settings)

    def condense_question(self, question: str, history: list[dict]) -> str:
        """Rewrite a follow-up into a standalone question (costs one extra LLM call)."""
        if not history:
            return question
        convo = "\n".join(f"{m['role'].capitalize()}: {m['content'][:600]}" for m in history[-6:])
        prompt = (
            "Rewrite the follow-up question as a standalone search query using the chat history for context. "
            "Return ONLY the rewritten question.\n\n"
            f"Chat history:\n{convo}\n\nFollow-up question: {question}\n\nStandalone question:"
        )
        try:
            return self.client.generate(prompt) or question
        except Exception:
            return question

    def retrieve(self, query: str, **kwargs) -> list[Hit]:
        return self.retriever.retrieve(query, **kwargs)

    @staticmethod
    def build_prompt(question: str, hits: list[Hit], history: Optional[list[dict]] = None) -> str:
        context = "\n\n".join(
            f"[{i}] Source: {h.chunk.doc_name}" + (f" (page {h.chunk.page})" if h.chunk.page else "") + f"\n{h.chunk.text}"
            for i, h in enumerate(hits, 1)
        )
        convo = ""
        if history:
            convo = "Recent conversation:\n" + "\n".join(
                f"{m['role'].capitalize()}: {m['content'][:500]}" for m in history[-4:]
            ) + "\n\n"
        return f"Context excerpts:\n{context}\n\n{convo}Question: {question}\n\nAnswer:"

    def stream_answer(self, question: str, hits: list[Hit], history: Optional[list[dict]] = None) -> Iterator[str]:
        if not hits:
            yield "I couldn't find anything relevant in the indexed documents."
            return
        yield from self.client.generate_stream(self.build_prompt(question, hits, history), system=SYSTEM_PROMPT)
