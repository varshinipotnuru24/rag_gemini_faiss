"""Streamlit front-end for the Gemini + FAISS hybrid RAG system.   Run:  streamlit run app.py"""
from __future__ import annotations

from dataclasses import replace
import logging
from pathlib import Path
import re
import sqlite3

import streamlit as st

from rag.config import Settings
from rag.gemini_client import GeminiClient, GeminiClientError
from rag.loaders import SUPPORTED_EXTENSIONS
from rag.pipeline import IngestionPipeline, RAGPipeline
from rag.store import VectorStore
from rag.upload_security import (
    MAX_UPLOAD_BYTES,
    sanitize_upload_filename,
    sanitize_server_diagnostic,
    validate_upload_size,
    temporary_uploaded_file,
)
from rag.privacy import (
    GEMINI_ACKNOWLEDGEMENT_TEXT,
    GeminiConsentRequired,
)
from rag.app_reliability import (
    delete_document_safely,
    public_gemini_error,
    public_store_error,
    reload_store_safely,
)

st.set_option("server.maxUploadSize", MAX_UPLOAD_BYTES // (1024 * 1024))
st.set_page_config(page_title="Gemini RAG", page_icon="📚", layout="wide")
try:
    BASE = Settings.from_env()
except Exception as exc:
    log = logging.getLogger(__name__)
    log.error(
        "Application configuration initialization failed exception=%s",
        type(exc).__name__,
    )
    st.error("The application configuration is invalid. Check server settings and retry.")
    st.stop()

log = logging.getLogger(__name__)


def _server_diagnostic(exc: Exception, secrets: tuple[str, ...] = ()) -> str:
    return sanitize_server_diagnostic(exc, secrets)


def _public_upload_error(exc: Exception) -> str:
    if isinstance(exc, ValueError):
        message = str(exc)
        if "upload" in message.lower() or "filename" in message.lower():
            return message
    return "The uploaded file could not be processed."


def _public_store_error(exc: Exception) -> str:
    return public_store_error(exc)


def _public_gemini_error(exc: Exception) -> str:
    return public_gemini_error(exc)


def initialize_store_safely() -> VectorStore | None:
    try:
        return get_store(str(BASE.index_dir), BASE.embed_dim)
    except Exception as exc:
        log.error(
            "Vector store initialization failed exception=%s diagnostic=%s",
            type(exc).__name__,
            _server_diagnostic(exc),
        )
        st.error(_public_store_error(exc))
        st.caption("Check storage permissions and disk space, then reload the application.")
        st.stop()
        return None


def initialize_gemini_safely(
    api_key: str,
    gen_model: str,
    acknowledged: bool,
) -> GeminiClient | None:
    if not api_key:
        st.warning("Enter a Gemini API key to ingest and chat.")
        return None
    if not acknowledged:
        st.warning("Acknowledge Gemini data processing to enable ingestion and chat.")
        return None
    try:
        return get_client(
            api_key,
            BASE.embed_model,
            gen_model,
            BASE.embed_dim,
            acknowledged,
        )
    except Exception as exc:
        log.error(
            "Gemini initialization failed exception=%s",
            type(exc).__name__,
        )
        st.error(_public_gemini_error(exc))
        return None


# --------------------------------------------------------------------------- cached resources
@st.cache_resource(show_spinner=False)
def get_store(index_dir: str, dim: int) -> VectorStore:
    return VectorStore(
        Path(index_dir),
        dim,
        data_root=BASE.data_dir,
    )  # loads persisted FAISS index from disk


def get_client(
    api_key: str,
    embed_model: str,
    gen_model: str,
    dim: int,
    acknowledged: bool = False,
) -> GeminiClient:
    return GeminiClient(
        replace(
            BASE,
            api_key=api_key,
            embed_model=embed_model,
            gen_model=gen_model,
            embed_dim=dim,
            gemini_data_processing_acknowledged=acknowledged,
        )
    )


def render_sources(sources: list[dict]) -> None:
    with st.expander(f"📎 Sources ({len(sources)})"):
        for s in sources:
            page = f" · page {s['page']}" if s.get("page") else ""
            ranks = f"dense #{s['dense_rank'] or '–'} · bm25 #{s['bm25_rank'] or '–'}"
            st.markdown(f"**[{s['n']}] {s['source']}**{page}  \n`score {s['score']}` · {ranks}")
            st.caption(s["text"][:700] + ("…" if len(s["text"]) > 700 else ""))
            st.divider()


# --------------------------------------------------------------------------- state
ss = st.session_state
ss.setdefault("messages", [])
ss.setdefault("uploader_key", 0)
ss.setdefault("ingest_log", [])
ss.setdefault("gemini_data_processing_acknowledged", False)

store = initialize_store_safely()

# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("📚 Gemini RAG")

    st.subheader("🔑 API")
    api_key = st.text_input(
        "Gemini API key", type="password", placeholder="loaded from .env" if BASE.api_key else "paste key",
        help="Free key: https://aistudio.google.com/apikey",
    ) or BASE.api_key
    st.caption(
        "Privacy: document text and the text of user questions may be sent to Google's Gemini API "
        "for embedding or generation. Local filenames and source metadata are not added to requests."
    )
    st.warning(
        "Uploaded document text may be sent to Google's Gemini API to generate embeddings. "
        "User questions, conversation history, and retrieved document content may be sent to "
        "Gemini to generate answers. Avoid uploading sensitive or confidential information."
    )
    ss.gemini_data_processing_acknowledged = st.checkbox(
        GEMINI_ACKNOWLEDGEMENT_TEXT,
        value=ss.gemini_data_processing_acknowledged,
        key="gemini_data_processing_acknowledgement",
    )
    gen_model = st.text_input("Generation model", BASE.gen_model)
    client = initialize_gemini_safely(
        api_key,
        gen_model,
        ss.gemini_data_processing_acknowledged,
    )

    st.subheader("📥 Ingest documents")
    files = st.file_uploader(
        "PDF, DOCX, TXT, MD",
        type=[e.lstrip(".") for e in sorted(SUPPORTED_EXTENSIONS)],
        accept_multiple_files=True,
        key=f"uploader_{ss.uploader_key}",
    )
    with st.expander("Semantic chunking settings"):
        chunking_strategy = st.selectbox(
            "Chunking strategy",
            ["semantic", "recursive", "sentence", "fixed"],
            index=["semantic", "recursive", "sentence", "fixed"].index(BASE.chunking_strategy)
            if BASE.chunking_strategy in {"semantic", "recursive", "sentence", "fixed"} else 0,
        )
        pct = st.slider("Breakpoint percentile", 50, 99, int(BASE.breakpoint_percentile),
                        help="Higher = fewer, larger chunks.")
        min_c, max_c = st.slider("Chunk size range (chars)", 100, 4000, (BASE.min_chunk_chars, BASE.max_chunk_chars), step=50)
        overlap = st.slider("Overlap (sentences)", 0, 3, BASE.overlap_sentences)
        force = st.checkbox("Force re-ingest unchanged files", False)

    if st.button(
        "Ingest",
        type="primary",
        disabled=not (
            files
            and client
            and ss.gemini_data_processing_acknowledged
        ),
        use_container_width=True,
    ):
        if not ss.gemini_data_processing_acknowledged:
            st.error("Gemini data-processing acknowledgement is required.")
            st.stop()
        cfg = replace(
            BASE,
            api_key=api_key,
            gemini_data_processing_acknowledged=True,
            breakpoint_percentile=float(pct),
            min_chunk_chars=min_c,
                      max_chunk_chars=max_c, overlap_sentences=overlap,
                      chunking_strategy=chunking_strategy)
        ingestor = IngestionPipeline(store, client, cfg)
        BASE.uploads_dir.mkdir(parents=True, exist_ok=True)
        bar = st.progress(0.0)
        ingest_messages = []
        for f in files:
            try:
                safe_name = sanitize_upload_filename(f.name)
                validate_upload_size(f)
            except ValueError as e:
                ingest_messages.append(
                    f"❌ Upload: {_public_upload_error(e)}"
                )
                ss.ingest_log = ingest_messages
                continue

            try:
                with temporary_uploaded_file(
                    f,
                    BASE.uploads_dir,
                    safe_name,
                ) as dest:
                    res = ingestor.ingest_path(
                        dest,
                        name=safe_name,
                        force=force,
                        progress=lambda stage, frac, n=safe_name: bar.progress(
                            min(max(frac, 0.0), 1.0),
                            text=f"{n}: {stage}",
                        ),
                    )
                ingest_messages.append(
                    f"{'✅' if res.status == 'ingested' else '⏭️'} "
                    f"{res.name}: {res.status} ({res.n_chunks} chunks)"
                )
            except Exception as e:
                diagnostic = _server_diagnostic(e, (api_key,))
                log.error(
                    "Upload ingestion failed name=%r exception=%s diagnostic=%s",
                    safe_name,
                    type(e).__name__,
                    diagnostic,
                )
                ingest_messages.append(
                    f"❌ {safe_name}: {_public_upload_error(e)}"
                )
        ss.ingest_log = ingest_messages
        ss.uploader_key += 1
        st.rerun()

    for line in ss.ingest_log:
        st.caption(line)

    st.subheader("🗂️ Indexed documents")
    stats = store.stats()
    st.caption(f"{stats['documents']} docs · {stats['chunks']} chunks · dim {stats['dim']} · persisted in `{BASE.index_dir.name}/`")
    for d in store.list_documents():
        c1, c2 = st.columns([5, 1])
        c1.markdown(f"**{d['name']}**  \n<small>{d['n_chunks']} chunks</small>")
        if c2.button("🗑", key=f"del_{d['doc_id']}", help="Delete from index"):
            deleted, message = delete_document_safely(store, d["name"])
            if deleted:
                st.success(message)
                st.rerun()
            else:
                st.error(message)
    if st.button("↻ Reload index from disk", use_container_width=True):
        reloaded, message = reload_store_safely(store)
        if reloaded:
            st.success(message)
            st.rerun()
        else:
            st.error(message)

    st.subheader("🔎 Retrieval")
    top_k = st.slider("Top-K chunks", 1, 15, BASE.top_k)
    alpha = st.slider("Dense ↔ BM25 weight", 0.0, 1.0, BASE.alpha, 0.05,
                      help="1.0 = semantic only, 0.0 = keyword only")
    fusion = st.selectbox("Fusion", ["rrf", "weighted"], help="RRF = Reciprocal Rank Fusion")
    rewrite = st.checkbox("Rewrite follow-ups (+1 LLM call)", True)

    if st.button("Clear chat", use_container_width=True):
        ss.messages = []
        st.rerun()

# --------------------------------------------------------------------------- chat
st.header("Chat with your documents")
st.caption("Hybrid retrieval (Gemini embeddings + FAISS + BM25) · semantic chunking · persistent index")

for m in ss.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            render_sources(m["sources"])

has_docs = stats["chunks"] > 0
if not has_docs:
    st.info("No documents indexed yet. Upload files in the sidebar (try `data/sample/rag_overview.md`).")

question = st.chat_input(
    "Ask a question about your documents…",
    disabled=not (
        client
        and has_docs
        and ss.gemini_data_processing_acknowledged
    ),
)
if question:
    if not ss.gemini_data_processing_acknowledged:
        st.error("Gemini data-processing acknowledgement is required.")
        st.stop()
    history = [{"role": m["role"], "content": m["content"]} for m in ss.messages]
    ss.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            cfg = replace(
                BASE,
                api_key=api_key,
                gen_model=gen_model,
                gemini_data_processing_acknowledged=True,
            )
            rag = RAGPipeline(store, client, cfg)
            search_q = question
            try:
                with st.spinner("Retrieving…"):
                    search_q = rag.condense_question(question, history) if rewrite else question
                    hits = rag.retrieve(search_q, top_k=top_k, alpha=alpha, fusion=fusion)
            except Exception as exc:
                log.error(
                    "Chat retrieval failed exception=%s",
                    type(exc).__name__,
                )
                st.error("Relevant documents could not be retrieved. Please try again.")
                st.stop()

            if search_q != question:
                st.caption(f"🔍 Searched for: *{search_q}*")
            try:
                answer = st.write_stream(rag.stream_answer(question, hits, history))
            except GeminiClientError as exc:
                log.error(
                    "Chat generation failed exception=%s",
                    type(exc).__name__,
                )
                st.error(str(exc))
                st.stop()
            except Exception as exc:
                log.error(
                    "Chat generation failed exception=%s",
                    type(exc).__name__,
                )
                st.error("The answer could not be generated. Please try again.")
                st.stop()

            sources = [h.to_dict(i) for i, h in enumerate(hits, 1)]
            if sources:
                render_sources(sources)
            ss.messages.append({"role": "assistant", "content": answer, "sources": sources})
        except Exception as e:
            diagnostic = _server_diagnostic(e, (api_key,))
            log.error(
                "RAG request failed exception=%s diagnostic=%s",
                type(e).__name__,
                diagnostic,
            )
            st.error("The request could not be completed.")
            st.caption("On the free tier this is often a rate limit (429). Wait a minute, or use a lighter model such as gemini-2.5-flash-lite.")
