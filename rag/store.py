"""Persistent vector store.

SQLite is the source of truth.  FAISS is a derived search index.
"""
from __future__ import annotations

import hashlib
import os
import sqlite3
import tempfile
import threading

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import faiss
import numpy as np

from .storage_security import (
    apply_private_permissions,
    prepare_private_directory,
    secure_storage_files,
)


REBUILD_BATCH_SIZE = 5000


@dataclass
class Chunk:
    id: int
    doc_id: int
    doc_name: str
    chunk_idx: int
    page: Optional[int]
    text: str


class VectorStore:
    def __init__(
        self,
        index_dir: Path,
        dim: int,
        *,
        data_root: Optional[Path] = None,
    ):
        if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
            raise ValueError("dim must be a positive integer")

        if data_root is not None:
            data_root = prepare_private_directory(data_root)
            self.dir = prepare_private_directory(index_dir, base_dir=data_root)
        else:
            self.dir = prepare_private_directory(index_dir)
        self.dim = dim
        self.index_path = self.dir / "faiss.index"
        self.lock = threading.RLock()
        self.conn = sqlite3.connect(
            self.dir / "chunks.db",
            check_same_thread=False,
            timeout=30.0,
        )
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA busy_timeout=30000")
        secure_storage_files(self.dir)
        self._closed = False
        self._index_generation = 0
        self._corpus_hash = ""
        self._needs_recovery = False
        self._init_db()
        self.index = self._load_or_rebuild()

    # ------------------------------------------------------------------ setup
    def _ensure_open(self) -> None:
        if self._closed or self.conn is None:
            raise RuntimeError("VectorStore is closed")

    def _init_db(self) -> None:
        with self.lock:
            self._ensure_open()
            try:
                self.conn.execute("PRAGMA foreign_keys=ON")
                self.conn.execute("PRAGMA journal_mode=WAL")
                self.conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS meta(
                        key TEXT PRIMARY KEY,
                        value TEXT
                    );
                    CREATE TABLE IF NOT EXISTS documents(
                        doc_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        name TEXT UNIQUE NOT NULL,
                        sha256 TEXT NOT NULL,
                        n_chunks INTEGER NOT NULL,
                        created_at TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS chunks(
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        doc_id INTEGER NOT NULL
                            REFERENCES documents(doc_id) ON DELETE CASCADE,
                        chunk_idx INTEGER NOT NULL,
                        page INTEGER,
                        text TEXT NOT NULL,
                        embedding BLOB NOT NULL
                    );
                    CREATE UNIQUE INDEX IF NOT EXISTS idx_chunks_doc_chunk
                        ON chunks(doc_id, chunk_idx);
                    CREATE INDEX IF NOT EXISTS idx_chunks_doc
                        ON chunks(doc_id);
                    CREATE TABLE IF NOT EXISTS document_fingerprints(
                        doc_id INTEGER PRIMARY KEY
                            REFERENCES documents(doc_id) ON DELETE CASCADE,
                        fingerprint TEXT NOT NULL
                    );
                    """
                )

                row = self.conn.execute(
                    "SELECT value FROM meta WHERE key='dim'"
                ).fetchone()
                if row is None:
                    self._set_meta(
                        {
                            "dim": str(self.dim),
                            "index_generation": "0",
                            "corpus_fingerprint": "",
                            "saved_index_generation": "",
                            "saved_corpus_fingerprint": "",
                            "faiss_file_sha256": "",
                        }
                    )
                else:
                    if int(row["value"]) != self.dim:
                        raise ValueError(
                            f"Existing index was built with EMBED_DIM={row['value']} "
                            f"but the current setting is {self.dim}. "
                            f"Set EMBED_DIM={row['value']} or delete '{self.dir}' "
                            "and re-ingest."
                        )
                    defaults = {
                        "index_generation": "0",
                        "corpus_fingerprint": "",
                        "saved_index_generation": "",
                        "saved_corpus_fingerprint": "",
                        "faiss_file_sha256": "",
                    }
                    existing = {
                        r["key"] for r in self.conn.execute("SELECT key FROM meta")
                    }
                    self._set_meta({
                        key: value
                        for key, value in defaults.items()
                        if key not in existing
                    })

                self._migrate_document_fingerprints()
            except Exception:
                self.conn.rollback()
                raise

    def _set_meta(self, values: dict[str, str]) -> None:
        if not values:
            return
        self.conn.executemany(
            """
            INSERT INTO meta(key, value) VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value=excluded.value
            """,
            values.items(),
        )
        self.conn.commit()
        secure_storage_files(self.dir)

    def _meta_int(self, key: str, default: int = 0) -> int:
        row = self.conn.execute(
            "SELECT value FROM meta WHERE key=?", (key,)
        ).fetchone()
        if row is None:
            return default
        try:
            return int(row["value"])
        except (TypeError, ValueError):
            return default

    def _meta_text(self, key: str) -> str:
        row = self.conn.execute(
            "SELECT value FROM meta WHERE key=?", (key,)
        ).fetchone()
        return "" if row is None or row["value"] is None else str(row["value"])

    def _meta_int_cursor(
        self, cur: sqlite3.Cursor, key: str, default: int = 0
    ) -> int:
        row = cur.execute(
            "SELECT value FROM meta WHERE key=?", (key,)
        ).fetchone()
        if row is None:
            return default
        try:
            return int(row["value"])
        except (TypeError, ValueError):
            return default

    def _meta_text_cursor(self, cur: sqlite3.Cursor, key: str) -> str:
        row = cur.execute(
            "SELECT value FROM meta WHERE key=?", (key,)
        ).fetchone()
        return "" if row is None or row["value"] is None else str(row["value"])

    def _corpus_fingerprint(self) -> str:
        return self._corpus_fingerprint_cursor(self.conn)

    def _document_fingerprint_cursor(
        self, source, doc_id: int
    ) -> str:
        digest = hashlib.sha256()
        document = source.execute(
            "SELECT name, sha256 FROM documents WHERE doc_id=?",
            (doc_id,),
        ).fetchone()
        if document is None:
            raise RuntimeError(f"Document {doc_id} does not exist")

        for value in (document["name"], document["sha256"]):
            encoded = str(value).encode("utf-8")
            digest.update(len(encoded).to_bytes(8, "big"))
            digest.update(encoded)

        rows = source.execute(
            """
            SELECT id, chunk_idx, page, text, embedding
            FROM chunks WHERE doc_id=? ORDER BY id
            """,
            (doc_id,),
        )
        for row in rows:
            for value in (row["id"], row["chunk_idx"], row["page"], row["text"]):
                encoded = b"N" if value is None else str(value).encode("utf-8")
                digest.update(len(encoded).to_bytes(8, "big"))
                digest.update(encoded)
            embedding = bytes(row["embedding"])
            digest.update(len(embedding).to_bytes(8, "big"))
            digest.update(embedding)
        return digest.hexdigest()

    def _corpus_fingerprint_cursor(self, source) -> str:
        """Recompute a full fingerprint from authoritative SQLite content."""
        digest = hashlib.sha256()
        rows = source.execute("SELECT doc_id FROM documents ORDER BY doc_id")
        for row in rows:
            doc_id = int(row["doc_id"])
            fingerprint = self._document_fingerprint_cursor(source, doc_id)
            digest.update(str(doc_id).encode("utf-8"))
            digest.update(fingerprint.encode("ascii"))
        return digest.hexdigest()

    def _stored_corpus_fingerprint_cursor(self, cur) -> str:
        """Combine stored per-document hashes without reading chunk contents."""
        digest = hashlib.sha256()
        rows = cur.execute(
            "SELECT doc_id, fingerprint FROM document_fingerprints ORDER BY doc_id"
        )
        for row in rows:
            digest.update(str(row["doc_id"]).encode("utf-8"))
            digest.update(row["fingerprint"].encode("ascii"))
        return digest.hexdigest()

    def _migrate_document_fingerprints(self) -> None:
        """Backfill per-document hashes once and invalidate the old FAISS stamp."""
        version = self._meta_text("document_fingerprint_version")
        if version == "1":
            return

        cur = self._begin_immediate()
        try:
            cur.execute("DELETE FROM document_fingerprints")
            documents = cur.execute(
                "SELECT doc_id FROM documents ORDER BY doc_id"
            ).fetchall()
            for row in documents:
                doc_id = int(row["doc_id"])
                fingerprint = self._document_fingerprint_cursor(cur, doc_id)
                cur.execute(
                    "INSERT INTO document_fingerprints(doc_id, fingerprint) VALUES (?, ?)",
                    (doc_id, fingerprint),
                )
            corpus_fingerprint = self._stored_corpus_fingerprint_cursor(cur)
            cur.executemany(
                """
                INSERT INTO meta(key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value
                """,
                (
                    ("document_fingerprint_version", "1"),
                    ("corpus_fingerprint", corpus_fingerprint),
                    ("saved_index_generation", ""),
                    ("saved_corpus_fingerprint", ""),
                    ("faiss_file_sha256", ""),
                ),
            )
            self.conn.commit()
        except Exception:
            if self.conn.in_transaction:
                self.conn.rollback()
            raise

    def _file_sha256(self) -> str:
        digest = hashlib.sha256()
        with self.index_path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    def _new_index(self) -> faiss.Index:
        return faiss.IndexIDMap2(faiss.IndexFlatIP(self.dim))

    def _count(self) -> int:
        self._ensure_open()
        return self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

    def _ids(self) -> list[int]:
        return [
            r["id"] for r in self.conn.execute(
                "SELECT id FROM chunks ORDER BY id"
            )
        ]

    def _validate_loaded_ids(self, idx: faiss.Index) -> bool:
        if not hasattr(idx, "get_ids"):
            # This FAISS build does not expose get_ids on IndexIDMap2.
            # Generation, corpus fingerprint, and file hash provide the
            # stronger stale-index and corruption checks.
            return True
        try:
            disk_ids = sorted(int(value) for value in idx.get_ids())
            return disk_ids == self._ids()
        except Exception:
            return False

    def _build_index_from_sqlite(self, source=None) -> faiss.Index:
        
        """Build a FAISS index using bounded batches from SQLite."""
        idx = self._new_index()
        source = source if source is not None else self.conn

        cursor = source.execute(
            "SELECT id, embedding FROM chunks ORDER BY id"
        )

        while True:
            rows = cursor.fetchmany(REBUILD_BATCH_SIZE)

            if not rows:
                break

            batch_size = len(rows)

            # Allocate memory only for the current batch.
            batch_matrix = np.empty(
                (batch_size, self.dim),
                dtype=np.float32,
            )
            batch_ids = np.empty(batch_size, dtype=np.int64)

            for position, row in enumerate(rows):
                try:
                    vector = np.frombuffer(
                        row["embedding"],
                        dtype=np.float32,
                    )
                except (TypeError, ValueError) as exc:
                    raise RuntimeError(
                        f"Invalid embedding in SQLite chunk {row['id']}"
                    ) from exc

                if vector.size != self.dim or not np.isfinite(vector).all():
                    raise RuntimeError(
                        f"Invalid embedding in SQLite chunk {row['id']}: "
                        f"expected {self.dim} finite float32 values"
                    )

                # Copy directly into the batch matrix.
                np.copyto(batch_matrix[position], vector)

                batch_ids[position] = int(row["id"])

            # Add this batch to the candidate index.
            idx.add_with_ids(batch_matrix, batch_ids)

            # Release references before fetching the next batch.
            del rows
            del batch_matrix
            del batch_ids

        return idx

    def _write_candidate_temp(self, candidate: faiss.Index) -> Path:
        fd, temp_name = tempfile.mkstemp(
            prefix=".faiss-", suffix=".tmp", dir=str(self.dir)
        )
        os.close(fd)
        temp = Path(temp_name)
        apply_private_permissions(temp)
        try:
            faiss.write_index(candidate, str(temp))
            try:
                file_fd = os.open(str(temp), os.O_RDONLY)
                try:
                    os.fsync(file_fd)
                finally:
                    os.close(file_fd)
            except (AttributeError, OSError):
                pass
        except Exception:
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        return temp

    def _replace_candidate(self, candidate: faiss.Index, temp: Path) -> None:
        try:
            os.replace(temp, self.index_path)
            apply_private_permissions(self.index_path)
            try:
                directory_fd = os.open(str(self.dir), os.O_RDONLY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
            except (AttributeError, OSError):
                pass

            corpus_fingerprint = self._corpus_fingerprint()
            index_generation = self._meta_int("index_generation")
            self._set_meta(
                {
                    "saved_index_generation": str(index_generation),
                    "saved_corpus_fingerprint": corpus_fingerprint,
                    "faiss_file_sha256": self._file_sha256(),
                }
            )
            self.index = candidate
            self._index_generation = index_generation
            self._corpus_hash = corpus_fingerprint
        except Exception:
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    def _save_candidate(self, candidate: faiss.Index) -> None:
        temp = self._write_candidate_temp(candidate)
        self._replace_candidate(candidate, temp)

    def rebuild_index(self) -> faiss.Index:
        """Rebuild FAISS completely from SQLite and publish it atomically."""
        with self.lock:
            self._ensure_open()
            if self.conn.in_transaction:
                raise RuntimeError(
                    "rebuild_index cannot be called with an active transaction"
                )

            cur = self._begin_immediate()
            temp: Optional[Path] = None
            try:
                corpus_fingerprint = self._corpus_fingerprint_cursor(cur)
                index_generation = self._meta_int_cursor(
                    cur, "index_generation"
                )
                idx = self._build_index_from_sqlite(cur)
                temp = self._write_candidate_temp(idx)
                try:
                    os.replace(temp, self.index_path)
                    apply_private_permissions(self.index_path)
                    apply_private_permissions(self.index_path)
                    try:
                        directory_fd = os.open(str(self.dir), os.O_RDONLY)
                        try:
                            os.fsync(directory_fd)
                        finally:
                            os.close(directory_fd)
                    except (AttributeError, OSError):
                        pass
                    file_hash = self._file_sha256()
                except Exception:
                    try:
                        temp.unlink(missing_ok=True)
                    except OSError:
                        pass
                    raise

                cur.executemany(
                    """
                    INSERT INTO meta(key, value) VALUES (?, ?)
                    ON CONFLICT(key) DO UPDATE SET value=excluded.value
                    """,
                    (
                        ("saved_index_generation", str(index_generation)),
                        ("saved_corpus_fingerprint", corpus_fingerprint),
                        ("faiss_file_sha256", file_hash),
                    ),
                )
                self.conn.commit()
            except Exception:
                if self.conn.in_transaction:
                    self.conn.rollback()
                if temp is not None:
                    try:
                        temp.unlink(missing_ok=True)
                    except OSError:
                        pass
                raise

            self.index = idx
            self._index_generation = index_generation
            self._corpus_hash = corpus_fingerprint
            return idx

    def _load_or_rebuild(self) -> faiss.Index:
        with self.lock:
            self._ensure_open()
            if self.conn.in_transaction:
                raise RuntimeError(
                    "index loading cannot run with an active transaction"
                )

            cur = self._begin_immediate()
            temp: Optional[Path] = None
            try:
                corpus_fingerprint = self._corpus_fingerprint_cursor(cur)
                index_generation = self._meta_int_cursor(
                    cur, "index_generation"
                )
                saved_generation = self._meta_text_cursor(
                    cur, "saved_index_generation"
                )
                saved_fingerprint = self._meta_text_cursor(
                    cur, "saved_corpus_fingerprint"
                )
                saved_file_sha = self._meta_text_cursor(
                    cur, "faiss_file_sha256"
                )

                idx: Optional[faiss.Index] = None
                if self.index_path.exists():
                    try:
                        candidate = faiss.read_index(str(self.index_path))
                        row_count = cur.execute(
                            "SELECT COUNT(*) FROM chunks"
                        ).fetchone()[0]
                        if (
                            candidate.d == self.dim
                            and candidate.ntotal == row_count
                            and saved_generation == str(index_generation)
                            and saved_fingerprint == corpus_fingerprint
                            and self._validate_loaded_ids(candidate)
                            and saved_file_sha == self._file_sha256()
                        ):
                            idx = candidate
                    except Exception:
                        idx = None

                if idx is not None:
                    self.conn.commit()
                    self._index_generation = index_generation
                    self._corpus_hash = corpus_fingerprint
                    self.index = idx
                    return idx

                idx = self._build_index_from_sqlite(cur)
                temp = self._write_candidate_temp(idx)
                try:
                    os.replace(temp, self.index_path)
                    try:
                        directory_fd = os.open(str(self.dir), os.O_RDONLY)
                        try:
                            os.fsync(directory_fd)
                        finally:
                            os.close(directory_fd)
                    except (AttributeError, OSError):
                        pass
                    file_hash = self._file_sha256()
                except Exception:
                    try:
                        temp.unlink(missing_ok=True)
                    except OSError:
                        pass
                    raise

                cur.executemany(
                    """
                    INSERT INTO meta(key, value) VALUES (?, ?)
                    ON CONFLICT(key) DO UPDATE SET value=excluded.value
                    """,
                    (
                        ("saved_index_generation", str(index_generation)),
                        ("saved_corpus_fingerprint", corpus_fingerprint),
                        ("faiss_file_sha256", file_hash),
                    ),
                )
                self.conn.commit()
            except Exception:
                if self.conn.in_transaction:
                    self.conn.rollback()
                if temp is not None:
                    try:
                        temp.unlink(missing_ok=True)
                    except OSError:
                        pass
                raise

            self.index = idx
            self._index_generation = index_generation
            self._corpus_hash = corpus_fingerprint
            return idx

    def _save(self) -> None:
        """Backward-compatible method for saving the current in-memory index."""
        with self.lock:
            self._ensure_open()
            self.rebuild_index()

    def reload(self) -> None:
        """Re-sync from disk or rebuild from SQLite when stale/corrupt."""
        with self.lock:
            self._ensure_open()
            self.index = self._load_or_rebuild()

    def _sync_after_external_write(self) -> None:
        disk_generation = self._meta_int("index_generation")
        disk_fingerprint = self._corpus_fingerprint()
        if (
            disk_generation != self._index_generation
            or disk_fingerprint != self._corpus_hash
        ):
            self.index = self._load_or_rebuild()

    def _clone_candidate(self) -> faiss.Index:
        try:
            return faiss.clone_index(self.index)
        except Exception:
            return self._build_index_from_sqlite()

    def _validate_embeddings(
        self, pieces: list[dict], embeddings: np.ndarray
    ) -> np.ndarray:
        if not isinstance(pieces, list):
            raise TypeError("pieces must be a list")
        if not pieces:
            raise ValueError("pieces must not be empty")

        try:
            raw = np.asarray(embeddings)
        except Exception as exc:
            raise TypeError("Embeddings must be numeric") from exc
        if not np.issubdtype(raw.dtype, np.number):
            raise TypeError("Embeddings must be numeric")
        try:
            vectors = np.ascontiguousarray(raw, dtype=np.float32)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Embeddings contain invalid numeric values") from exc
        if vectors.ndim != 2 or vectors.shape != (len(pieces), self.dim):
            raise ValueError(
                f"Embeddings must have shape ({len(pieces)}, {self.dim})"
            )
        if not np.isfinite(vectors).all():
            raise ValueError("Embeddings contain non-finite values")

        chunk_indices: set[int] = set()
        for piece in pieces:
            if not isinstance(piece, dict):
                raise TypeError("Each piece must be a dictionary")
            text = piece.get("text")
            if not isinstance(text, str) or text == "":
                raise ValueError("Chunk text must be a non-empty string")
            chunk_idx = piece.get("chunk_idx")
            if (
                isinstance(chunk_idx, bool)
                or not isinstance(chunk_idx, int)
                or chunk_idx < 0
            ):
                raise ValueError("chunk_idx must be a non-negative integer")
            if chunk_idx in chunk_indices:
                raise ValueError("chunk_idx values must be unique")
            chunk_indices.add(chunk_idx)
            page = piece.get("page")
            if page is not None and (
                isinstance(page, bool) or not isinstance(page, int)
            ):
                raise ValueError("page must be null or an integer")
        return vectors

    def _advance_generation(
        self, cur: sqlite3.Cursor, changed_doc_id: Optional[int] = None
    ) -> str:
        # Add/replace hashes only the changed document. Deletes are handled by
        # the document_fingerprints foreign-key cascade.
        if changed_doc_id is not None:
            document_fingerprint = self._document_fingerprint_cursor(
                cur, changed_doc_id
            )
            cur.execute(
                """
                INSERT INTO document_fingerprints(doc_id, fingerprint)
                VALUES (?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    fingerprint=excluded.fingerprint
                """,
                (changed_doc_id, document_fingerprint),
            )
        fingerprint = self._stored_corpus_fingerprint_cursor(cur)
        generation = self._meta_int_cursor(cur, "index_generation") + 1
        cur.executemany(
            """
            INSERT INTO meta(key, value) VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value=excluded.value
            """,
            (
                ("index_generation", str(generation)),
                ("corpus_fingerprint", fingerprint),
            ),
        )
        return fingerprint

    def _commit_mutation(
        self,
        cur: sqlite3.Cursor,
        candidate: faiss.Index,
        corpus_fingerprint: str,
    ) -> None:
        temp: Optional[Path] = None
        try:
            temp = self._write_candidate_temp(candidate)
        except Exception:
            if self.conn.in_transaction:
                self.conn.rollback()
            if temp is not None:
                try:
                    temp.unlink(missing_ok=True)
                except OSError:
                    pass
            raise

        try:
            os.replace(temp, self.index_path)
            self._needs_recovery = True
            try:
                directory_fd = os.open(str(self.dir), os.O_RDONLY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
            except (AttributeError, OSError):
                pass
        except Exception as exc:
            self._needs_recovery = True
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass

            try:
                # _advance_generation() already stored this fingerprint
                # in the same SQLite transaction. Reuse it instead of
                # scanning every chunk and embedding again.
                index_generation = self._meta_int_cursor(
                    cur, "index_generation"
                )
                self.conn.commit()
            except Exception:
                if self.conn.in_transaction:
                    self.conn.rollback()
                raise

            self.index = candidate
            self._index_generation = index_generation
            self._corpus_hash = corpus_fingerprint
            raise RuntimeError(
                "SQLite mutation committed, but FAISS could not be replaced; "
                "reload/restart will rebuild from SQLite"
            ) from exc

        try:
            # The corpus has not changed since _advance_generation().
            # Reuse its fingerprint instead of hashing the full corpus again.
            index_generation = self._meta_int_cursor(
                cur, "index_generation"
            )
            cur.executemany(
                """
                INSERT INTO meta(key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value
                """,
                (
                    ("saved_index_generation", str(index_generation)),
                    ("saved_corpus_fingerprint", corpus_fingerprint),
                    ("faiss_file_sha256", self._file_sha256()),
                ),
            )
            self._commit_transaction()
        except Exception:
            if self.conn.in_transaction:
                self.conn.rollback()
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass
            try:
                self._ensure_search_consistency()
            except Exception:
                self._needs_recovery = True
            raise

        self.index = candidate
        self._index_generation = index_generation
        self._corpus_hash = corpus_fingerprint
        self._needs_recovery = False

    def _begin_immediate(self) -> sqlite3.Cursor:
        self.conn.execute("BEGIN IMMEDIATE")
        return self.conn.cursor()

    def _commit_transaction(self) -> None:
        self.conn.commit()

    def _revalidate_after_write_transaction(
        self, cur: sqlite3.Cursor
    ) -> None:
        """Refresh this instance's FAISS view inside an active write transaction.

        The normal fast path trusts the generation counter: all supported
        mutations update it in the same SQLite transaction as the corpus.
        A generation mismatch or recovery state triggers full validation.
        """
        generation_row = cur.execute(
            "SELECT value FROM meta WHERE key='index_generation'"
        ).fetchone()

        # Fast path: this instance already holds the current in-memory index.
        # Avoid hashing every chunk and the FAISS file before every mutation.
        # This assumes corpus writes are performed through VectorStore, so
        # every committed change advances index_generation.
        raw_generation = (
            None if generation_row is None else generation_row["value"]
        )
        if (
            not self._needs_recovery
            and isinstance(raw_generation, str)
            and raw_generation.isdigit()
            and self.index is not None
        ):
            generation = int(raw_generation)
            row_count = int(
                cur.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            )
            if (
                generation == self._index_generation
                and int(self.index.ntotal) == row_count
            ):
                return

        # Slow recovery path: detect another VectorStore instance's writes,
        # missing/invalid metadata, or an index that needs recovery.
        saved_generation_row = cur.execute(
            "SELECT value FROM meta WHERE key='saved_index_generation'"
        ).fetchone()
        saved_fingerprint_row = cur.execute(
            "SELECT value FROM meta WHERE key='saved_corpus_fingerprint'"
        ).fetchone()
        saved_hash_row = cur.execute(
            "SELECT value FROM meta WHERE key='faiss_file_sha256'"
        ).fetchone()

        try:
            generation = int(raw_generation) if raw_generation is not None else 0
        except (TypeError, ValueError):
            generation = 0

        corpus_fingerprint = self._corpus_fingerprint_cursor(cur)
        saved_generation = (
            "" if saved_generation_row is None
            else str(saved_generation_row["value"])
        )
        saved_fingerprint = (
            "" if saved_fingerprint_row is None
            else str(saved_fingerprint_row["value"])
        )
        saved_file_hash = (
            "" if saved_hash_row is None
            else str(saved_hash_row["value"])
        )

        instance_matches = (
            generation == self._index_generation
            and corpus_fingerprint == self._corpus_hash
            and self.index is not None
            and int(self.index.ntotal) == self._count()
        )

        disk_matches = (
            saved_generation == str(generation)
            and saved_fingerprint == corpus_fingerprint
        )
        if disk_matches and self.index_path.exists():
            try:
                disk_matches = bool(
                    saved_file_hash
                    and saved_file_hash == self._file_sha256()
                )
            except OSError:
                disk_matches = False

        if not instance_matches or not disk_matches:
            self.index = self._build_index_from_sqlite(cur)
            self._index_generation = generation
            self._corpus_hash = corpus_fingerprint
            self._needs_recovery = False

    def _ensure_search_consistency(self) -> None:
        """Verify SQLite and FAISS describe the same committed snapshot."""
        self._ensure_open()
        if self.conn.in_transaction:
            raise RuntimeError("Store has an active transaction")

        if not self._needs_recovery:
            try:
                generation_row = self.conn.execute(
                    "SELECT value FROM meta WHERE key='index_generation'"
                ).fetchone()
                if generation_row is None:
                    raise ValueError("Missing index generation metadata")
                raw_generation = generation_row["value"]
                if not isinstance(raw_generation, str):
                    raise ValueError("Invalid index generation metadata")
                if not raw_generation.isdigit():
                    raise ValueError("Invalid index generation metadata")
                generation = int(raw_generation)
                if (
                    generation == self._index_generation
                    and int(self.index.ntotal) == self._count()
                ):
                    return
            except (TypeError, ValueError, sqlite3.Error, OSError):
                pass

        cur = self._begin_immediate()
        temp: Optional[Path] = None
        try:
            corpus_fingerprint = self._corpus_fingerprint_cursor(cur)
            index_generation = self._meta_int_cursor(
                cur, "index_generation"
            )
            saved_generation = self._meta_text_cursor(
                cur, "saved_index_generation"
            )
            saved_fingerprint = self._meta_text_cursor(
                cur, "saved_corpus_fingerprint"
            )
            saved_file_hash = self._meta_text_cursor(
                cur, "faiss_file_sha256"
            )

            disk_matches = (
                saved_generation == str(index_generation)
                and saved_fingerprint == corpus_fingerprint
                and bool(saved_file_hash)
                and self.index_path.exists()
            )
            if disk_matches:
                try:
                    disk_matches = saved_file_hash == self._file_sha256()
                except OSError:
                    disk_matches = False

            instance_matches = (
                not self._needs_recovery
                and index_generation == self._index_generation
                and corpus_fingerprint == self._corpus_hash
                and int(self.index.ntotal) == self._count()
            )

            if instance_matches and disk_matches:
                self.conn.commit()
                return

            candidate = self._build_index_from_sqlite(cur)
            temp = self._write_candidate_temp(candidate)
            os.replace(temp, self.index_path)
            apply_private_permissions(self.index_path)
            try:
                directory_fd = os.open(str(self.dir), os.O_RDONLY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
            except (AttributeError, OSError):
                pass

            cur.executemany(
                """
                INSERT INTO meta(key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value
                """,
                (
                    ("saved_index_generation", str(index_generation)),
                    ("saved_corpus_fingerprint", corpus_fingerprint),
                    ("faiss_file_sha256", self._file_sha256()),
                ),
            )
            self.conn.commit()
            self.index = candidate
            self._index_generation = index_generation
            self._corpus_hash = corpus_fingerprint
            self._needs_recovery = False
        except Exception as exc:
            if self.conn.in_transaction:
                self.conn.rollback()
            self._needs_recovery = True
            if temp is not None:
                try:
                    temp.unlink(missing_ok=True)
                except OSError:
                    pass
            raise RuntimeError(
                "FAISS could not be verified or rebuilt safely; "
                "search is blocked until recovery succeeds"
            ) from exc

    # ------------------------------------------------------------------ writes
    def add_document(
        self,
        name: str,
        sha256: str,
        pieces: list[dict],
        embeddings: np.ndarray,
        force: bool = False,
    ) -> int:
        """Insert or replace a document.  A duplicate SHA is a no-op."""
        if not isinstance(force, bool):
            raise TypeError("force must be a boolean")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Document name must not be empty")
        if not isinstance(sha256, str) or not sha256:
            raise ValueError("sha256 must not be empty")

        vectors = self._validate_embeddings(pieces, embeddings)
        with self.lock:
            self._ensure_open()
            cur = self._begin_immediate()
            try:
                self._revalidate_after_write_transaction(cur)
                existing = cur.execute(
                    "SELECT doc_id, sha256, n_chunks "
                    "FROM documents WHERE name=?",
                    (name,),
                ).fetchone()
                if (
                    not force
                    and
                    existing is not None
                    and existing["sha256"] == sha256
                    and existing["n_chunks"] == len(pieces)
                ):
                    self.conn.rollback()
                    return int(existing["doc_id"])

                old_ids: list[int] = []
                if existing is not None:
                    old_ids = [
                        r["id"] for r in cur.execute(
                            "SELECT id FROM chunks "
                            "WHERE doc_id=? ORDER BY id",
                            (existing["doc_id"],),
                        )
                    ]
                    cur.execute(
                        "DELETE FROM documents WHERE doc_id=?",
                        (existing["doc_id"],),
                    )

                cur.execute(
                    "INSERT INTO documents"
                    "(name, sha256, n_chunks, created_at) "
                    "VALUES(?,?,?,?)",
                    (
                        name,
                        sha256,
                        len(pieces),
                        datetime.now(timezone.utc).isoformat(
                            timespec="seconds"
                        ),
                    ),
                )
                doc_id = int(cur.lastrowid)
                new_ids: list[int] = []
                for piece, emb in zip(pieces, vectors):
                    cur.execute(
                        "INSERT INTO chunks"
                        "(doc_id, chunk_idx, page, text, embedding) "
                        "VALUES(?,?,?,?,?)",
                        (
                            doc_id,
                            piece["chunk_idx"],
                            piece.get("page"),
                            piece["text"],
                            emb.tobytes(),
                        ),
                    )
                    new_ids.append(int(cur.lastrowid))

                corpus_fingerprint = self._advance_generation(cur, doc_id)
                candidate = self._clone_candidate()
                if old_ids:
                    candidate.remove_ids(
                        np.asarray(old_ids, dtype=np.int64)
                    )
                candidate.add_with_ids(
                    vectors,
                    np.asarray(new_ids, dtype=np.int64),
                )
                self._commit_mutation(cur, candidate, corpus_fingerprint)
                return doc_id
            except Exception:
                if self.conn.in_transaction:
                    self.conn.rollback()
                raise

    def delete_document(self, name: str) -> bool:
        with self.lock:
            self._ensure_open()
            cur = self._begin_immediate()
            try:
                self._revalidate_after_write_transaction(cur)
                row = cur.execute(
                    "SELECT doc_id FROM documents WHERE name=?",
                    (name,),
                ).fetchone()
                if row is None:
                    self.conn.rollback()
                    return False

                ids = [
                    r["id"] for r in cur.execute(
                        "SELECT id FROM chunks WHERE doc_id=? ORDER BY id",
                        (row["doc_id"],),
                    )
                ]
                cur.execute(
                    "DELETE FROM documents WHERE doc_id=?",
                    (row["doc_id"],),
                )
                corpus_fingerprint = self._advance_generation(cur)
                candidate = self._clone_candidate()
                if ids:
                    candidate.remove_ids(np.asarray(ids, dtype=np.int64))
                self._commit_mutation(cur, candidate, corpus_fingerprint)
                return True
            except Exception:
                if self.conn.in_transaction:
                    self.conn.rollback()
                raise

    # ------------------------------------------------------------------ reads
    def search(self, qvec: np.ndarray, k: int) -> list[tuple[int, float]]:
        with self.lock:
            self._ensure_open()
            if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
                raise ValueError("k must be a positive integer")
            try:
                raw = np.asarray(qvec)
            except Exception as exc:
                raise TypeError("Query vector must be numeric") from exc
            if not np.issubdtype(raw.dtype, np.number):
                raise TypeError("Query vector must be numeric")
            q = np.asarray(raw, dtype=np.float32).reshape(-1)
            if q.size != self.dim:
                raise ValueError(f"Query vector must have {self.dim} values")
            if not np.isfinite(q).all():
                raise ValueError("Query vector contains non-finite values")
            self._ensure_search_consistency()
            if self.index.ntotal == 0:
                return []
            q = np.ascontiguousarray(q.reshape(1, -1), dtype=np.float32)
            scores, ids = self.index.search(
                q, min(k, self.index.ntotal)
            )
            return [
                (int(i), float(s))
                for i, s in zip(ids[0], scores[0])
                if i != -1
            ]

    def get_chunks(self, ids: list[int]) -> dict[int, Chunk]:
        if not ids:
            return {}
        with self.lock:
            self._ensure_open()
            placeholders = ",".join("?" * len(ids))
            rows = self.conn.execute(
                f"""
                SELECT c.id, c.doc_id, d.name, c.chunk_idx, c.page, c.text
                FROM chunks c
                JOIN documents d ON d.doc_id=c.doc_id
                WHERE c.id IN ({placeholders})
                """,
                ids,
            ).fetchall()
        return {
            r["id"]: Chunk(
                r["id"], r["doc_id"], r["name"],
                r["chunk_idx"], r["page"], r["text"],
            )
            for r in rows
        }

    def all_texts(self) -> list[tuple[int, str]]:
        with self.lock:
            self._ensure_open()
            return [
                (r["id"], r["text"])
                for r in self.conn.execute(
                    "SELECT id, text FROM chunks ORDER BY id"
                )
            ]

    def signature(self) -> tuple[int, int]:
        """Return corpus count and max chunk ID for cache invalidation."""
        with self.lock:
            self._ensure_open()
            r = self.conn.execute(
                "SELECT COUNT(*), COALESCE(MAX(id), 0) FROM chunks"
            ).fetchone()
            return int(r[0]), int(r[1])

    def get_document(self, name: str) -> Optional[dict]:
        with self.lock:
            self._ensure_open()
            r = self.conn.execute(
                "SELECT * FROM documents WHERE name=?", (name,)
            ).fetchone()
            return dict(r) if r else None

    def list_documents(self) -> list[dict]:
        with self.lock:
            self._ensure_open()
            return [
                dict(r) for r in self.conn.execute(
                    "SELECT * FROM documents ORDER BY created_at DESC"
                )
            ]

    def stats(self) -> dict:
        with self.lock:
            self._ensure_open()
            n_docs = self.conn.execute(
                "SELECT COUNT(*) FROM documents"
            ).fetchone()[0]
            return {
                "documents": n_docs,
                "chunks": self._count(),
                "vectors": int(self.index.ntotal),
                "dim": self.dim,
            }

    def close(self) -> None:
        """Close the SQLite connection safely."""
        with self.lock:
            if not self._closed and self.conn is not None:
                try:
                    if self.conn.in_transaction:
                        self.conn.rollback()
                    self.conn.close()
                finally:
                    self._closed = True
                    self.conn = None

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False
