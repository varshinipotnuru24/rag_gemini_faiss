import tempfile
import threading
import unittest
import sqlite3
from pathlib import Path
from unittest.mock import patch

import faiss
import numpy as np

from rag.store import VectorStore


DIM = 4


def pieces(*texts):
    return [
        {"text": text, "page": index + 1, "chunk_idx": index}
        for index, text in enumerate(texts)
    ]


def embeddings(count):
    values = np.arange(count * DIM, dtype=np.float32).reshape(count, DIM)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return values / norms


class VectorStoreReliabilityTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.store = VectorStore(Path(self.tempdir.name) / "index", DIM)

    def tearDown(self):
        self.store.close()
        self.tempdir.cleanup()

    def test_duplicate_ingestion_is_no_op(self):
        doc_id = self.store.add_document(
            "report.txt", "digest-a", pieces("first", "second"),
            embeddings(2),
        )
        duplicate_id = self.store.add_document(
            "report.txt", "digest-a", pieces("first", "second"),
            embeddings(2),
        )

        self.assertEqual(doc_id, duplicate_id)
        self.assertEqual(self.store.stats()["documents"], 1)
        self.assertEqual(self.store.stats()["chunks"], 2)

    def test_document_replacement_removes_old_chunks(self):
        self.store.add_document(
            "report.txt", "digest-a", pieces("old-1", "old-2"),
            embeddings(2),
        )
        replacement_id = self.store.add_document(
            "report.txt", "digest-b", pieces("new"),
            embeddings(1),
        )

        document = self.store.get_document("report.txt")
        texts = [text for _, text in self.store.all_texts()]
        self.assertEqual(document["doc_id"], replacement_id)
        self.assertEqual(document["n_chunks"], 1)
        self.assertEqual(document["sha256"], "digest-b")
        self.assertEqual(texts, ["new"])
        self.assertEqual(self.store.stats()["vectors"], 1)

    def test_document_deletion_removes_sqlite_and_faiss(self):
        self.store.add_document(
            "report.txt", "digest-a", pieces("text"),
            embeddings(1),
        )
        self.assertTrue(self.store.delete_document("report.txt"))
        self.assertFalse(self.store.delete_document("report.txt"))
        self.assertIsNone(self.store.get_document("report.txt"))
        self.assertEqual(self.store.stats()["chunks"], 0)
        self.assertEqual(self.store.stats()["vectors"], 0)

    def test_database_insert_failure_rolls_back_document(self):
        self.store.add_document(
            "existing.txt", "existing", pieces("existing"),
            embeddings(1),
        )
        self.store.conn.execute(
            """
            CREATE TRIGGER fail_chunk_insert
            BEFORE INSERT ON chunks
            BEGIN
                SELECT RAISE(ABORT, 'forced database failure');
            END
            """
        )
        self.store.conn.commit()

        try:
            with self.assertRaisesRegex(Exception, "forced database failure"):
                self.store.add_document(
                    "replacement.txt", "replacement",
                    pieces("partial"),
                    embeddings(1),
                )
        finally:
            self.store.conn.execute("DROP TRIGGER fail_chunk_insert")
            self.store.conn.commit()

        self.assertIsNotNone(self.store.get_document("existing.txt"))
        self.assertIsNone(self.store.get_document("replacement.txt"))
        self.assertEqual(self.store.stats()["chunks"], 1)
        self.assertEqual(self.store.stats()["vectors"], 1)

    def test_faiss_write_failure_rolls_back_database_mutation(self):
        self.store.add_document(
            "existing.txt", "existing", pieces("existing"),
            embeddings(1),
        )
        before = self.store.stats()

        with patch("rag.store.faiss.write_index", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                self.store.add_document(
                    "new.txt", "new", pieces("new"),
                    embeddings(1),
                )

        self.assertIsNone(self.store.get_document("new.txt"))
        self.assertEqual(self.store.stats(), before)

    def test_faiss_replace_failure_keeps_complete_sqlite_record(self):
        with patch("rag.store.os.replace", side_effect=OSError("replace failed")):
            with self.assertRaisesRegex(RuntimeError, "could not be replaced"):
                self.store.add_document(
                    "new.txt", "new", pieces("new"),
                    embeddings(1),
                )

        self.assertIsNotNone(self.store.get_document("new.txt"))
        self.assertEqual(self.store.stats()["chunks"], 1)
        self.assertEqual(self.store.all_texts()[0][1], "new")
        self.store.reload()
        self.assertEqual(self.store.stats()["vectors"], 1)

    def test_missing_faiss_index_rebuilds_from_sqlite(self):
        self.store.add_document(
            "new.txt", "new", pieces("new"),
            embeddings(1),
        )
        self.store.index_path.unlink()
        self.store.reload()

        self.assertEqual(self.store.stats()["vectors"], 1)
        self.assertTrue(self.store.index_path.exists())

    def test_corrupted_faiss_index_rebuilds_from_sqlite(self):
        self.store.add_document(
            "new.txt", "new", pieces("new"),
            embeddings(1),
        )
        self.store.index_path.write_bytes(b"not a faiss index")
        self.store.reload()

        self.assertEqual(self.store.stats()["vectors"], 1)

    def test_repeated_search_skips_fingerprint_and_file_hash(self):
        self.store.add_document(
            "unchanged.txt", "unchanged", pieces("unchanged"),
            embeddings(1),
        )

        with patch.object(
            self.store,
            "_corpus_fingerprint",
            wraps=self.store._corpus_fingerprint,
        ) as fingerprint, patch.object(
            self.store,
            "_corpus_fingerprint_cursor",
            wraps=self.store._corpus_fingerprint_cursor,
        ) as cursor_fingerprint, patch.object(
            self.store,
            "_file_sha256",
            wraps=self.store._file_sha256,
        ) as file_hash:
            query = np.ascontiguousarray(
                np.eye(DIM, dtype=np.float32)[0].reshape(1, -1)
            )
            for _ in range(5):
                self.store.search(query, 1)

        fingerprint.assert_not_called()
        cursor_fingerprint.assert_not_called()
        file_hash.assert_not_called()

    def test_missing_generation_metadata_triggers_full_validation(self):
        self.store.add_document(
            "metadata.txt", "metadata", pieces("metadata"),
            embeddings(1),
        )
        self.store.conn.execute(
            "DELETE FROM meta WHERE key='index_generation'"
        )
        self.store.conn.commit()

        with patch.object(
            self.store,
            "_corpus_fingerprint_cursor",
            wraps=self.store._corpus_fingerprint_cursor,
        ) as cursor_fingerprint:
            self.store.search(
                np.ascontiguousarray(
                    np.eye(DIM, dtype=np.float32)[0].reshape(1, -1)
                ),
                1,
            )

        cursor_fingerprint.assert_called()

    def test_invalid_generation_metadata_triggers_full_validation(self):
        self.store.add_document(
            "metadata.txt", "metadata", pieces("metadata"),
            embeddings(1),
        )
        self.store.conn.execute(
            "UPDATE meta SET value='invalid' WHERE key='index_generation'"
        )
        self.store.conn.commit()

        with patch.object(
            self.store,
            "_corpus_fingerprint_cursor",
            wraps=self.store._corpus_fingerprint_cursor,
        ) as cursor_fingerprint:
            self.store.search(
                np.ascontiguousarray(
                    np.eye(DIM, dtype=np.float32)[0].reshape(1, -1)
                ),
                1,
            )

        cursor_fingerprint.assert_called()

    def test_stale_faiss_index_with_matching_count_and_dim_is_rebuilt(self):
        self.store.add_document(
            "one.txt", "one", pieces("one"),
            embeddings(1),
        )

        stale = faiss.IndexIDMap2(faiss.IndexFlatIP(DIM))
        stale.add_with_ids(
            np.ascontiguousarray(np.array([[1, 0, 0, 0]], dtype=np.float32)),
            np.asarray([999], dtype=np.int64),
        )
        faiss.write_index(stale, str(self.store.index_path))

        self.store.reload()
        sqlite_ids = [row_id for row_id, _ in self.store.all_texts()]
        _, ids = self.store.index.search(
            np.ascontiguousarray(np.array([[1, 0, 0, 0]], dtype=np.float32)),
            1,
        )
        self.assertEqual([int(ids[0, 0])], sqlite_ids)
        self.assertEqual(self.store.stats()["vectors"], 1)

    def test_restart_persists_sqlite_and_faiss(self):
        self.store.add_document(
            "persist.txt", "persist", pieces("persisted"),
            embeddings(1),
        )
        index_dir = self.store.dir
        self.store.close()

        reopened = VectorStore(index_dir, DIM)
        try:
            self.assertEqual(reopened.stats()["documents"], 1)
            self.assertEqual(reopened.stats()["vectors"], 1)
            self.assertEqual(reopened.get_document("persist.txt")["sha256"], "persist")
        finally:
            reopened.close()

    def test_concurrent_writers(self):
        errors = []

        def add_document(index):
            try:
                self.store.add_document(
                    f"doc-{index}.txt",
                    f"digest-{index}",
                    pieces(f"text-{index}", f"text-{index}-2"),
                    embeddings(2),
                )
            except Exception as exc:
                errors.append(exc)

        threads = [
            threading.Thread(target=add_document, args=(index,))
            for index in range(8)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(errors, [])
        self.assertEqual(self.store.stats()["documents"], 8)
        self.assertEqual(self.store.stats()["chunks"], 16)
        self.assertEqual(self.store.stats()["vectors"], 16)

    def test_two_instances_concurrently_replace_delete_and_insert(self):
        index_dir = self.store.dir
        second = VectorStore(index_dir, DIM)
        try:
            self.store.add_document(
                "replace.txt", "old", pieces("old"),
                embeddings(1),
            )
            self.store.add_document(
                "delete.txt", "delete", pieces("delete-me"),
                embeddings(1),
            )
            self.store.add_document(
                "keep.txt", "keep", pieces("keep"),
                embeddings(1),
            )

            barrier = threading.Barrier(3)
            errors = []

            def replace_document():
                try:
                    barrier.wait()
                    self.store.add_document(
                        "replace.txt", "new",
                        pieces("replacement"),
                        embeddings(1),
                    )
                except Exception as exc:
                    errors.append(exc)

            def insert_document():
                try:
                    barrier.wait()
                    second.add_document(
                        "insert.txt", "insert",
                        pieces("inserted-1", "inserted-2"),
                        embeddings(2),
                    )
                except Exception as exc:
                    errors.append(exc)

            def delete_document():
                try:
                    barrier.wait()
                    second.delete_document("delete.txt")
                except Exception as exc:
                    errors.append(exc)

            threads = [
                threading.Thread(target=replace_document),
                threading.Thread(target=insert_document),
                threading.Thread(target=delete_document),
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()

            self.assertEqual(errors, [])

            # Both instances should observe the final committed corpus.
            self.store.reload()
            second.reload()
            self.assertEqual(self.store.stats()["documents"], 3)
            self.assertEqual(second.stats()["documents"], 3)

            self.assertEqual(self.store.stats()["chunks"], 4)
            self.assertEqual(self.store.stats()["vectors"], 4)
            self.assertIsNone(self.store.get_document("delete.txt"))
            self.assertEqual(
                self.store.get_document("replace.txt")["sha256"],
                "new",
            )
            self.assertEqual(
                self.store.get_document("insert.txt")["n_chunks"],
                2,
            )

            sqlite_ids = {
                row_id for row_id, _ in self.store.all_texts()
            }
            query = np.ascontiguousarray(
                np.eye(DIM, dtype=np.float32)[0].reshape(1, -1)
            )
            _, found_ids = self.store.index.search(query, 4)
            faiss_ids = {
                int(row_id)
                for row_id in found_ids[0]
                if int(row_id) != -1
            }
            self.assertEqual(faiss_ids, sqlite_ids)
        finally:
            second.close()

        self.store.close()
        reopened = VectorStore(index_dir, DIM)
        try:
            self.assertEqual(reopened.stats()["documents"], 3)
            self.assertEqual(reopened.stats()["chunks"], 4)
            self.assertEqual(reopened.stats()["vectors"], 4)
            _, found_ids = reopened.index.search(
                np.ascontiguousarray(
                    np.eye(DIM, dtype=np.float32)[0].reshape(1, -1)
                ),
                4,
            )
            sqlite_ids = {
                row_id for row_id, _ in reopened.all_texts()
            }
            faiss_ids = {
                int(row_id)
                for row_id in found_ids[0]
                if int(row_id) != -1
            }
            self.assertEqual(faiss_ids, sqlite_ids)
        finally:
            reopened.close()

        self.store = VectorStore(index_dir, DIM)

    def test_rebuild_concurrent_with_insert_and_replace(self):
        index_dir = self.store.dir
        second = VectorStore(index_dir, DIM)
        try:
            self.store.add_document(
                "replace.txt", "old", pieces("old"),
                embeddings(1),
            )
            self.store.add_document(
                "keep.txt", "keep", pieces("keep"),
                embeddings(1),
            )

            rebuild_in_transaction = threading.Event()
            release_rebuild = threading.Event()
            writer_attempted_transaction = threading.Event()
            writer_completed = threading.Event()
            original_build = self.store._build_index_from_sqlite
            original_begin_immediate = second._begin_immediate
            errors = []

            def synchronized_build(source=None):
                rebuild_in_transaction.set()
                if not release_rebuild.wait(timeout=5):
                    raise TimeoutError(
                        "Timed out waiting to release rebuild transaction"
                    )
                return original_build(source)

            def synchronized_begin_immediate():
                writer_attempted_transaction.set()
                return original_begin_immediate()

            def rebuild():
                try:
                    with patch.object(
                        self.store,
                        "_build_index_from_sqlite",
                        side_effect=synchronized_build,
                    ):
                        self.store.rebuild_index()
                except Exception as exc:
                    errors.append(exc)

            def replace_and_insert():
                try:
                    with patch.object(
                        second,
                        "_begin_immediate",
                        side_effect=synchronized_begin_immediate,
                    ):
                        second.add_document(
                            "replace.txt", "new", pieces("replacement"),
                            embeddings(1),
                        )
                        second.add_document(
                            "insert.txt", "insert", pieces("inserted"),
                            embeddings(1),
                        )
                except Exception as exc:
                    errors.append(exc)
                finally:
                    writer_completed.set()

            rebuild_thread = threading.Thread(target=rebuild)
            writer_thread = threading.Thread(target=replace_and_insert)
            rebuild_thread.start()
            try:
                self.assertTrue(
                    rebuild_in_transaction.wait(timeout=5),
                    "rebuild_index did not acquire or enter its transaction",
                )
                writer_thread.start()

                self.assertTrue(
                    writer_attempted_transaction.wait(timeout=5),
                    "second instance did not attempt its write transaction",
                )
                self.assertFalse(
                    writer_completed.wait(timeout=0.25),
                    "second instance completed its write while rebuild held BEGIN IMMEDIATE",
                )
            finally:
                release_rebuild.set()
                rebuild_thread.join(timeout=5)
                if writer_thread.ident is not None:
                    writer_thread.join(timeout=5)

            self.assertFalse(rebuild_thread.is_alive())
            self.assertFalse(writer_thread.is_alive())
            self.assertTrue(
                writer_completed.is_set(),
                "second instance did not complete after rebuild released",
            )

            self.assertEqual(errors, [])
            self.store.reload()
            second.reload()
            self.assertEqual(self.store.stats()["documents"], 3)
            self.assertEqual(second.stats()["documents"], 3)
            self.assertEqual(self.store.stats()["chunks"], 3)
            self.assertEqual(self.store.stats()["vectors"], 3)
            self.assertEqual(
                self.store.get_document("replace.txt")["sha256"],
                "new",
            )
            self.assertIsNotNone(self.store.get_document("insert.txt"))

            sqlite_ids = {
                row_id for row_id, _ in self.store.all_texts()
            }
            _, found_ids = self.store.index.search(
                np.ascontiguousarray(
                    np.eye(DIM, dtype=np.float32)[0].reshape(1, -1)
                ),
                3,
            )
            faiss_ids = {
                int(row_id)
                for row_id in found_ids[0]
                if int(row_id) != -1
            }
            self.assertEqual(faiss_ids, sqlite_ids)
        finally:
            second.close()

        self.store.close()
        reopened = VectorStore(index_dir, DIM)
        try:
            self.assertEqual(reopened.stats()["documents"], 3)
            self.assertEqual(reopened.stats()["chunks"], 3)
            self.assertEqual(reopened.stats()["vectors"], 3)
            sqlite_ids = {
                row_id for row_id, _ in reopened.all_texts()
            }
            _, found_ids = reopened.index.search(
                np.ascontiguousarray(
                    np.eye(DIM, dtype=np.float32)[0].reshape(1, -1)
                ),
                3,
            )
            faiss_ids = {
                int(row_id)
                for row_id in found_ids[0]
                if int(row_id) != -1
            }
            self.assertEqual(faiss_ids, sqlite_ids)
        finally:
            reopened.close()

        self.store = VectorStore(index_dir, DIM)

    def test_search_detects_external_insert_without_unnecessary_rebuild(self):
        first = self.store
        second = VectorStore(self.store.dir, DIM)
        try:
            first.add_document(
                "before.txt", "before", pieces("before"),
                embeddings(1),
            )
            with patch.object(
                first,
                "_build_index_from_sqlite",
                wraps=first._build_index_from_sqlite,
            ) as rebuild:
                result = first.search(
                    np.ascontiguousarray(
                        np.eye(DIM, dtype=np.float32)[0].reshape(1, -1)
                    ),
                    1,
                )
                self.assertTrue(result)
                rebuild.assert_not_called()

                second.add_document(
                    "external.txt", "external", pieces("external"),
                    embeddings(1),
                )
                result = first.search(
                    np.ascontiguousarray(
                        np.eye(DIM, dtype=np.float32)[0].reshape(1, -1)
                    ),
                    2,
                )
                self.assertTrue(result)
                rebuild.assert_called()
        finally:
            second.close()

    def test_search_detects_external_replace_and_delete(self):
        second = VectorStore(self.store.dir, DIM)
        try:
            self.store.add_document(
                "replace.txt", "old", pieces("old"),
                embeddings(1),
            )
            second.search(
                np.ascontiguousarray(
                    np.eye(DIM, dtype=np.float32)[0].reshape(1, -1)
                ),
                1,
            )

            second.add_document(
                "replace.txt", "new", pieces("replacement"),
                embeddings(1),
            )
            result = self.store.search(
                np.ascontiguousarray(
                    np.eye(DIM, dtype=np.float32)[0].reshape(1, -1)
                ),
                2,
            )
            self.assertTrue(result)
            self.assertEqual(
                self.store.get_document("replace.txt")["sha256"],
                "new",
            )

            second.delete_document("replace.txt")
            self.store.search(
                np.ascontiguousarray(
                    np.eye(DIM, dtype=np.float32)[0].reshape(1, -1)
                ),
                2,
            )
            self.assertIsNone(self.store.get_document("replace.txt"))
        finally:
            second.close()

    def test_sqlite_commit_failure_after_faiss_replacement_recovers_search(self):
        with patch.object(
            self.store,
            "_commit_transaction",
            side_effect=sqlite3.OperationalError("forced commit failure"),
        ):
            with self.assertRaisesRegex(
                sqlite3.OperationalError,
                "forced commit",
            ):
                self.store.add_document(
                    "failed.txt", "failed", pieces("failed"),
                    embeddings(1),
                )

            result = self.store.search(
                np.ascontiguousarray(
                    np.eye(DIM, dtype=np.float32)[0].reshape(1, -1)
                ),
                1,
            )
            self.assertEqual(result, [])

        self.assertIsNone(self.store.get_document("failed.txt"))
        self.assertEqual(self.store.stats()["chunks"], 0)
        self.assertEqual(self.store.stats()["vectors"], 0)

    def test_faiss_replace_failure_marks_store_for_recovery(self):
        with patch("rag.store.os.replace", side_effect=OSError("replace failed")):
            with self.assertRaisesRegex(RuntimeError, "could not be replaced"):
                self.store.add_document(
                    "committed.txt", "digest", pieces("committed"),
                    embeddings(1),
                )

        self.assertTrue(self.store._needs_recovery)
        self.store.search(
            np.ascontiguousarray(
                np.eye(DIM, dtype=np.float32)[0].reshape(1, -1)
            ),
            1,
        )
        self.assertFalse(self.store._needs_recovery)

    def test_embedding_dimension_and_values_are_validated(self):
        with self.assertRaisesRegex(ValueError, "shape"):
            self.store.add_document(
                "bad.txt", "bad", pieces("bad"),
                np.ones((1, DIM + 1), dtype=np.float32),
            )
        with self.assertRaisesRegex(ValueError, "non-finite"):
            self.store.add_document(
                "bad.txt", "bad", pieces("bad"),
                np.array([[np.nan] * DIM], dtype=np.float32),
            )
        with self.assertRaisesRegex(TypeError, "numeric"):
            self.store.add_document(
                "bad.txt", "bad", pieces("bad"),
                np.array([["x"] * DIM], dtype=np.str_),
            )


if __name__ == "__main__":
    unittest.main()
