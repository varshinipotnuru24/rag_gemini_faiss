import os
import tempfile
import unittest
from pathlib import Path

from rag.store import VectorStore
from rag.storage_security import (
    apply_private_permissions,
    is_owner_only_permissions,
    prepare_private_directory,
    resolve_contained_path,
    secure_storage_files,
)


class StorageSecurityTests(unittest.TestCase):
    def test_storage_directory_creation_and_permissions(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "data"
            index_dir = prepare_private_directory(root / "index")

            self.assertTrue(index_dir.is_dir())
            if os.name != "nt":
                self.assertTrue(is_owner_only_permissions(index_dir))
                self.assertTrue(is_owner_only_permissions(root))

    def test_path_containment_accepts_child_and_rejects_escape(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "data"
            child = resolve_contained_path(root, root / "index")
            self.assertEqual(child, (root / "index").resolve())

            outside = Path(temp) / "outside"
            with self.assertRaisesRegex(ValueError, "outside"):
                resolve_contained_path(root, outside)

    def test_store_rejects_index_outside_data_root(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "data"
            outside = Path(temp) / "outside"
            with self.assertRaises(ValueError):
                VectorStore(outside, 4, data_root=root)

    def test_store_creates_secure_database_and_index(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "data"
            index_dir = root / "index"
            store = VectorStore(index_dir, 4, data_root=root)
            try:
                store.add_document(
                    "secure.txt",
                    "secure-digest",
                    [{"text": "private text", "page": None, "chunk_idx": 0}],
                    __import__("numpy").ones((1, 4), dtype="float32"),
                )
                secure_storage_files(index_dir)

                for name in (
                    "chunks.db",
                    "chunks.db-wal",
                    "chunks.db-shm",
                    "faiss.index",
                ):
                    path = index_dir / name
                    if path.exists() and os.name != "nt":
                        self.assertTrue(is_owner_only_permissions(path))
            finally:
                store.close()

    def test_secure_temp_index_cleanup(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "data"
            index_dir = root / "index"
            store = VectorStore(index_dir, 4, data_root=root)
            try:
                temp_index = store._write_candidate_temp(store.index)
                self.assertTrue(temp_index.exists())
                if os.name != "nt":
                    self.assertTrue(is_owner_only_permissions(temp_index))
                temp_index.unlink()
                self.assertFalse(temp_index.exists())
            finally:
                store.close()

    def test_inaccessible_storage_path_is_reported_safely(self):
        with tempfile.TemporaryDirectory() as temp:
            blocked = Path(temp) / "blocked"
            blocked.write_text("not a directory", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "unavailable|not a directory|inaccessible"):
                prepare_private_directory(blocked)

    def test_permissions_do_not_raise_on_missing_file(self):
        with tempfile.TemporaryDirectory() as temp:
            missing = Path(temp) / "missing"
            apply_private_permissions(missing)

    def test_storage_path_symlink_is_rejected(self):
        if not hasattr(os, "symlink"):
            self.skipTest("symlinks unavailable")
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "target"
            target.mkdir()
            link = Path(temp) / "link"
            try:
                link.symlink_to(target, target_is_directory=True)
            except (OSError, NotImplementedError):
                self.skipTest("symlink creation unavailable")

            with self.assertRaises(RuntimeError):
                prepare_private_directory(link)


if __name__ == "__main__":
    unittest.main()
