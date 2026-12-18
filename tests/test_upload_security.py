import os
import tempfile
import unittest
from pathlib import Path

from rag.upload_security import (
    MAX_UPLOAD_BYTES,
    cleanup_temp_upload,
    prepare_upload_directory,
    sanitize_server_diagnostic,
    sanitize_upload_filename,
    temporary_uploaded_file,
    validate_upload_size,
)


class FakeUpload:
    def __init__(self, data=b"", size=None):
        self.data = data
        self.size = len(data) if size is None else size
        self.getbuffer_calls = 0

    def getbuffer(self):
        self.getbuffer_calls += 1
        return memoryview(self.data)


class UploadSecurityTests(unittest.TestCase):
    def test_oversized_upload_is_rejected_before_getbuffer(self):
        upload = FakeUpload(
            data=b"small",
            size=MAX_UPLOAD_BYTES + 1,
        )
        with self.assertRaisesRegex(ValueError, "100 MB"):
            validate_upload_size(upload)
        self.assertEqual(upload.getbuffer_calls, 0)

    def test_temporary_upload_is_cleaned_after_success(self):
        upload = FakeUpload(b"hello", size=5)
        with tempfile.TemporaryDirectory() as directory:
            with temporary_uploaded_file(
                upload,
                directory,
                "hello.txt",
            ) as temporary:
                self.assertTrue(temporary.exists())
                self.assertEqual(temporary.read_bytes(), b"hello")
            self.assertFalse(temporary.exists())

    def test_temporary_upload_is_cleaned_after_failure(self):
        upload = FakeUpload(b"hello", size=5)
        with tempfile.TemporaryDirectory() as directory:
            temporary = None
            with self.assertRaisesRegex(RuntimeError, "ingestion failed"):
                with temporary_uploaded_file(
                    upload,
                    directory,
                    "hello.txt",
                ) as temporary:
                    temporary = temporary
                    raise RuntimeError("ingestion failed")
            self.assertFalse(temporary.exists())

    def test_unsafe_and_traversal_filenames_are_rejected(self):
        for name in ("", ".", "..", "../evil.txt", "..\\evil.txt", "bad\x00name.txt"):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    sanitize_upload_filename(name)

    def test_symlink_upload_directory_is_rejected(self):
        if not hasattr(os, "symlink"):
            self.skipTest("symlinks are unavailable")
        with tempfile.TemporaryDirectory() as parent:
            target = Path(parent) / "target"
            target.mkdir()
            link = Path(parent) / "uploads"
            try:
                link.symlink_to(target, target_is_directory=True)
            except (OSError, NotImplementedError):
                self.skipTest("symlink creation is unavailable")

            with self.assertRaises(ValueError):
                prepare_upload_directory(link)

    def test_cleanup_does_not_delete_unrelated_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            unrelated = root / "existing.txt"
            unrelated.write_text("keep me", encoding="utf-8")

            with self.assertRaises(ValueError):
                cleanup_temp_upload(unrelated, root)
            self.assertTrue(unrelated.exists())
            self.assertEqual(unrelated.read_text(encoding="utf-8"), "keep me")

    def test_diagnostic_redacts_secrets_paths_and_provider_keys(self):
        diagnostic = sanitize_server_diagnostic(
            RuntimeError(
                "api_key=top-secret at C:\\Users\\alice\\private.txt "
                "AIzaABCDEFGHIJKLMNOPQRSTUV"
            ),
            ("top-secret",),
        )
        self.assertNotIn("top-secret", diagnostic)
        self.assertNotIn("AIza", diagnostic)
        self.assertNotIn("C:\\", diagnostic)
        self.assertNotIn("alice", diagnostic)

    def test_app_has_no_unsafe_html_or_persistent_upload_deletion(self):
        app_path = Path(__file__).resolve().parent.parent / "app.py"
        source = app_path.read_text(encoding="utf-8")
        self.assertNotIn("unsafe_allow_html=True", source)
        self.assertNotIn("(BASE.uploads_dir / d[", source)


if __name__ == "__main__":
    unittest.main()
