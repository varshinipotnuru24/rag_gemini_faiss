import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from rag.loaders import (
    MAX_DOCX_ENTRIES,
    MAX_DOCX_UNCOMPRESSED_BYTES,
    MAX_FILE_BYTES,
    load_file,
)


class DocumentLoaderSecurityTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)

    def tearDown(self):
        self.tempdir.cleanup()

    def test_invalid_pdf_signature_is_rejected(self):
        path = self.root / "document.pdf"
        path.write_bytes(b"NOT A PDF\n%%EOF")

        with self.assertRaisesRegex(ValueError, "PDF signature"):
            load_file(path)

    def test_pdf_with_missing_eof_is_rejected(self):
        path = self.root / "document.pdf"
        path.write_bytes(b"%PDF-1.7\n1 0 obj\n")

        with self.assertRaisesRegex(ValueError, "EOF marker"):
            load_file(path)

    def test_malformed_pdf_parser_error_is_controlled(self):
        path = self.root / "document.pdf"
        path.write_bytes(b"%PDF-1.7\nmalformed\n%%EOF")

        with patch("pypdf.PdfReader", side_effect=RuntimeError("secret /tmp/internal.pdf")):
            with self.assertRaisesRegex(RuntimeError, "^Failed to read PDF document$"):
                load_file(path)

    def test_invalid_docx_zip_is_rejected(self):
        path = self.root / "document.docx"
        path.write_bytes(b"not a zip archive")

        with self.assertRaisesRegex(ValueError, "not a ZIP archive"):
            load_file(path)

    def test_docx_missing_required_components_is_rejected(self):
        path = self.root / "document.docx"
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("word/_rels/document.xml.rels", "<Relationships/>")

        with self.assertRaisesRegex(ValueError, "required Office document components"):
            load_file(path)

    def test_docx_missing_document_xml_is_rejected(self):
        path = self.root / "document.docx"
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("[Content_Types].xml", "<Types/>")

        with self.assertRaisesRegex(ValueError, "required Office document components"):
            load_file(path)

    def test_docx_too_many_entries_is_rejected(self):
        path = self.root / "entries.docx"
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("[Content_Types].xml", "<Types/>")
            archive.writestr("word/document.xml", "<document/>")
            for index in range(MAX_DOCX_ENTRIES):
                archive.writestr(f"extra/{index}.txt", "x")

        with self.assertRaisesRegex(ValueError, "too many ZIP entries"):
            load_file(path)

    def test_docx_suspicious_compression_ratio_is_rejected(self):
        path = self.root / "ratio.docx"
        payload = "A" * (1024 * 1024)
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("[Content_Types].xml", "<Types/>")
            archive.writestr("word/document.xml", payload)

        with self.assertRaisesRegex(ValueError, "suspicious compression ratio"):
            load_file(path)

    def test_docx_uncompressed_size_limit_is_rejected(self):
        path = self.root / "large.docx"
        with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as archive:
            archive.writestr("[Content_Types].xml", "<Types/>")
            archive.writestr("word/document.xml", "x")
            archive.writestr(
                "large.txt",
                "A" * (MAX_DOCX_UNCOMPRESSED_BYTES + 1),
            )

        with self.assertRaisesRegex(ValueError, "uncompressed content is too large"):
            load_file(path)

    def test_zip_entry_traversal_is_rejected(self):
        path = self.root / "traversal.docx"
        with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as archive:
            archive.writestr("[Content_Types].xml", "<Types/>")
            archive.writestr("word/document.xml", "<document/>")
            archive.writestr("../outside.txt", "x")

        with self.assertRaisesRegex(ValueError, "unsafe ZIP entry path"):
            load_file(path)

    def test_oversized_document_is_rejected(self):
        path = self.root / "large.txt"
        with path.open("wb") as stream:
            stream.write(b"x" * (MAX_FILE_BYTES + 1))

        with self.assertRaisesRegex(ValueError, "File is too large"):
            load_file(path)

    def test_text_extension_rejects_pdf_or_zip_content(self):
        for name, content in (
            ("mismatch.txt", b"%PDF-1.7\n%%EOF"),
            ("mismatch.md", b"PK\x03\x04zip-data"),
        ):
            with self.subTest(name=name):
                path = self.root / name
                path.write_bytes(content)
                with self.assertRaisesRegex(ValueError, "does not match"):
                    load_file(path)

    def test_pdf_extension_rejects_docx_zip_content(self):
        path = self.root / "mismatch.pdf"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("[Content_Types].xml", "<Types/>")
            archive.writestr("word/document.xml", "<document/>")

        with self.assertRaisesRegex(ValueError, "PDF signature"):
            load_file(path)

    def test_symlink_document_is_rejected(self):
        if not hasattr(os, "symlink"):
            self.skipTest("symlinks are unavailable")
        target = self.root / "target.txt"
        target.write_text("hello", encoding="utf-8")
        link = self.root / "link.txt"
        try:
            link.symlink_to(target)
        except (OSError, NotImplementedError):
            self.skipTest("symlink creation is unavailable")

        with self.assertRaisesRegex(ValueError, "symbolic link"):
            load_file(link)


if __name__ == "__main__":
    unittest.main()
