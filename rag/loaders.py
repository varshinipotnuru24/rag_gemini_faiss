"""Document loaders: PDF, DOCX, TXT, MD -> list of text segments (PDF = one segment per page)."""
from __future__ import annotations

import re
import os
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".markdown"}
MAX_FILE_BYTES = 100 * 1024 * 1024
MAX_PDF_PAGES = 1000
MAX_EXTRACTED_TEXT_BYTES = 50 * 1024 * 1024
MAX_DOCX_ENTRIES = 1000
MAX_DOCX_UNCOMPRESSED_BYTES = 50 * 1024 * 1024
MAX_DOCX_COMPRESSION_RATIO = 100.0
DOCX_REQUIRED_ENTRIES = {"[Content_Types].xml", "word/document.xml"}


@dataclass
class Segment:
    text: str
    page: Optional[int] = None


def _clean(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # de-hyphenate line-wrapped words
    return text.strip()


def _validate_pdf_signature(path: Path) -> None:
    with path.open("rb") as stream:
        header = stream.read(1024)
    if not header.startswith(b"%PDF-"):
        raise ValueError("Invalid PDF: missing valid PDF signature")

    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 1024), os.SEEK_SET)
        tail = stream.read(1024)
    if b"%%EOF" not in tail:
        raise ValueError("Malformed PDF: missing EOF marker")


def _validate_docx_archive(path: Path) -> zipfile.ZipFile:
    if not zipfile.is_zipfile(path):
        raise ValueError("Invalid DOCX: file is not a ZIP archive")

    try:
        archive = zipfile.ZipFile(path, "r")
    except (OSError, zipfile.BadZipFile) as exc:
        raise ValueError("Invalid DOCX: ZIP archive could not be opened") from exc

    try:
        entries = archive.infolist()
        if len(entries) > MAX_DOCX_ENTRIES:
            raise ValueError("Invalid DOCX: too many ZIP entries")

        total_uncompressed = 0
        names: set[str] = set()
        for entry in entries:
            normalized_name = entry.filename.replace("\\", "/")
            if (
                normalized_name.startswith("/")
                or ".." in normalized_name.split("/")
            ):
                raise ValueError("Invalid DOCX: unsafe ZIP entry path")
            if normalized_name in names:
                raise ValueError("Invalid DOCX: duplicate ZIP entries are not allowed")
            names.add(normalized_name)
            if entry.flag_bits & 0x1:
                raise ValueError("Invalid DOCX: encrypted ZIP entries are not supported")
            mode = entry.external_attr >> 16
            if mode and (mode & 0xF000) == 0xA000:
                raise ValueError("Invalid DOCX: symbolic link entries are not allowed")

            uncompressed = entry.file_size
            compressed = entry.compress_size
            total_uncompressed += uncompressed
            if total_uncompressed > MAX_DOCX_UNCOMPRESSED_BYTES:
                raise ValueError("Invalid DOCX: uncompressed content is too large")
            if uncompressed > 0:
                denominator = max(compressed, 1)
                if uncompressed / denominator > MAX_DOCX_COMPRESSION_RATIO:
                    raise ValueError("Invalid DOCX: suspicious compression ratio")

        missing = DOCX_REQUIRED_ENTRIES - names
        if missing:
            raise ValueError("Invalid DOCX: required Office document components are missing")

        try:
            archive.read("[Content_Types].xml", pwd=None)
            archive.read("word/document.xml", pwd=None)
        except (KeyError, RuntimeError, OSError, zipfile.BadZipFile) as exc:
            raise ValueError("Invalid DOCX: required components could not be read") from exc

        return archive
    except Exception:
        archive.close()
        raise


def load_file(path: str | Path) -> list[Segment]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if path.is_symlink():
        raise ValueError("Document path must not be a symbolic link")
    if not path.is_file():
        raise ValueError(f"Expected a file: {path}")
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise ValueError("Document could not be inspected safely") from exc
    if size > MAX_FILE_BYTES:
        raise ValueError(f"File is too large ({size} bytes). Maximum is {MAX_FILE_BYTES} bytes.")
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}")

    if ext == ".pdf":
        from pypdf import PdfReader

        _validate_pdf_signature(path)
        try:
            reader = PdfReader(str(path))
            segments = []
            if len(reader.pages) > MAX_PDF_PAGES:
                raise ValueError("Malformed PDF: document has too many pages")
            extracted_bytes = 0
            for i, page in enumerate(reader.pages, start=1):
                text = _clean(page.extract_text() or "")
                if text:
                    text_bytes = len(text.encode("utf-8", errors="replace"))
                    extracted_bytes += text_bytes
                    if extracted_bytes > MAX_EXTRACTED_TEXT_BYTES:
                        raise ValueError("Malformed PDF: extracted text is too large")
                    segments.append(Segment(text, page=i))
            return segments
        except ValueError:
            raise
        except Exception as exc:
            raise RuntimeError("Failed to read PDF document") from exc

    if ext == ".docx":
        from docx import Document

        archive = _validate_docx_archive(path)
        try:
            doc = Document(str(path))
            text = "\n\n".join(
                paragraph.text
                for paragraph in doc.paragraphs
                if paragraph.text.strip()
            )
            if len(text.encode("utf-8", errors="replace")) > MAX_EXTRACTED_TEXT_BYTES:
                raise ValueError("Invalid DOCX: extracted text is too large")
            return [Segment(_clean(text))] if text.strip() else []
        except ValueError:
            raise
        except Exception as exc:
            raise RuntimeError("Failed to read DOCX document") from exc
        finally:
            archive.close()

    with path.open("rb") as stream:
        header = stream.read(8)
    if header.startswith(b"%PDF-") or header.startswith(b"PK"):
        raise ValueError("Invalid text document: file content does not match its extension")

    try:
        encoded = path.read_bytes()
    except OSError as exc:
        raise ValueError("Document could not be read safely") from exc
    try:
        text = encoded.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("Invalid UTF-8 encoding in text document") from exc
    if len(text.encode("utf-8")) > MAX_EXTRACTED_TEXT_BYTES:
        raise ValueError("Extracted text is too large")
    text = _clean(text)
    return [Segment(text)] if text else []
