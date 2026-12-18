import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

try:
    from docx import Document
except ImportError:
    Document = None

from rag.chunking import FixedSizeChunker, RecursiveCharacterChunker
from rag.config import Settings
from rag.loaders import Segment, load_file
from rag.pipeline import IngestionPhaseError, IngestionPipeline
from rag.store import VectorStore


DIM = 4


class MockEmbedClient:
    def __init__(self, fail=False):
        self.fail = fail
        self.calls = []

    def embed(self, texts, task_type="RETRIEVAL_DOCUMENT", progress=None):
        self.calls.append((list(texts), task_type))
        if self.fail:
            raise RuntimeError("mock embedding unavailable")
        count = len(texts)
        values = np.arange(count * DIM, dtype=np.float32).reshape(count, DIM)
        norms = np.linalg.norm(values, axis=1, keepdims=True)
        norms[norms == 0] = 1
        return values / norms


class IngestionEndToEndTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        self.settings = replace(
            Settings(),
            data_dir=self.root,
            embed_dim=DIM,
            chunking_strategy="recursive",
            min_chunk_chars=5,
            max_chunk_chars=30,
            overlap_sentences=1,
        )
        self.store = VectorStore(self.settings.index_dir, DIM)

    def tearDown(self):
        self.store.close()
        self.tempdir.cleanup()

    def test_txt_file_ingestion_stores_chunks_and_metadata(self):
        path = self.root / "sample.txt"
        path.write_text(
            "First paragraph.\n\nSecond paragraph on one page.",
            encoding="utf-8",
        )
        client = MockEmbedClient()
        pipeline = IngestionPipeline(self.store, client, self.settings)

        result = pipeline.ingest_path(path)

        self.assertEqual(result.status, "ingested")
        self.assertGreater(result.n_chunks, 0)
        document = self.store.get_document("sample.txt")
        self.assertIsNotNone(document)
        self.assertEqual(document["n_chunks"], result.n_chunks)

        rows = self.store.all_texts()
        self.assertEqual(len(rows), result.n_chunks)
        chunks = self.store.get_chunks([row_id for row_id, _ in rows])
        self.assertTrue(all(chunk.doc_name == "sample.txt" for chunk in chunks.values()))
        self.assertTrue(all(chunk.page is None for chunk in chunks.values()))
        self.assertTrue(all(chunk.chunk_idx >= 0 for chunk in chunks.values()))
        self.assertEqual(self.store.stats()["vectors"], result.n_chunks)

    def test_markdown_file_ingestion(self):
        path = self.root / "guide.md"
        path.write_text(
            "# Guide\n\nA Markdown paragraph.\n\nAnother paragraph.",
            encoding="utf-8",
        )
        pipeline = IngestionPipeline(
            self.store,
            MockEmbedClient(),
            self.settings,
        )

        result = pipeline.ingest_path(path)
        self.assertEqual(result.status, "ingested")
        text = " ".join(text for _, text in self.store.all_texts())
        self.assertIn("Guide", text)
        self.assertIn("Another paragraph", text)

    @unittest.skipIf(Document is None, "python-docx is not installed")
    def test_docx_file_ingestion(self):
        path = self.root / "report.docx"
        doc = Document()
        doc.add_heading("Report", level=1)
        doc.add_paragraph("DOCX paragraph one.")
        doc.add_paragraph("DOCX paragraph two.")
        doc.save(path)

        result = IngestionPipeline(
            self.store,
            MockEmbedClient(),
            self.settings,
        ).ingest_path(path)

        self.assertEqual(result.status, "ingested")
        text = " ".join(text for _, text in self.store.all_texts())
        self.assertIn("Report", text)
        self.assertIn("DOCX paragraph", text)
        chunks = list(self.store.get_chunks(
            [row_id for row_id, _ in self.store.all_texts()].copy()
        ).values())
        self.assertTrue(all(chunk.page is None for chunk in chunks))

    def test_pdf_loader_segments_keep_page_metadata(self):
        class FakePage:
            def __init__(self, text):
                self.text = text

            def extract_text(self):
                return self.text

        class FakePdfReader:
            pages = [
                FakePage("PDF page one."),
                FakePage("PDF page two."),
            ]

            def __init__(self, path):
                self.path = path

        path = self.root / "report.pdf"
        path.write_bytes(b"%PDF-1.4\nmock\n%%EOF")

        with patch("pypdf.PdfReader", FakePdfReader):
            segments = load_file(path)

        self.assertEqual(
            [(segment.text, segment.page) for segment in segments],
            [("PDF page one.", 1), ("PDF page two.", 2)],
        )

        pipeline = IngestionPipeline(
            self.store,
            MockEmbedClient(),
            self.settings,
        )
        with patch(
            "rag.pipeline.load_file",
            return_value=[
                Segment("PDF page one.", page=1),
                Segment("PDF page two.", page=2),
            ],
        ):
            result = pipeline.ingest_path(path)
        self.assertEqual(result.status, "ingested")
        chunks = list(self.store.get_chunks(
            [row_id for row_id, _ in self.store.all_texts()]
        ).values())
        self.assertTrue(any(chunk.page == 1 for chunk in chunks))
        self.assertTrue(any(chunk.page == 2 for chunk in chunks))

    def test_selected_fixed_strategy_is_used(self):
        path = self.root / "fixed.txt"
        path.write_text("abcdefghijklmnopqrstuvwxyz", encoding="utf-8")
        fixed_settings = replace(
            self.settings,
            chunking_strategy="fixed",
            max_chunk_chars=10,
            overlap_sentences=1,
        )
        pipeline = IngestionPipeline(
            self.store,
            MockEmbedClient(),
            fixed_settings,
        )

        with patch(
            "rag.pipeline.create_chunker",
            wraps=__import__("rag.chunking", fromlist=["create_chunker"]).create_chunker,
        ) as factory:
            result = pipeline.ingest_path(path)

        self.assertEqual(result.status, "ingested")
        self.assertEqual(factory.call_args.args[0], "fixed")
        chunks = [text for _, text in self.store.all_texts()]
        self.assertTrue(all(len(chunk) <= 10 for chunk in chunks))

    def test_empty_document_is_not_stored(self):
        path = self.root / "empty.txt"
        path.write_text(" \n\t ", encoding="utf-8")
        client = MockEmbedClient()

        result = IngestionPipeline(
            self.store,
            client,
            self.settings,
        ).ingest_path(path)

        self.assertEqual(result.status, "empty")
        self.assertEqual(self.store.stats()["documents"], 0)
        self.assertEqual(client.calls, [])

    def test_unsupported_file_type_is_rejected_safely(self):
        path = self.root / "data.csv"
        path.write_text("a,b\n1,2\n", encoding="utf-8")

        with self.assertRaisesRegex(IngestionPhaseError, "Document loading failed"):
            IngestionPipeline(
                self.store,
                MockEmbedClient(),
                self.settings,
            ).ingest_path(path)
        self.assertEqual(self.store.stats()["documents"], 0)

    def test_duplicate_ingestion_creates_one_record(self):
        path = self.root / "duplicate.txt"
        path.write_text("Duplicate document content.", encoding="utf-8")
        pipeline = IngestionPipeline(
            self.store,
            MockEmbedClient(),
            self.settings,
        )

        first = pipeline.ingest_path(path)
        second = pipeline.ingest_path(path)

        self.assertEqual(first.status, "ingested")
        self.assertEqual(second.status, "skipped")
        self.assertEqual(self.store.stats()["documents"], 1)
        self.assertEqual(self.store.stats()["chunks"], first.n_chunks)

    def test_force_reingestion_replaces_existing_document(self):
        path = self.root / "forced.txt"
        path.write_text("Original content.", encoding="utf-8")
        pipeline = IngestionPipeline(
            self.store,
            MockEmbedClient(),
            self.settings,
        )

        pipeline.ingest_path(path)
        result = pipeline.ingest_path(path, force=True)

        self.assertEqual(result.status, "ingested")
        self.assertEqual(self.store.stats()["documents"], 1)
        document = self.store.get_document("forced.txt")
        self.assertEqual(document["n_chunks"], result.n_chunks)

    def test_embedding_failure_preserves_existing_document(self):
        path = self.root / "existing.txt"
        path.write_text("Existing document content.", encoding="utf-8")
        pipeline = IngestionPipeline(
            self.store,
            MockEmbedClient(),
            self.settings,
        )
        pipeline.ingest_path(path)

        failing_client = MockEmbedClient(fail=True)
        failing_pipeline = IngestionPipeline(
            self.store,
            failing_client,
            self.settings,
        )
        with self.assertRaisesRegex(RuntimeError, "Embedding failed.*existing.txt"):
            failing_pipeline.ingest_path(path, force=True)

        self.assertEqual(self.store.stats()["documents"], 1)
        self.assertEqual(self.store.stats()["chunks"], 1)
        self.assertIsNotNone(self.store.get_document("existing.txt"))

    def test_storage_failure_preserves_existing_document(self):
        path = self.root / "stored.txt"
        path.write_text("Stored document content.", encoding="utf-8")
        pipeline = IngestionPipeline(
            self.store,
            MockEmbedClient(),
            self.settings,
        )
        pipeline.ingest_path(path)

        with patch.object(
            self.store,
            "add_document",
            side_effect=RuntimeError("mock storage failure"),
        ):
            with self.assertRaisesRegex(RuntimeError, "Failed to store document"):
                IngestionPipeline(
                    self.store,
                    MockEmbedClient(),
                    self.settings,
                ).ingest_path(path, force=True)

        self.assertEqual(self.store.stats()["documents"], 1)
        self.assertIsNotNone(self.store.get_document("stored.txt"))


if __name__ == "__main__":
    unittest.main()
