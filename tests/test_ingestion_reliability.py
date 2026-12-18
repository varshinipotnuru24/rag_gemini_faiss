import os
import tempfile
import unittest
import io
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from rag.config import ConfigurationError, Settings
from rag.gemini_client import GeminiClientError
from rag.loaders import MAX_EXTRACTED_TEXT_BYTES, load_file
from rag.pipeline import IngestionPhaseError, IngestionPipeline


class ConfigurationReliabilityTests(unittest.TestCase):
    def test_invalid_integer_environment_is_controlled(self):
        with patch.dict(os.environ, {"EMBED_DIM": "many"}, clear=True):
            with self.assertRaisesRegex(
                ConfigurationError,
                "EMBED_DIM must be an integer",
            ):
                Settings.from_env()

    def test_invalid_float_environment_is_controlled(self):
        with patch.dict(os.environ, {"ALPHA": "not-a-number"}, clear=True):
            with self.assertRaisesRegex(
                ConfigurationError,
                "ALPHA must be a number",
            ):
                Settings.from_env()

    def test_nan_and_infinity_are_rejected(self):
        for name in ("ALPHA", "BREAKPOINT_PERCENTILE", "EMBED_MIN_INTERVAL"):
            for value in ("nan", "inf", "-inf"):
                with self.subTest(name=name, value=value):
                    with patch.dict(os.environ, {name: value}, clear=True):
                        with self.assertRaises(ConfigurationError):
                            Settings.from_env()

    def test_invalid_dimensions_retries_and_ranges_are_rejected(self):
        invalid = (
            ("EMBED_DIM", "0"),
            ("EMBED_BATCH_SIZE", "-1"),
            ("MAX_RETRIES", "0"),
            ("MIN_CHUNK_CHARS", "0"),
            ("MAX_CHUNK_CHARS", "-1"),
            ("OVERLAP_SENTENCES", "-1"),
            ("BREAKPOINT_PERCENTILE", "101"),
            ("ALPHA", "1.5"),
            ("TOP_K", "0"),
        )
        for name, value in invalid:
            with self.subTest(name=name):
                with patch.dict(os.environ, {name: value}, clear=True):
                    with self.assertRaises(ConfigurationError):
                        Settings.from_env()

    def test_unsupported_chunking_strategy_is_rejected(self):
        with patch.dict(
            os.environ,
            {"CHUNKING_STRATEGY": "unsupported"},
            clear=True,
        ):
            with self.assertRaisesRegex(
                ConfigurationError,
                "CHUNKING_STRATEGY",
            ):
                Settings.from_env()

    def test_configuration_errors_do_not_include_secret_values(self):
        secret = "SECRET_VALUE_123"
        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": secret, "EMBED_DIM": "invalid"},
            clear=True,
        ):
            with self.assertRaises(ConfigurationError) as caught:
                Settings.from_env()
        self.assertNotIn(secret, str(caught.exception))


class TextLoaderReliabilityTests(unittest.TestCase):
    def test_invalid_utf8_is_reported_clearly(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.txt"
            path.write_bytes(b"\xff\xfeinvalid")

            with self.assertRaisesRegex(ValueError, "UTF-8"):
                load_file(path)

    def test_extracted_text_limit_is_enforced(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "large.txt"
            path.write_text(
                "A" * (MAX_EXTRACTED_TEXT_BYTES + 1),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "too large"):
                load_file(path)


class IngestionPhaseReliabilityTests(unittest.TestCase):
    def make_store(self, existing=None):
        store = Mock()
        store.get_document.return_value = existing
        store.add_document.return_value = 1
        return store

    def make_pipeline(self, store, client=None):
        settings = Settings(
            api_key="test",
            gemini_data_processing_acknowledged=True,
            embed_dim=4,
            chunking_strategy="recursive",
            min_chunk_chars=5,
            max_chunk_chars=30,
            overlap_sentences=1,
        )
        if client is None:
            client = Mock()
            client.embed.return_value = __import__("numpy").ones(
                (1, 4),
                dtype="float32",
            )
        return IngestionPipeline(store, client, settings)

    def test_file_hashing_failure_is_phase_tagged(self):
        store = self.make_store()
        pipeline = self.make_pipeline(store)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "document.txt"
            path.write_text("text", encoding="utf-8")
            with patch(
                "rag.pipeline.sha256_file",
                side_effect=OSError("secret /tmp/internal"),
            ):
                with self.assertRaises(IngestionPhaseError) as caught:
                    pipeline.ingest_path(path)

        self.assertEqual(caught.exception.phase, "file validation and hashing")
        self.assertNotIn("/tmp/", str(caught.exception))

    def test_loading_failure_is_phase_tagged(self):
        store = self.make_store()
        pipeline = self.make_pipeline(store)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "document.txt"
            path.write_text("text", encoding="utf-8")
            with patch(
                "rag.pipeline.load_file",
                side_effect=RuntimeError("secret document text"),
            ):
                with self.assertRaises(IngestionPhaseError) as caught:
                    pipeline.ingest_path(path)

        self.assertEqual(
            caught.exception.phase,
            "document loading and text extraction",
        )
        self.assertNotIn("document text", str(caught.exception))

    def test_chunking_failure_is_phase_tagged(self):
        store = self.make_store()
        client = Mock()
        pipeline = self.make_pipeline(store, client)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "document.txt"
            path.write_text("text", encoding="utf-8")
            with patch(
                "rag.pipeline.load_file",
                return_value=[
                    __import__("rag.loaders", fromlist=["Segment"]).Segment(
                        "text"
                    )
                ],
            ), patch(
                "rag.pipeline.create_chunker",
                side_effect=RuntimeError("chunker internal"),
            ):
                with self.assertRaises(IngestionPhaseError) as caught:
                    pipeline.ingest_path(path)

        self.assertIn("chunker configuration", caught.exception.phase)

    def test_embedding_failure_is_phase_tagged(self):
        store = self.make_store()
        client = Mock()
        client.embed.side_effect = RuntimeError("secret API payload")
        pipeline = self.make_pipeline(store, client)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "document.txt"
            path.write_text("text", encoding="utf-8")
            with self.assertRaises(IngestionPhaseError) as caught:
                pipeline.ingest_path(path)

        self.assertEqual(caught.exception.phase, "embedding generation")
        self.assertNotIn("secret", str(caught.exception))

    def test_storage_failure_is_phase_tagged_and_preserves_existing(self):
        existing = {"sha256": "old", "n_chunks": 1}
        store = self.make_store(existing)
        client = Mock()
        import numpy as np
        client.embed.return_value = np.ones((1, 4), dtype=np.float32)
        store.add_document.side_effect = RuntimeError("database internal")
        pipeline = self.make_pipeline(store, client)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "document.txt"
            path.write_text("new text", encoding="utf-8")
            with self.assertRaises(IngestionPhaseError) as caught:
                pipeline.ingest_path(path, force=True)

        self.assertEqual(caught.exception.phase, "vector-store insertion")
        store.add_document.assert_called_once()
        self.assertNotIn("database", str(caught.exception))

    def test_retryable_gemini_errors_keep_retryable_classification(self):
        store = self.make_store()
        client = Mock()
        for message in (
            "Gemini network unavailable.",
            "Gemini request timed out.",
            "Gemini rate limit reached.",
            "Gemini service temporarily unavailable.",
        ):
            with self.subTest(message=message):
                client.embed.side_effect = GeminiClientError(message)
                pipeline = self.make_pipeline(store, client)
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "document.txt"
                    path.write_text("text", encoding="utf-8")
                    with self.assertRaises(IngestionPhaseError) as caught:
                        pipeline.ingest_path(path)
                self.assertTrue(caught.exception.retryable)

    def test_permanent_gemini_errors_are_not_retryable(self):
        store = self.make_store()
        client = Mock()
        for message in (
            "Gemini authentication failed.",
            "Gemini invalid request.",
        ):
            with self.subTest(message=message):
                client.embed.side_effect = GeminiClientError(message)
                pipeline = self.make_pipeline(store, client)
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "document.txt"
                    path.write_text("text", encoding="utf-8")
                    with self.assertRaises(IngestionPhaseError) as caught:
                        pipeline.ingest_path(path)
                self.assertFalse(caught.exception.retryable)


class IngestCLIResourceTests(unittest.TestCase):
    def run_main(self, argv):
        import ingest
        output = io.StringIO()
        with redirect_stdout(output):
            status = ingest.main(argv)
        return status, output.getvalue()

    def test_store_closes_after_list_success_and_failure(self):
        import ingest
        store = Mock()
        store.list_documents.return_value = []
        store.stats.return_value = {"documents": 0, "chunks": 0}

        with patch.object(
            ingest.Settings,
            "from_env",
            return_value=Settings(
                gemini_data_processing_acknowledged=True
            ),
        ), patch(
            "ingest.VectorStore",
            return_value=store,
        ):
            status, _ = self.run_main(["--list"])
        self.assertEqual(status, 0)
        store.close.assert_called_once()

        store.reset_mock()
        store.list_documents.side_effect = RuntimeError("secret=/tmp/db")
        with patch.object(
            ingest.Settings,
            "from_env",
            return_value=Settings(
                gemini_data_processing_acknowledged=True
            ),
        ), patch(
            "ingest.VectorStore",
            return_value=store,
        ):
            status, output = self.run_main(["--list"])
        self.assertEqual(status, 1)
        store.close.assert_called_once()
        self.assertNotIn("/tmp/", output)

    def test_store_closes_after_delete_success_and_failure(self):
        import ingest
        store = Mock()

        store.delete_document.return_value = True
        with patch.object(
            ingest.Settings,
            "from_env",
            return_value=Settings(
                gemini_data_processing_acknowledged=True
            ),
        ), patch(
            "ingest.VectorStore",
            return_value=store,
        ):
            status, _ = self.run_main(["--delete", "safe.txt"])
        self.assertEqual(status, 0)
        store.close.assert_called_once()

        store.reset_mock()
        store.delete_document.side_effect = RuntimeError(
            "secret=/tmp/chunks.db"
        )
        with patch.object(
            ingest.Settings,
            "from_env",
            return_value=Settings(
                gemini_data_processing_acknowledged=True
            ),
        ), patch(
            "ingest.VectorStore",
            return_value=store,
        ):
            status, output = self.run_main(["--delete", "safe.txt"])
        self.assertEqual(status, 1)
        store.close.assert_called_once()
        self.assertNotIn("/tmp/", output)

    def test_store_closes_when_statistics_fail(self):
        import ingest
        store = Mock()
        store.list_documents.return_value = []
        store.stats.side_effect = RuntimeError("secret=/tmp/chunks.db")

        with patch.object(
            ingest.Settings,
            "from_env",
            return_value=Settings(
                gemini_data_processing_acknowledged=True
            ),
        ), patch(
            "ingest.VectorStore",
            return_value=store,
        ):
            status, output = self.run_main(["--list"])

        self.assertEqual(status, 1)
        store.close.assert_called_once()
        self.assertNotIn("/tmp/", output)


if __name__ == "__main__":
    unittest.main()
