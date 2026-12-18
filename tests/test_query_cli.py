import io
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import query
from rag.config import Settings
from rag.gemini_client import GeminiClientError
from rag.store import Chunk
from rag.retrieval import Hit


class QueryCLIReliabilityTests(unittest.TestCase):
    def setUp(self):
        self.settings = replace(
            Settings(),
            api_key="test-api-key",
            data_dir=Path("unused"),
            gemini_data_processing_acknowledged=False,
        )

    def make_hit(self):
        chunk = Chunk(
            id=1,
            doc_id=1,
            doc_name="safe.txt",
            chunk_idx=0,
            page=2,
            text="Safe retrieved text.",
        )
        return Hit(chunk=chunk, score=0.75)

    def run_main(self, argv):
        output = io.StringIO()
        with redirect_stdout(output):
            status = query.main(argv)
        return status, output.getvalue()

    def test_missing_acknowledgement_is_confirmed_and_declined(self):
        with patch.object(
            query.Settings,
            "from_env",
            return_value=self.settings,
        ), patch(
            "query.confirm_gemini_processing_cli",
            return_value=False,
        ) as confirm, patch(
            "query.VectorStore",
        ) as store_class:
            status, output = self.run_main(
                ["question", "--retrieve-only", "--alpha", "1"]
            )

        self.assertEqual(status, 2)
        confirm.assert_called_once_with()
        store_class.assert_not_called()
        self.assertIn("acknowledgement", output.lower())

    def test_explicit_acknowledgement_is_accepted(self):
        store = Mock()
        rag = Mock()
        rag.retrieve.return_value = [self.make_hit()]

        with patch.object(
            query.Settings,
            "from_env",
            return_value=self.settings,
        ), patch(
            "query.confirm_gemini_processing_cli",
        ) as confirm, patch(
            "query.VectorStore",
            return_value=store,
        ), patch(
            "query.GeminiClient",
        ) as client_class, patch(
            "query.RAGPipeline",
            return_value=rag,
        ):
            status, output = self.run_main(
                [
                    "question",
                    "--retrieve-only",
                    "--alpha",
                    "1",
                    "--acknowledge-gemini",
                ]
            )

        self.assertEqual(status, 0)
        confirm.assert_not_called()
        client_class.assert_called_once()
        rag.retrieve.assert_called_once()
        store.close.assert_called_once()
        self.assertIn("--- Sources ---", output)

    def test_retrieval_only_bm25_does_not_require_gemini(self):
        store = Mock()
        rag = Mock()
        rag.retrieve.return_value = [self.make_hit()]

        with patch.object(
            query.Settings,
            "from_env",
            return_value=self.settings,
        ), patch(
            "query.confirm_gemini_processing_cli",
        ) as confirm, patch(
            "query.VectorStore",
            return_value=store,
        ), patch(
            "query.GeminiClient",
        ) as client_class, patch(
            "query.RAGPipeline",
            return_value=rag,
        ):
            status, _ = self.run_main(
                ["question", "--retrieve-only", "--alpha", "0"]
            )

        self.assertEqual(status, 0)
        confirm.assert_not_called()
        client_class.assert_not_called()
        store.close.assert_called_once()

    def test_retrieval_failure_returns_error_and_closes_store(self):
        store = Mock()
        rag = Mock()
        rag.retrieve.side_effect = RuntimeError(
            "secret=/tmp/internal.db document=private"
        )

        with patch.object(
            query.Settings,
            "from_env",
            return_value=self.settings,
        ), patch(
            "query.VectorStore",
            return_value=store,
        ), patch(
            "query.GeminiClient",
        ), patch(
            "query.RAGPipeline",
            return_value=rag,
        ), patch(
            "query.confirm_gemini_processing_cli",
            return_value=True,
        ):
            status, output = self.run_main(
                ["question", "--retrieve-only", "--alpha", "0"]
            )

        self.assertEqual(status, 1)
        store.close.assert_called_once()
        self.assertNotIn("/tmp/", output)
        self.assertNotIn("private", output)

    def test_retrieval_gemini_failure_is_sanitized(self):
        store = Mock()
        rag = Mock()
        rag.retrieve.side_effect = GeminiClientError(
            "Gemini rate limit reached. Please retry later."
        )

        with patch.object(
            query.Settings,
            "from_env",
            return_value=self.settings,
        ), patch(
            "query.VectorStore",
            return_value=store,
        ), patch(
            "query.GeminiClient",
        ), patch(
            "query.RAGPipeline",
            return_value=rag,
        ), patch(
            "query.confirm_gemini_processing_cli",
            return_value=True,
        ):
            status, output = self.run_main(
                ["question", "--retrieve-only", "--alpha", "1"]
            )

        self.assertEqual(status, 1)
        store.close.assert_called_once()
        self.assertIn("rate limit", output.lower())

    def test_generation_failure_returns_error_and_closes_store(self):
        store = Mock()
        rag = Mock()
        rag.retrieve.return_value = [self.make_hit()]
        rag.stream_answer.side_effect = GeminiClientError(
            "Gemini authentication failed."
        )

        with patch.object(
            query.Settings,
            "from_env",
            return_value=self.settings,
        ), patch(
            "query.VectorStore",
            return_value=store,
        ), patch(
            "query.GeminiClient",
        ), patch(
            "query.RAGPipeline",
            return_value=rag,
        ), patch(
            "query.confirm_gemini_processing_cli",
            return_value=True,
        ):
            status, output = self.run_main(["question"])

        self.assertEqual(status, 1)
        store.close.assert_called_once()
        self.assertIn("authentication", output.lower())

    def test_store_initialization_failure_closes_nothing_and_is_safe(self):
        with patch.object(
            query.Settings,
            "from_env",
            return_value=self.settings,
        ), patch(
            "query.VectorStore",
            side_effect=RuntimeError(
                "database=/tmp/internal/chunks.db secret=hidden"
            ),
        ), patch(
            "query.confirm_gemini_processing_cli",
            return_value=True,
        ):
            status, output = self.run_main(
                ["question", "--retrieve-only", "--alpha", "1"]
            )

        self.assertEqual(status, 1)
        self.assertIn("vector store", output.lower())
        self.assertNotIn("/tmp/", output)
        self.assertNotIn("secret=", output)

    def test_close_is_called_after_success_and_exception(self):
        store = Mock()
        rag = Mock()
        rag.retrieve.return_value = []

        with patch.object(
            query.Settings,
            "from_env",
            return_value=self.settings,
        ), patch(
            "query.VectorStore",
            return_value=store,
        ), patch(
            "query.confirm_gemini_processing_cli",
            return_value=True,
        ), patch(
            "query.GeminiClient",
        ), patch(
            "query.RAGPipeline",
            return_value=rag,
        ):
            status, _ = self.run_main(
                ["question", "--retrieve-only", "--alpha", "1"]
            )
        self.assertEqual(status, 0)
        store.close.assert_called_once()

        store.reset_mock()
        rag.retrieve.side_effect = RuntimeError("internal failure")
        with patch.object(
            query.Settings,
            "from_env",
            return_value=self.settings,
        ), patch(
            "query.VectorStore",
            return_value=store,
        ), patch(
            "query.confirm_gemini_processing_cli",
            return_value=True,
        ), patch(
            "query.GeminiClient",
        ), patch(
            "query.RAGPipeline",
            return_value=rag,
        ):
            status, _ = self.run_main(
                ["question", "--retrieve-only", "--alpha", "1"]
            )
        self.assertEqual(status, 1)
        store.close.assert_called_once()

    def test_invalid_cli_parameters_are_rejected(self):
        status, output = self.run_main(["question", "--top-k", "0"])
        self.assertEqual(status, 2)
        self.assertIn("top-k", output)

        status, output = self.run_main(["question", "--alpha", "nan"])
        self.assertEqual(status, 2)
        self.assertIn("alpha", output)

        status, output = self.run_main(["question", "--alpha", "-0.1"])
        self.assertEqual(status, 2)
        self.assertIn("alpha", output)

    def test_invalid_query_configuration_is_controlled(self):
        with patch.object(
            query.Settings,
            "from_env",
            side_effect=__import__(
                "rag.config",
                fromlist=["ConfigurationError"],
            ).ConfigurationError("EMBED_DIM must be greater than zero"),
        ):
            status, output = self.run_main(["question"])

        self.assertEqual(status, 2)
        self.assertIn("Configuration error", output)
        self.assertNotIn("traceback", output.lower())


if __name__ == "__main__":
    unittest.main()
