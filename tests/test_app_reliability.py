import sqlite3
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from rag.app_reliability import (
    delete_document_safely,
    generate_safely,
    public_gemini_error,
    public_store_error,
    reload_store_safely,
    retrieve_safely,
)
from rag.config import Settings
from rag.gemini_client import GeminiClient, GeminiClientError
from rag.privacy import GeminiConsentRequired


class StreamlitReliabilityTests(unittest.TestCase):
    def test_missing_api_key_is_controlled(self):
        settings = replace(
            Settings(),
            api_key="",
            gemini_data_processing_acknowledged=True,
        )
        with self.assertRaisesRegex(ValueError, "GEMINI_API_KEY"):
            GeminiClient(settings)

    def test_invalid_api_key_is_controlled_and_not_exposed(self):
        secret = "INVALID_SECRET_VALUE"
        settings = replace(
            Settings(),
            api_key=secret,
            gemini_data_processing_acknowledged=True,
        )
        with patch(
            "rag.gemini_client.genai.Client",
            side_effect=RuntimeError(f"SDK leaked {secret} /tmp/internal"),
        ):
            with self.assertRaises(GeminiClientError) as caught:
                GeminiClient(settings)

        message = public_gemini_error(caught.exception)
        self.assertNotIn(secret, message)
        self.assertNotIn("/tmp/", message)
        self.assertIn("Gemini", message)
        self.assertNotIn(secret, message)

    def test_missing_consent_is_controlled(self):
        settings = replace(
            Settings(),
            api_key="test-key",
            gemini_data_processing_acknowledged=False,
        )
        with patch("rag.gemini_client.genai.Client") as factory:
            with self.assertRaises(GeminiConsentRequired):
                GeminiClient(settings)
            factory.assert_not_called()

        message = public_gemini_error(GeminiConsentRequired())
        self.assertIn("acknowledgement", message)

    def test_gemini_initialization_failure_is_controlled(self):
        error = GeminiClientError(
            "Gemini could not initialize."
        )
        message = public_gemini_error(error)
        self.assertEqual(message, "Gemini could not initialize.")
        self.assertNotIn("/tmp/", message)
        self.assertNotIn("api_key", message)

    def test_sqlite_initialization_failure_is_controlled(self):
        message = public_store_error(
            sqlite3.OperationalError("unable to open chunks.db")
        )
        self.assertIn("storage", message.lower())
        self.assertNotIn("chunks.db", message)

    def test_faiss_permission_and_dimension_failures_are_controlled(self):
        permission_message = public_store_error(
            PermissionError("/tmp/private/faiss.index")
        )
        dimension_message = public_store_error(
            ValueError("Existing EMBED_DIM mismatch")
        )
        self.assertIn("inaccessible", permission_message.lower())
        self.assertIn("incompatible", dimension_message.lower())
        self.assertNotIn("/tmp/", permission_message)
        self.assertNotIn("EMBED_DIM", dimension_message)

    def test_document_deletion_success_failure_and_not_found(self):
        store = Mock()
        store.delete_document.return_value = True
        success, message = delete_document_safely(store, "safe.txt")
        self.assertTrue(success)
        self.assertEqual(message, "Document deleted.")

        store.delete_document.return_value = False
        success, message = delete_document_safely(store, "missing.txt")
        self.assertFalse(success)
        self.assertIn("could not be found", message)

        store.delete_document.side_effect = RuntimeError(
            "secret=/tmp/chunks.db"
        )
        success, message = delete_document_safely(store, "safe.txt")
        self.assertFalse(success)
        self.assertIn("left unchanged", message)
        self.assertNotIn("/tmp/", message)
        self.assertNotIn("secret=", message)

    def test_index_reload_success_and_failure(self):
        store = Mock()
        success, message = reload_store_safely(store)
        self.assertTrue(success)
        store.reload.assert_called_once()

        store.reload.side_effect = RuntimeError(
            "/tmp/private/faiss.index"
        )
        success, message = reload_store_safely(store)
        self.assertFalse(success)
        self.assertIn("preserved", message)
        self.assertNotIn("/tmp/", message)

    def test_chat_retrieval_success_and_failure(self):
        success, value, message = retrieve_safely(
            lambda: ["hit"]
        )
        self.assertTrue(success)
        self.assertEqual(value, ["hit"])

        success, value, message = retrieve_safely(
            lambda: (_ for _ in ()).throw(RuntimeError("database=/tmp/private"))
        )
        self.assertFalse(success)
        self.assertIsNone(value)
        self.assertIn("try again", message)
        self.assertNotIn("/tmp/", message)

    def test_chat_generation_success_and_failure(self):
        success, value, message = generate_safely(
            lambda: iter(["answer"])
        )
        self.assertTrue(success)

        success, value, message = generate_safely(
            lambda: (_ for _ in ()).throw(
                GeminiClientError("Gemini authentication failed.")
            )
        )
        self.assertFalse(success)
        self.assertIsNone(value)
        self.assertIn("authentication", message)
        self.assertNotIn("api_key", message)

    def test_app_delete_and_reload_use_no_duplicate_rerun_or_raw_errors(self):
        app_path = Path(__file__).resolve().parent.parent / "app.py"
        source = app_path.read_text(encoding="utf-8")
        reliability_path = (
            Path(__file__).resolve().parent.parent
            / "rag"
            / "app_reliability.py"
        )
        reliability_source = reliability_path.read_text(encoding="utf-8")

        self.assertNotIn("st.rerun()()", source)
        self.assertIn("delete_document_safely", source)
        self.assertIn("reload_store_safely", source)
        self.assertIn("Gemini data-processing acknowledgement", source)
        self.assertIn(
            "Existing indexed data was left unchanged",
            reliability_source,
        )

    def test_app_error_paths_do_not_render_raw_sdk_text(self):
        app_path = Path(__file__).resolve().parent.parent / "app.py"
        source = app_path.read_text(encoding="utf-8")

        self.assertNotIn("st.error(str(e))", source)
        self.assertNotIn("f\"Request failed: {e}\"", source)
        self.assertIn("public_store_error", source)
        self.assertIn("public_gemini_error", source)


if __name__ == "__main__":
    unittest.main()
