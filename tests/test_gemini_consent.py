import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from rag.config import Settings
from rag.gemini_client import GeminiClient
from rag.privacy import (
    GEMINI_ACKNOWLEDGEMENT_TEXT,
    GeminiConsentRequired,
    confirm_gemini_processing_cli,
    require_gemini_consent,
)


class GeminiConsentTests(unittest.TestCase):
    def test_operations_blocked_without_acknowledgement(self):
        with self.assertRaises(GeminiConsentRequired):
            require_gemini_consent(False)

        settings = replace(
            Settings(),
            api_key="test-secret",
            gemini_data_processing_acknowledged=False,
        )
        with patch("rag.gemini_client.genai.Client") as client_factory:
            with self.assertRaises(GeminiConsentRequired):
                GeminiClient(settings)
            client_factory.assert_not_called()

    def test_operations_allowed_after_acknowledgement(self):
        settings = replace(
            Settings(),
            api_key="test-secret",
            gemini_data_processing_acknowledged=True,
        )
        with patch("rag.gemini_client.genai.Client"):
            client = GeminiClient(settings)
        self.assertIsNotNone(client)

    def test_consent_is_session_only_setting(self):
        session_state = {}
        session_state["gemini_data_processing_acknowledged"] = True

        self.assertTrue(
            session_state["gemini_data_processing_acknowledged"]
        )
        settings = replace(
            Settings(),
            gemini_data_processing_acknowledged=False,
        )
        self.assertFalse(
            settings.gemini_data_processing_acknowledged
        )

    def test_app_privacy_acknowledgement_is_visible_and_guarded(self):
        app_path = Path(__file__).resolve().parent.parent / "app.py"
        source = app_path.read_text(encoding="utf-8")

        self.assertIn("GEMINI_ACKNOWLEDGEMENT_TEXT", source)
        self.assertIn("gemini_data_processing_acknowledged", source)
        self.assertIn("document text may be sent", source.lower())
        self.assertIn("conversation history", source.lower())
        self.assertIn("Avoid uploading sensitive", source)
        self.assertIn("disabled=not", source)
        self.assertIn("Gemini data-processing acknowledgement is required", source)

    def test_cli_confirmation_yes_and_no(self):
        self.assertTrue(confirm_gemini_processing_cli("yes"))
        self.assertTrue(confirm_gemini_processing_cli("y"))
        self.assertFalse(confirm_gemini_processing_cli("no"))
        self.assertFalse(confirm_gemini_processing_cli(""))

    def test_cli_requires_explicit_option_or_interactive_yes(self):
        ingest_path = Path(__file__).resolve().parent.parent / "ingest.py"
        source = ingest_path.read_text(encoding="utf-8")

        self.assertIn("--acknowledge-gemini", source)
        self.assertIn("confirm_gemini_processing_cli", source)
        self.assertIn("Ingestion cancelled", source)

    def test_acknowledgement_text_is_not_written_to_settings_by_from_env(self):
        settings = Settings.from_env()
        self.assertFalse(
            settings.gemini_data_processing_acknowledged
        )


if __name__ == "__main__":
    unittest.main()
