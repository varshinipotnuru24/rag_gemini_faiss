import logging
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from rag.config import Settings
from rag.gemini_client import GeminiClient, GeminiClientError


class GeminiPrivacyTests(unittest.TestCase):
    def test_missing_api_key_is_rejected_without_secret(self):
        settings = replace(
            Settings(),
            api_key="",
            gemini_data_processing_acknowledged=True,
        )
        with self.assertRaisesRegex(ValueError, "GEMINI_API_KEY is missing"):
            GeminiClient(settings)

    def test_placeholder_api_key_is_rejected(self):
        settings = replace(
            Settings(),
            api_key="your_api_key_here",
            gemini_data_processing_acknowledged=True,
        )
        with self.assertRaisesRegex(ValueError, "GEMINI_API_KEY"):
            GeminiClient(settings)

    def test_invalid_api_key_does_not_appear_in_error(self):
        secret = "test-secret-INVALID-123"
        settings = replace(
            Settings(),
            api_key=secret,
            gemini_data_processing_acknowledged=True,
        )
        with patch(
            "rag.gemini_client.genai.Client",
            side_effect=RuntimeError(f"invalid credential: {secret}"),
        ):
            with self.assertRaisesRegex(
                GeminiClientError,
                "initialization failed",
            ) as caught:
                GeminiClient(settings)

        self.assertNotIn(secret, str(caught.exception))

    def test_client_repr_does_not_expose_api_key(self):
        secret = "test-secret-repr-123"
        settings = replace(
            Settings(),
            api_key=secret,
            gemini_data_processing_acknowledged=True,
        )
        rendered = repr(settings)
        self.assertNotIn(secret, rendered)
        self.assertNotIn("api_key=", rendered)

    def test_network_error_is_safe_and_logged_without_payload(self):
        secret = "test-secret-network-123"
        settings = replace(
            Settings(),
            api_key=secret,
            max_retries=1,
            gemini_data_processing_acknowledged=True,
        )

        with patch("rag.gemini_client.genai.Client") as client_factory:
            client_instance = client_factory.return_value
            client_instance.models.embed_content.side_effect = ConnectionError(
                f"network payload included {secret}"
            )
            client = GeminiClient(settings)
            with self.assertLogs("rag.gemini_client", level="WARNING") as captured:
                with self.assertRaisesRegex(
                    GeminiClientError,
                    "timed out|network",
                ) as caught:
                    client.embed(["document text"], "RETRIEVAL_DOCUMENT")

        rendered = str(caught.exception)
        self.assertNotIn(secret, rendered)
        self.assertNotIn("document text", rendered)
        self.assertNotIn(secret, "\n".join(captured.output))

    def test_timeout_error_is_sanitized(self):
        settings = replace(
            Settings(),
            api_key="test-secret-timeout",
            max_retries=1,
            gemini_data_processing_acknowledged=True,
        )
        with patch("rag.gemini_client.genai.Client") as client_factory:
            client_instance = client_factory.return_value
            client_instance.models.generate_content.side_effect = TimeoutError(
                "timeout payload"
            )
            client = GeminiClient(settings)
            with self.assertRaisesRegex(
                GeminiClientError,
                "timed out",
            ) as caught:
                client.generate("user question")

        self.assertNotIn("timeout payload", str(caught.exception))

    def test_authentication_rate_limit_and_service_errors_are_mapped(self):
        settings = replace(
            Settings(),
            api_key="test-secret-status",
            max_retries=1,
            gemini_data_processing_acknowledged=True,
        )

        class MockAPIError(Exception):
            def __init__(self, code):
                super().__init__(f"payload secret test-secret-status code {code}")
                self.code = code

        client = object.__new__(GeminiClient)
        client.s = settings
        for code, expected in (
            (401, "authentication"),
            (403, "authentication"),
            (429, "rate limit"),
            (408, "timed out"),
            (503, "temporarily unavailable"),
        ):
            with self.subTest(code=code):
                error = client._safe_api_error(MockAPIError(code))
                self.assertIn(expected, str(error))
                self.assertNotIn("test-secret-status", str(error))

    def test_app_contains_external_privacy_notice(self):
        app_path = Path(__file__).resolve().parent.parent / "app.py"
        source = app_path.read_text(encoding="utf-8")
        self.assertIn("Privacy:", source)
        self.assertIn("document text", source.lower())
        self.assertIn("Google", source)

    def test_app_does_not_cache_api_key_as_cache_resource_argument(self):
        app_path = Path(__file__).resolve().parent.parent / "app.py"
        source = app_path.read_text(encoding="utf-8")
        get_client = source[
            source.find("def get_client"):
            source.find("# ---------------------------------------------------------------------------", source.find("def get_client"))
        ]
        self.assertIn("api_key", get_client)
        self.assertNotIn("@st.cache_resource", get_client)

    def test_env_example_has_no_real_credentials_and_gitignore_excludes_env(self):
        root = Path(__file__).resolve().parent.parent
        env_example = (root / ".env.example").read_text(encoding="utf-8")
        gitignore = (root / ".gitignore").read_text(encoding="utf-8")

        self.assertIn("GEMINI_API_KEY=your_api_key_here", env_example)
        self.assertNotRegex(env_example, r"AIza[0-9A-Za-z_-]{20,}")
        self.assertIn(".env", gitignore)


if __name__ == "__main__":
    unittest.main()
