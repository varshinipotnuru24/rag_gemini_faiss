import logging
import tempfile
import unittest
from types import SimpleNamespace
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from rag.config import Settings
from rag.gemini_client import GeminiClient, GeminiClientError
import numpy as np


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
            with self.assertRaisesRegex(
                GeminiClientError,
                "timed out|network",
            ) as caught:
                client.embed(["document text"], "RETRIEVAL_DOCUMENT")

        rendered = str(caught.exception)
        self.assertNotIn(secret, rendered)
        self.assertNotIn("document text", rendered)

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

    def _client(self, max_retries=3, dim=4):
        settings = replace(
            Settings(),
            api_key="test-secret",
            embed_dim=dim,
            max_retries=max_retries,
            gemini_data_processing_acknowledged=True,
        )
        with patch("rag.gemini_client.genai.Client"):
            client = GeminiClient(settings)
        return client

    def test_embedding_count_mismatch_is_rejected(self):
        client = self._client(dim=4)
        response = SimpleNamespace(
            embeddings=[SimpleNamespace(values=[1.0] * 4)]
        )
        client.client = SimpleNamespace(
            models=SimpleNamespace(
                embed_content=Mock(return_value=response)
            )
        )

        with self.assertRaisesRegex(
            GeminiClientError,
            "count does not match",
        ):
            client.embed(["one", "two"])

    def test_wrong_embedding_dimension_is_rejected(self):
        client = self._client(dim=4)
        response = SimpleNamespace(
            embeddings=[SimpleNamespace(values=[1.0, 2.0])]
        )
        client.client = SimpleNamespace(
            models=SimpleNamespace(
                embed_content=Mock(return_value=response)
            )
        )

        with self.assertRaisesRegex(GeminiClientError, "wrong dimension"):
            client.embed(["one"])

    def test_non_numeric_embedding_values_are_rejected(self):
        client = self._client(dim=2)
        response = SimpleNamespace(
            embeddings=[
                SimpleNamespace(values=["bad", "value"])
            ]
        )
        client.client = SimpleNamespace(
            models=SimpleNamespace(
                embed_content=Mock(return_value=response)
            )
        )

        with self.assertRaisesRegex(GeminiClientError, "non-numeric"):
            client.embed(["one"])

    def test_nan_and_infinite_embeddings_are_rejected(self):
        client = self._client(dim=2)
        for values in ([np.nan, 1.0], [np.inf, 1.0]):
            with self.subTest(values=values):
                response = SimpleNamespace(
                    embeddings=[SimpleNamespace(values=values)]
                )
                client.client = SimpleNamespace(
                    models=SimpleNamespace(
                        embed_content=Mock(return_value=response)
                    )
                )
                with self.assertRaisesRegex(
                    GeminiClientError,
                    "non-finite",
                ):
                    client.embed(["one"])

    def test_missing_and_empty_embeddings_are_rejected(self):
        client = self._client(dim=2)

        missing = SimpleNamespace(embeddings=None)
        client.client = SimpleNamespace(
            models=SimpleNamespace(
                embed_content=Mock(return_value=missing)
            )
        )
        with self.assertRaisesRegex(GeminiClientError, "missing"):
            client.embed(["one"])

        empty = SimpleNamespace(
            embeddings=[SimpleNamespace(values=[])]
        )
        client.client = SimpleNamespace(
            models=SimpleNamespace(
                embed_content=Mock(return_value=empty)
            )
        )
        with self.assertRaisesRegex(GeminiClientError, "empty"):
            client.embed(["one"])

    def test_successful_embeddings_preserve_input_order(self):
        client = self._client(dim=2)
        response = SimpleNamespace(
            embeddings=[
                SimpleNamespace(values=[1.0, 0.0]),
                SimpleNamespace(values=[0.0, 1.0]),
            ]
        )
        client.client = SimpleNamespace(
            models=SimpleNamespace(
                embed_content=Mock(return_value=response)
            )
        )

        result = client.embed(["first", "second"])
        np.testing.assert_array_equal(
            result,
            np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        )

    def test_successful_retry_after_timeout(self):
        client = self._client(max_retries=3)
        response = SimpleNamespace(
            embeddings=[SimpleNamespace(values=[1.0, 0.0, 0.0, 0.0])]
        )
        mock = Mock(
            side_effect=[TimeoutError("timeout"), response]
        )
        client.client = SimpleNamespace(
            models=SimpleNamespace(embed_content=mock)
        )

        with patch("rag.gemini_client.time.sleep"), patch(
            "rag.gemini_client.random.uniform",
            return_value=1.0,
        ):
            result = client.embed(["text"])

        self.assertEqual(result.shape, (1, 4))
        self.assertEqual(mock.call_count, 2)

    def test_successful_retry_after_network_error(self):
        client = self._client(max_retries=3)
        response = SimpleNamespace(
            embeddings=[SimpleNamespace(values=[1.0, 0.0, 0.0, 0.0])]
        )
        mock = Mock(
            side_effect=[ConnectionError("network"), response]
        )
        client.client = SimpleNamespace(
            models=SimpleNamespace(embed_content=mock)
        )

        with patch("rag.gemini_client.time.sleep"):
            result = client.embed(["text"])

        self.assertEqual(result.shape, (1, 4))
        self.assertEqual(mock.call_count, 2)

    def test_rate_limit_retries_then_succeeds(self):
        client = self._client(max_retries=3)

        class MockAPIError(Exception):
            code = 429

        response = SimpleNamespace(
            embeddings=[SimpleNamespace(values=[1.0, 0.0, 0.0, 0.0])]
        )
        mock = Mock(
            side_effect=[MockAPIError("secret payload"), response]
        )
        client.client = SimpleNamespace(
            models=SimpleNamespace(embed_content=mock)
        )

        with patch("rag.gemini_client.time.sleep"):
            result = client.embed(["text"])

        self.assertEqual(result.shape, (1, 4))
        self.assertEqual(mock.call_count, 2)

    def test_permanent_authentication_failure_is_not_retried(self):
        client = self._client(max_retries=5)

        class MockAPIError(Exception):
            code = 401

        mock = Mock(
            side_effect=MockAPIError("secret-key payload")
        )
        client.client = SimpleNamespace(
            models=SimpleNamespace(embed_content=mock)
        )

        with patch("rag.gemini_client.time.sleep") as sleep:
            with self.assertRaisesRegex(
                GeminiClientError,
                "authentication",
            ):
                client.embed(["text"])

        self.assertEqual(mock.call_count, 1)
        sleep.assert_not_called()

    def test_retry_exhaustion_respects_max_retries(self):
        client = self._client(max_retries=3)
        mock = Mock(
            side_effect=TimeoutError("secret document payload")
        )
        client.client = SimpleNamespace(
            models=SimpleNamespace(embed_content=mock)
        )

        with patch("rag.gemini_client.time.sleep"):
            with self.assertRaisesRegex(
                GeminiClientError,
                "timed out",
            ):
                client.embed(["text"])

        self.assertEqual(mock.call_count, 3)

    def test_retry_logs_do_not_include_sensitive_payload(self):
        client = self._client(max_retries=2)
        secret = "test-secret-document-payload"
        mock = Mock(
            side_effect=[
                ConnectionError(secret),
                SimpleNamespace(
                    embeddings=[
                        SimpleNamespace(values=[1.0, 0.0, 0.0, 0.0])
                    ]
                ),
            ]
        )
        client.client = SimpleNamespace(
            models=SimpleNamespace(embed_content=mock)
        )

        with self.assertLogs("rag.gemini_client", level="WARNING") as captured:
            with patch("rag.gemini_client.time.sleep"):
                client.embed(["document text"])

        logs = "\n".join(captured.output)
        self.assertNotIn(secret, logs)
        self.assertNotIn("document text", logs)

    def test_stream_retry_stops_after_partial_output(self):
        client = self._client(max_retries=5)

        def partial_stream():
            yield SimpleNamespace(text="partial")
            raise ConnectionError("secret network payload")

        stream_mock = Mock(return_value=partial_stream())
        client.client = SimpleNamespace(
            models=SimpleNamespace(
                generate_content_stream=stream_mock
            )
        )

        pieces = []
        with self.assertRaisesRegex(
            GeminiClientError,
            "timed out|network",
        ):
            for piece in client.generate_stream("question"):
                pieces.append(piece)

        self.assertEqual(pieces, ["partial"])
        self.assertEqual(stream_mock.call_count, 1)


if __name__ == "__main__":
    unittest.main()
