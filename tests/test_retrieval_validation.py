import unittest
from dataclasses import replace
from unittest.mock import Mock

import numpy as np

from rag.config import Settings
from rag.retrieval import HybridRetriever


class RetrievalParameterValidationTests(unittest.TestCase):
    def make_retriever(self):
        store = Mock()
        store.stats.return_value = {"vectors": 0}
        settings = replace(
            Settings(),
            top_k=5,
            alpha=0.5,
            fusion="rrf",
            candidate_multiplier=4,
        )
        return HybridRetriever(store, Mock(), settings)

    def test_invalid_top_k_values_are_rejected(self):
        retriever = self.make_retriever()
        for top_k in (True, False, 0, -1, 1.5, "5", None):
            if top_k is None:
                continue
            with self.subTest(top_k=top_k):
                with self.assertRaisesRegex(ValueError, "top_k"):
                    retriever.retrieve("query", top_k=top_k)

    def test_invalid_alpha_values_are_rejected(self):
        retriever = self.make_retriever()
        for alpha in (
            True,
            False,
            "0.5",
            float("nan"),
            float("inf"),
            float("-inf"),
            -0.1,
            1.1,
        ):
            with self.subTest(alpha=alpha):
                with self.assertRaisesRegex(ValueError, "alpha"):
                    retriever.retrieve("query", alpha=alpha)

    def test_invalid_fusion_values_are_rejected(self):
        retriever = self.make_retriever()
        for fusion in (True, 123, "", "unsupported"):
            with self.subTest(fusion=fusion):
                with self.assertRaisesRegex(ValueError, "fusion"):
                    retriever.retrieve("query", fusion=fusion)

    def test_valid_retrieval_parameters_are_preserved(self):
        retriever = self.make_retriever()
        retriever.store.stats.return_value = {"vectors": 0}
        retriever.store.signature.return_value = (0, 0)
        retriever.store.all_texts.return_value = []
        retriever.store.get_chunks.return_value = {}

        result = retriever.retrieve(
            "query",
            top_k=3,
            alpha=0.0,
            fusion="weighted",
        )
        self.assertEqual(result, [])


if __name__ == "__main__":
    unittest.main()
