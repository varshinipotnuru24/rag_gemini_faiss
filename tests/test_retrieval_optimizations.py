import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from rank_bm25 import BM25Okapi

from rag.config import Settings
from rag.retrieval import HybridRetriever, tokenize
from rag.store import VectorStore


class RetrievalOptimizationTests(unittest.TestCase):
    def _make_retriever(self, rows, client=None):
        store = Mock()
        store.signature.return_value = (len(rows), rows[-1][0] if rows else 0)
        store.all_texts.return_value = rows
        store.stats.return_value = {"vectors": 0}
        settings = replace(Settings(), top_k=5, alpha=0.5, fusion="rrf")
        return HybridRetriever(store, client or Mock(), settings)

    def test_sparse_oov_query_skips_scoring(self):
        rows = [
            (1, "alpha beta"),
            (2, "beta gamma"),
            (3, "gamma delta"),
        ]
        retriever = self._make_retriever(rows)
        retriever._ensure_bm25()

        with patch.object(
            retriever._bm25,
            "get_scores",
            wraps=retriever._bm25.get_scores,
        ) as spy:
            self.assertEqual(retriever._sparse("unknown missing", 5), [])
            spy.assert_not_called()

    def test_sparse_filters_oov_deduplicates_tokens_and_preserves_scores(self):
        rows = [
            (10, "alpha beta"),
            (20, "alpha alpha gamma"),
            (30, "beta gamma delta"),
            (40, "epsilon zeta"),
        ]
        retriever = self._make_retriever(rows)
        retriever._ensure_bm25()
        baseline = BM25Okapi([tokenize(t) or ["_"] for _, t in rows])

        # Unique in-vocab tokens with OOV mixed in preserve order.
        seen_calls: list[list[str]] = []
        orig_get_scores = retriever._bm25.get_scores

        def recording_get_scores(tokens):
            seen_calls.append(list(tokens))
            return orig_get_scores(tokens)

        with patch.object(retriever._bm25, "get_scores", side_effect=recording_get_scores):
            hits = retriever._sparse("oov gamma oov alpha beta", 10)
        self.assertEqual(seen_calls, [["gamma", "alpha", "beta"]])

        expected_scores = baseline.get_scores(["gamma", "alpha", "beta"])
        expected = sorted(
            [(rows[i][0], float(expected_scores[i])) for i in range(len(rows)) if expected_scores[i] > 0],
            key=lambda item: item[1],
            reverse=True,
        )
        self.assertEqual(len(hits), len(expected))
        for (cid, score), (exp_cid, exp_score) in zip(hits, expected):
            self.assertEqual(cid, exp_cid)
            self.assertAlmostEqual(score, exp_score, places=12)

        # Duplicate tokens are deduplicated per get_scores call while preserving
        # BM25 multiplicity weighting.
        seen_calls.clear()
        query = "oov alpha beta alpha gamma alpha"
        raw_tokens = tokenize(query)
        with patch.object(retriever._bm25, "get_scores", side_effect=recording_get_scores):
            dup_hits = retriever._sparse(query, 10)

        for call_tokens in seen_calls:
            self.assertEqual(len(call_tokens), len(set(call_tokens)))
            self.assertNotIn("oov", call_tokens)
        self.assertEqual(seen_calls, [["alpha"], ["beta", "gamma"]])

        dup_expected_scores = baseline.get_scores(raw_tokens)
        dup_expected = sorted(
            [(rows[i][0], float(dup_expected_scores[i])) for i in range(len(rows)) if dup_expected_scores[i] > 0],
            key=lambda item: item[1],
            reverse=True,
        )
        self.assertEqual([cid for cid, _ in dup_hits], [cid for cid, _ in dup_expected])
        for (_, score), (_, exp_score) in zip(dup_hits, dup_expected):
            self.assertAlmostEqual(score, exp_score, places=12)

    def test_sparse_excludes_zero_and_negative_scores(self):
        rows = [(1, "alpha"), (2, "beta"), (3, "gamma")]
        retriever = self._make_retriever(rows)
        retriever._ensure_bm25()

        with patch.object(
            retriever._bm25,
            "get_scores",
            return_value=np.array([0.0, -1.5, 0.0], dtype=np.float64),
        ):
            self.assertEqual(retriever._sparse("alpha", 5), [])

        with patch.object(
            retriever._bm25,
            "get_scores",
            return_value=np.array([-2.0, 3.0, 0.0], dtype=np.float64),
        ):
            self.assertEqual(retriever._sparse("alpha", 5), [(2, 3.0)])

    def test_sparse_top_k_uses_argpartition_only_when_needed(self):
        rows = [(i * 10, f"term doc{i}") for i in range(1, 8)]
        retriever = self._make_retriever(rows)
        retriever._ensure_bm25()
        fake_scores = np.array([0.0, 1.2, 4.5, -0.3, 3.1, 2.8, 5.0], dtype=np.float64)

        with (
            patch.object(retriever._bm25, "get_scores", return_value=fake_scores),
            patch("rag.retrieval.np.argpartition", wraps=np.argpartition) as part_spy,
        ):
            top3 = retriever._sparse("term", 3)
            part_spy.assert_called_once()
            self.assertEqual(top3, [(70, 5.0), (30, 4.5), (50, 3.1)])

            part_spy.reset_mock()
            all_pos = retriever._sparse("term", 5)
            part_spy.assert_not_called()
            self.assertEqual(
                all_pos,
                [(70, 5.0), (30, 4.5), (50, 3.1), (60, 2.8), (20, 1.2)],
            )

            self.assertEqual(retriever._sparse("term", 0), [])

    def test_dense_empty_and_nonempty_index_avoids_store_stats(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = VectorStore(Path(tmpdir), dim=2)
            try:
                client = Mock()
                settings = replace(Settings(), top_k=2, alpha=1.0, fusion="rrf")
                retriever = HybridRetriever(store, client, settings)

                with patch.object(store, "stats", wraps=store.stats) as stats_spy:
                    self.assertEqual(retriever._dense("hello", 5), [])
                    stats_spy.assert_not_called()
                    client.embed.assert_not_called()

                    vec = np.array([[1.0, 0.0]], dtype=np.float32)
                    store.add_document(
                        name="doc.txt",
                        sha256="hash-1",
                        pieces=[{"chunk_idx": 0, "page": 1, "text": "hello world"}],
                        embeddings=vec,
                    )
                    client.embed.return_value = vec
                    hits = retriever._dense("hello", 5)
                    stats_spy.assert_not_called()
                    client.embed.assert_called_once_with(["hello"], "RETRIEVAL_QUERY")
                    self.assertEqual(len(hits), 1)
            finally:
                store.close()

            with self.assertRaisesRegex(RuntimeError, "VectorStore is closed"):
                retriever._dense("hello", 5)


if __name__ == "__main__":
    unittest.main()
