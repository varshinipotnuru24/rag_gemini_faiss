import unittest
from unittest.mock import Mock

import numpy as np

from rag.chunking import SemanticChunker


class SemanticChunkerTests(unittest.TestCase):
    def test_constructor_validation(self):
        for embed_fn in (None, 123, "embed"):
            with self.subTest(embed_fn=embed_fn):
                with self.assertRaises(TypeError):
                    SemanticChunker(embed_fn)

        invalid_percentiles = (True, "90", np.nan, np.inf, -1, 101)
        for percentile in invalid_percentiles:
            with self.subTest(percentile=percentile):
                with self.assertRaises((TypeError, ValueError)):
                    SemanticChunker(
                        lambda texts: np.ones((len(texts), 2)),
                        breakpoint_percentile=percentile,
                    )

        invalid_parameters = (
            ("buffer_size", True),
            ("buffer_size", -1),
            ("buffer_size", 1.0),
            ("min_chunk_chars", True),
            ("min_chunk_chars", 0),
            ("min_chunk_chars", 3.0),
            ("max_chunk_chars", False),
            ("max_chunk_chars", 0),
            ("max_chunk_chars", 10.5),
            ("overlap_sentences", True),
            ("overlap_sentences", -1),
            ("overlap_sentences", 1.5),
        )
        for name, value in invalid_parameters:
            with self.subTest(parameter=name, value=value):
                with self.assertRaises((TypeError, ValueError)):
                    SemanticChunker(
                        lambda texts: np.ones((len(texts), 2)),
                        **{name: value},
                    )

        with self.assertRaises(ValueError):
            SemanticChunker(
                lambda texts: np.ones((len(texts), 2)),
                min_chunk_chars=100,
                max_chunk_chars=50,
            )

    def test_split_validates_text(self):
        chunker = SemanticChunker(
            lambda texts: np.ones((len(texts), 2)),
            min_chunk_chars=5,
            max_chunk_chars=100,
        )
        with self.assertRaises(TypeError):
            chunker.split(None)
        self.assertEqual(chunker.split(""), [])
        self.assertEqual(chunker.split(" \n\t "), [])

    def test_short_document_does_not_call_embedder(self):
        embed_fn = Mock(
            return_value=np.array([[1.0, 0.0]], dtype=np.float32)
        )
        chunker = SemanticChunker(
            embed_fn,
            min_chunk_chars=5,
            max_chunk_chars=100,
        )

        self.assertEqual(
            chunker.split("One short sentence."),
            ["One short sentence."],
        )
        embed_fn.assert_not_called()

    def test_embedding_is_called_once(self):
        calls = []

        def embed(texts):
            calls.append(list(texts))
            return np.array(
                [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]],
                dtype=np.float32,
            )

        chunker = SemanticChunker(
            embed,
            breakpoint_percentile=90,
            min_chunk_chars=5,
            max_chunk_chars=100,
            overlap_sentences=1,
        )
        chunks = chunker.split(
            "First sentence. Second sentence. Third sentence."
        )

        self.assertEqual(len(calls), 1)
        self.assertEqual(len(calls[0]), 3)
        self.assertTrue(chunks)

    def test_embedding_output_validation(self):
        invalid_outputs = (
            np.ones((2, 2), dtype=np.float32),
            np.ones((3,), dtype=np.float32),
            np.ones((3, 0), dtype=np.float32),
            np.array([["x"] * 2] * 3),
            np.full((3, 2), np.nan, dtype=np.float32),
            np.full((3, 2), np.inf, dtype=np.float32),
            np.ones((3, 2), dtype=np.complex64),
        )

        text = "First. Second. Third."
        for output in invalid_outputs:
            with self.subTest(output_shape=getattr(output, "shape", None)):
                chunker = SemanticChunker(
                    lambda texts, value=output: value,
                    min_chunk_chars=5,
                    max_chunk_chars=100,
                )
                with self.assertRaises((TypeError, ValueError)):
                    chunker.split(text)

    def test_embedding_failure_is_reported_safely(self):
        def embed(texts):
            raise RuntimeError("provider unavailable")

        chunker = SemanticChunker(
            embed,
            min_chunk_chars=5,
            max_chunk_chars=100,
        )
        with self.assertRaisesRegex(RuntimeError, "Embedding function failed"):
            chunker.split("First. Second. Third.")

    def test_zero_norm_embeddings_are_normalized_safely(self):
        embed_fn = Mock(return_value=np.array([
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
        ], dtype=np.float32))
        chunker = SemanticChunker(
            embed_fn,
            min_chunk_chars=5,
            max_chunk_chars=100,
            overlap_sentences=0,
        )

        chunks = chunker.split("First. Second. Third.")
        self.assertTrue(chunks)
        embed_fn.assert_called_once()

    def test_unnormalized_embeddings_are_normalized(self):
        chunker = SemanticChunker(
            lambda texts: np.array([
                [10.0, 0.0],
                [0.0, 10.0],
                [10.0, 0.0],
            ], dtype=np.float32),
            min_chunk_chars=5,
            max_chunk_chars=100,
            overlap_sentences=0,
        )
        chunks = chunker.split("First. Second. Third.")

        self.assertTrue(chunks)
        self.assertTrue(all(len(chunk) <= 100 for chunk in chunks))

    def _assert_chunks_cover_text(self, text, chunks):
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 100)
        joined = " ".join(chunks)
        for sentence in ("Alpha.", "Beta.", "Gamma!", "Delta?"):
            self.assertIn(sentence, joined)

    def test_final_chunks_respect_max_and_overlap(self):
        text = "Alpha. Beta. Gamma! Delta?"
        chunker = SemanticChunker(
            lambda texts: np.array([
                [1.0, 0.0],
                [0.0, 1.0],
                [0.0, 1.0],
                [1.0, 0.0],
            ], dtype=np.float32),
            breakpoint_percentile=50,
            buffer_size=1,
            min_chunk_chars=5,
            max_chunk_chars=100,
            overlap_sentences=1,
        )
        chunks = chunker.split(text)

        self.assertTrue(chunks)
        self.assertTrue(all(len(chunk) <= 100 for chunk in chunks))
        self._assert_chunks_cover_text(text, chunks)

    def test_render_preserves_groups_when_overlap_causes_overflow(self):
        chunker = SemanticChunker(
            lambda texts: np.ones((len(texts), 2), dtype=np.float32),
            max_chunk_chars=12,
            min_chunk_chars=1,
            overlap_sentences=2,
        )
        groups = [
            ["alpha beta"],
            ["gamma delta"],
            ["epsilon zeta"],
        ]

        chunks = chunker._render(groups)
        self.assertTrue(all(len(chunk) <= 12 for chunk in chunks))
        for content in ("alpha beta", "gamma delta", "epsilon zeta"):
            self.assertIn(content, " ".join(chunks))

    def test_render_splits_multiple_oversized_groups_without_loss(self):
        chunker = SemanticChunker(
            lambda texts: np.ones((len(texts), 2), dtype=np.float32),
            max_chunk_chars=8,
            min_chunk_chars=1,
            overlap_sentences=1,
        )
        groups = [
            ["abcdefghijk"],
            ["lmnopqrstuv"],
            ["你好世界🙂"],
        ]

        chunks = chunker._render(groups)
        self.assertTrue(all(len(chunk) <= 8 for chunk in chunks))
        reconstructed = "".join(chunks)
        for content in ("abcdefghijk", "lmnopqrstuv", "你好世界🙂"):
            self.assertIn(content[:8], reconstructed)

        for chunk in chunks:
            self.assertGreater(len(chunk), 0)

    def test_render_overlap_is_applied_only_when_candidate_fits(self):
        chunker = SemanticChunker(
            lambda texts: np.ones((len(texts), 2), dtype=np.float32),
            max_chunk_chars=20,
            min_chunk_chars=1,
            overlap_sentences=1,
        )
        groups = [
            ["short one"],
            ["a much longer second sentence"],
        ]

        chunks = chunker._render(groups)
        self.assertTrue(all(len(chunk) <= 20 for chunk in chunks))
        self.assertIn("short one", " ".join(chunks))
        reconstructed = "".join(chunk.replace(" ", "") for chunk in chunks)
        self.assertIn(
            "amuchlongersecondsentence",
            reconstructed,
        )

    def test_unicode_source_text_is_preserved_across_rendering(self):
        chunker = SemanticChunker(
            lambda texts: np.ones((len(texts), 2), dtype=np.float32),
            max_chunk_chars=5,
            min_chunk_chars=1,
            overlap_sentences=0,
        )
        groups = [["你好世界", "🙂完成"]]

        chunks = chunker._render(groups)
        self.assertTrue(all(len(chunk) <= 5 for chunk in chunks))
        self.assertIn("你好世界", "".join(chunks))
        self.assertIn("🙂完成", "".join(chunks))

    def test_empty_and_whitespace_documents_return_no_chunks(self):
        chunker = SemanticChunker(
            lambda texts: np.ones((len(texts), 2), dtype=np.float32),
            max_chunk_chars=20,
            min_chunk_chars=1,
        )
        self.assertEqual(chunker.split(""), [])
        self.assertEqual(chunker.split(" \n\t "), [])

    def test_pack_sentences_boundaries_and_reset_after_oversized(self):
        chunker = SemanticChunker(
            lambda texts: np.ones((len(texts), 2), dtype=np.float32),
            min_chunk_chars=1,
            max_chunk_chars=7,
            overlap_sentences=0,
        )
        # "abc def" is exactly 7 chars; adding "g" forces a split.
        self.assertEqual(
            chunker._pack_sentences(["abc", "def", "g"]),
            ["abc def", "g"],
        )
        # Oversized sentence flushes current and resets running length.
        self.assertEqual(
            chunker._pack_sentences(["ab", "123456789", "cd", "ef"]),
            ["ab", "1234567", "89", "cd ef"],
        )
        # Empty sentence contributes separator space when followed by text.
        self.assertEqual(
            chunker._pack_sentences(["", "abcdef", "g"]),
            [" abcdef", "g"],
        )

    def test_enforce_sizes_boundaries_and_input_immutability(self):
        chunker = SemanticChunker(
            lambda texts: np.ones((len(texts), 2), dtype=np.float32),
            min_chunk_chars=5,
            max_chunk_chars=10,
            overlap_sentences=0,
        )
        # Splitting at exact max_chars (5 + 1 + 4 == 10) vs overflow (11),
        # merging undersized leading/trailing groups, without mutating input.
        groups = [["aaaaa", "bbbb", "c"], ["dd"], ["ee"]]
        snapshot = [list(g) for g in groups]
        self.assertEqual(
            chunker._enforce_sizes(groups),
            [["aaaaa", "bbbb"], ["c", "dd", "ee"]],
        )
        self.assertEqual(groups, snapshot)

        # Group at exact min_chars (5) is not merged forward.
        self.assertEqual(
            chunker._enforce_sizes([["aaaaa"], ["bbbbb"]]),
            [["aaaaa"], ["bbbbb"]],
        )
        # Trailing undersized group merges into previous when sum == max_chars.
        self.assertEqual(
            chunker._enforce_sizes([["123456"], ["789"]]),
            [["123456", "789"]],
        )
        # Trailing undersized group stays separate when merge exceeds max_chars.
        self.assertEqual(
            chunker._enforce_sizes([["1234567"], ["890"]]),
            [["1234567"], ["890"]],
        )

    def test_render_partial_overlap_exact_boundary_and_empty_groups(self):
        chunker = SemanticChunker(
            lambda texts: np.ones((len(texts), 2), dtype=np.float32),
            min_chunk_chars=1,
            max_chunk_chars=11,
            overlap_sentences=3,
        )
        # Only last 2 sentences ("ccc", "ddd") fit with "eee" (3+1+3+1+3 == 11).
        groups = [["aa", "ccc", "ddd"], ["eee"]]
        snapshot = [list(g) for g in groups]
        self.assertEqual(
            chunker._render(groups),
            ["aa ccc ddd", "ccc ddd eee"],
        )
        self.assertEqual(groups, snapshot)

        # Empty groups and overlap larger than previous group are handled cleanly.
        self.assertEqual(
            chunker._render([[], ["ab", "cd"], []]),
            ["ab cd", "ab cd"],
        )


if __name__ == "__main__":
    unittest.main()
