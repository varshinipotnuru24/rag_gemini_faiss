import unittest
import tracemalloc

from rag.chunking import FixedSizeChunker


class FixedSizeChunkerTests(unittest.TestCase):
    def test_rejects_non_positive_chunk_size(self):
        for chunk_size in (0, -1, -100):
            with self.subTest(chunk_size=chunk_size):
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    FixedSizeChunker(chunk_size=chunk_size)

    def test_rejects_non_integer_chunk_size(self):
        for chunk_size in (True, False, 1.0, "10", None):
            with self.subTest(chunk_size=chunk_size):
                with self.assertRaisesRegex(TypeError, "positive integer"):
                    FixedSizeChunker(chunk_size=chunk_size)

    def test_rejects_negative_overlap(self):
        for overlap in (-1, -100):
            with self.subTest(overlap=overlap):
                with self.assertRaisesRegex(ValueError, "non-negative"):
                    FixedSizeChunker(chunk_size=10, overlap=overlap)

    def test_rejects_overlap_not_smaller_than_chunk_size(self):
        for overlap in (10, 11, 100):
            with self.subTest(overlap=overlap):
                with self.assertRaisesRegex(ValueError, "smaller than chunk_size"):
                    FixedSizeChunker(chunk_size=10, overlap=overlap)

    def test_rejects_non_integer_overlap(self):
        for overlap in (True, False, 1.0, "1", None):
            with self.subTest(overlap=overlap):
                with self.assertRaisesRegex(TypeError, "non-negative integer"):
                    FixedSizeChunker(chunk_size=10, overlap=overlap)

    def test_handles_empty_and_whitespace_only_text(self):
        for text in ("", "   ", "\t\n\r"):
            with self.subTest(text=repr(text)):
                chunks = FixedSizeChunker(chunk_size=5, overlap=2).split(text)
                self.assertEqual(chunks, [])

    def test_handles_short_document(self):
        text = "abc"
        chunks = FixedSizeChunker(chunk_size=10, overlap=7).split(text)
        self.assertEqual(chunks, [text])

    def test_handles_document_exactly_equal_to_chunk_size(self):
        text = "abcdefghij"
        chunks = FixedSizeChunker(chunk_size=10, overlap=9).split(text)
        self.assertEqual(chunks, [text])

    def test_normal_case_and_overlap(self):
        text = "abcdefghijklm"
        chunks = FixedSizeChunker(chunk_size=5, overlap=2).split(text)

        self.assertEqual(chunks, ["abcde", "defgh", "ghijk", "jklm"])
        self.assertTrue(all(len(chunk) <= 5 for chunk in chunks))
        for previous, current in zip(chunks, chunks[1:]):
            self.assertEqual(previous[-2:], current[:2])

    def test_overlap_equal_to_remaining_text_length_without_looping(self):
        text = "ab"
        chunks = FixedSizeChunker(chunk_size=10, overlap=9).split(text)
        self.assertEqual(chunks, ["ab"])

    def test_overlap_close_to_chunk_size_terminates(self):
        text = "abcdefgh"
        chunks = FixedSizeChunker(chunk_size=5, overlap=4).split(text)

        self.assertEqual(chunks, ["abcde", "bcdef", "cdefg", "defgh"])
        self.assertTrue(all(len(chunk) <= 5 for chunk in chunks))

    def test_no_overlap(self):
        text = "abcdefghij"
        chunks = FixedSizeChunker(chunk_size=4, overlap=0).split(text)
        self.assertEqual(chunks, ["abcd", "efgh", "ij"])

    def test_preserves_leading_trailing_and_internal_whitespace(self):
        text = "  alpha beta  "
        chunks = FixedSizeChunker(chunk_size=5, overlap=1).split(text)

        self.assertEqual(chunks, ["  alp", "pha b", "beta ", "  "])
        self.assertTrue(all(len(chunk) <= 5 for chunk in chunks))

    def test_preserves_unicode_characters(self):
        text = "你好世界🙂"
        chunks = FixedSizeChunker(chunk_size=3, overlap=1).split(text)

        self.assertEqual(chunks, ["你好世", "世界🙂"])
        self.assertTrue(all(len(chunk) <= 3 for chunk in chunks))
        self.assertEqual(chunks[0][-1], chunks[1][0])

    def test_preserves_all_characters_across_chunk_sizes_and_overlaps(self):
        text = "  ABCdef 你好🙂 0123456789\nNext line  "

        for chunk_size in range(1, 10):
            for overlap in range(chunk_size):
                with self.subTest(chunk_size=chunk_size, overlap=overlap):
                    chunker = FixedSizeChunker(
                        chunk_size=chunk_size,
                        overlap=overlap,
                    )
                    chunks = chunker.split(text)

                    self.assertTrue(chunks)
                    self.assertTrue(
                        all(0 < len(chunk) <= chunk_size for chunk in chunks)
                    )

                    for previous, current in zip(chunks, chunks[1:]):
                        self.assertEqual(
                            previous[-overlap:] if overlap else "",
                            current[:overlap] if overlap else "",
                        )

                    parts = [chunks[0]]
                    parts.extend(chunk[overlap:] for chunk in chunks[1:])
                    reconstructed = "".join(parts)

                    self.assertEqual(reconstructed, text)

    def test_large_input_generates_correct_chunks_with_reasonable_memory(self):
        text = ("A" * 1000 + "你好🙂\n") * 1000
        chunk_size = 4096
        overlap = 1024
        step = chunk_size - overlap

        self.assertGreaterEqual(len(text), 1_000_000)

        tracemalloc.start()
        try:
            chunks = FixedSizeChunker(
                chunk_size=chunk_size,
                overlap=overlap,
            ).split(text)
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        expected_count = ((len(text) - 1) // step) + 1
        self.assertEqual(len(chunks), expected_count)
        self.assertTrue(all(0 < len(chunk) <= chunk_size for chunk in chunks))

        parts = [chunks[0]]
        parts.extend(chunk[overlap:] for chunk in chunks[1:])
        reconstructed = "".join(parts)

        self.assertEqual(reconstructed, text)

        # This bounds retained chunk output and internal string-copy overhead.
        # It does not depend on wall-clock speed or machine-specific timing.
        self.assertLess(peak_bytes, 32 * 1024 * 1024)

    def test_rejects_non_string_text(self):
        with self.assertRaisesRegex(TypeError, "text must be a string"):
            FixedSizeChunker().split(None)


if __name__ == "__main__":
    unittest.main()
