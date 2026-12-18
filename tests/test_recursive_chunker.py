import unittest
import tracemalloc

from rag.chunking import (
    RecursiveCharacterChunker,
    _RECURSIVE_SENTENCE_END,
)


class RecursiveCharacterChunkerTests(unittest.TestCase):
    def test_rejects_invalid_chunk_size_types_and_values(self):
        for chunk_size in (True, False, 1.0, "10", None):
            with self.subTest(chunk_size=chunk_size):
                with self.assertRaises(TypeError):
                    RecursiveCharacterChunker(chunk_size=chunk_size)
        for chunk_size in (0, -1, -100):
            with self.subTest(chunk_size=chunk_size):
                with self.assertRaises(ValueError):
                    RecursiveCharacterChunker(chunk_size=chunk_size)

    def test_rejects_invalid_overlap_types_and_values(self):
        for overlap in (True, False, 1.0, "1", None):
            if overlap is None:
                continue
            with self.subTest(overlap=overlap):
                with self.assertRaises(TypeError):
                    RecursiveCharacterChunker(chunk_size=10, chunk_overlap=overlap)
        for overlap in (-1, -100):
            with self.subTest(overlap=overlap):
                with self.assertRaises(ValueError):
                    RecursiveCharacterChunker(chunk_size=10, chunk_overlap=overlap)
        for overlap in (10, 11, 100):
            with self.subTest(overlap=overlap):
                with self.assertRaises(ValueError):
                    RecursiveCharacterChunker(chunk_size=10, chunk_overlap=overlap)

    def test_supports_overlap_keyword_alias(self):
        chunker = RecursiveCharacterChunker(chunk_size=10, overlap=3)
        self.assertEqual(chunker.chunk_overlap, 3)

        with self.assertRaises(ValueError):
            RecursiveCharacterChunker(chunk_size=10, chunk_overlap=2, overlap=3)

    def test_rejects_invalid_text_type(self):
        chunker = RecursiveCharacterChunker(chunk_size=10, chunk_overlap=2)
        with self.assertRaises(TypeError):
            chunker.split(None)

    def test_empty_and_whitespace_only_text(self):
        chunker = RecursiveCharacterChunker(chunk_size=5, chunk_overlap=2)
        for text in ("", " ", "   ", "\t\n\r"):
            with self.subTest(text=repr(text)):
                self.assertEqual(chunker.split(text), [])

    def test_short_and_exact_size_text(self):
        chunker = RecursiveCharacterChunker(chunk_size=10, chunk_overlap=3)
        self.assertEqual(chunker.split("short"), ["short"])
        self.assertEqual(chunker.split("abcdefghij"), ["abcdefghij"])

    def test_preserves_leading_and_trailing_whitespace(self):
        text = "  alpha beta  "
        chunks = RecursiveCharacterChunker(
            chunk_size=6, chunk_overlap=2
        ).split(text)

        reconstructed = chunks[0]
        for chunk in chunks[1:]:
            reconstructed += chunk[2:]
        self.assertEqual(reconstructed, text)
        self.assertTrue(all(len(chunk) <= 6 for chunk in chunks))

    def test_prefers_paragraph_boundaries(self):
        text = "First paragraph with text.\n\nSecond paragraph with text."
        chunker = RecursiveCharacterChunker(chunk_size=30, chunk_overlap=5)
        chunks = chunker.split(text)

        self.assertTrue(chunks)
        self.assertTrue(all(len(chunk) <= 30 for chunk in chunks))
        self.assertIn("\n\n", chunks[0])

    def test_prefers_line_boundaries(self):
        text = "first line of text\nsecond line of text\nthird line"
        chunker = RecursiveCharacterChunker(chunk_size=24, chunk_overlap=4)
        chunks = chunker.split(text)

        self.assertTrue(chunks)
        self.assertTrue(all(len(chunk) <= 24 for chunk in chunks))
        self.assertTrue(any("\n" in chunk for chunk in chunks))

    def test_prefers_sentence_boundaries(self):
        text = "First sentence. Second sentence! Third sentence? Fourth."
        chunker = RecursiveCharacterChunker(chunk_size=24, chunk_overlap=4)
        chunks = chunker.split(text)

        self.assertTrue(chunks)
        self.assertTrue(all(len(chunk) <= 24 for chunk in chunks))
        self.assertTrue(any("." in chunk or "!" in chunk or "?" in chunk for chunk in chunks))

    def test_overlap_is_exact_between_consecutive_chunks(self):
        text = "abcdefghijklmnopqrstuvwxyz"
        chunker = RecursiveCharacterChunker(chunk_size=8, chunk_overlap=3)
        chunks = chunker.split(text)

        self.assertGreater(len(chunks), 1)
        for previous, current in zip(chunks, chunks[1:]):
            self.assertEqual(previous[-3:], current[:3])

    def test_character_preservation_with_overlap(self):
        text = "  ABCdef 你好🙂 0123456789\nNext line. Final sentence! "
        chunker = RecursiveCharacterChunker(chunk_size=11, chunk_overlap=4)
        chunks = chunker.split(text)

        reconstructed = chunks[0]
        for chunk in chunks[1:]:
            reconstructed += chunk[4:]

        self.assertEqual(reconstructed, text)
        self.assertTrue(all(len(chunk) <= 11 for chunk in chunks))

    def test_unicode_text(self):
        text = "你好世界🙂こんにちは世界。第二句话！"
        chunks = RecursiveCharacterChunker(
            chunk_size=7, chunk_overlap=2
        ).split(text)

        self.assertTrue(chunks)
        self.assertTrue(all(len(chunk) <= 7 for chunk in chunks))
        reconstructed = chunks[0]
        for chunk in chunks[1:]:
            reconstructed += chunk[2:]
        self.assertEqual(reconstructed, text)

    def test_very_long_word_and_no_separator(self):
        text = "x" * 1000
        chunker = RecursiveCharacterChunker(chunk_size=37, chunk_overlap=5)
        chunks = chunker.split(text)

        self.assertTrue(chunks)
        self.assertTrue(all(len(chunk) <= 37 for chunk in chunks))
        reconstructed = chunks[0]
        for chunk in chunks[1:]:
            reconstructed += chunk[5:]
        self.assertEqual(reconstructed, text)

    def test_no_overlap_character_preservation(self):
        text = "abcdefghij-klmnopqrst|uvwxyz"
        chunker = RecursiveCharacterChunker(chunk_size=7, chunk_overlap=0)
        chunks = chunker.split(text)

        self.assertEqual("".join(chunks), text)
        self.assertTrue(all(len(chunk) <= 7 for chunk in chunks))

    def test_custom_separator_is_preserved(self):
        text = "alpha|||beta|||gamma"
        chunker = RecursiveCharacterChunker(
            chunk_size=10,
            chunk_overlap=2,
            separators=["|||", " ", ""],
        )
        chunks = chunker.split(text)

        reconstructed = chunks[0]
        for chunk in chunks[1:]:
            reconstructed += chunk[2:]
        self.assertEqual(reconstructed, text)
        self.assertTrue(all(len(chunk) <= 10 for chunk in chunks))

    def test_sentence_end_regex_handles_punctuation_quotes_and_brackets(self):
        text = 'Alpha. Beta! "Gamma?" (Delta!) End.'
        matches = list(_RECURSIVE_SENTENCE_END.finditer(text))

        endings = [match.group(0) for match in matches]
        self.assertIn(".", endings)
        self.assertIn("!", endings)
        self.assertIn('?"', endings)
        self.assertIn("!)", endings)

    def test_sentence_boundaries_respect_optional_closing_quote_or_bracket(self):
        text = 'A. "Hello!" (Next?) Done.'
        chunker = RecursiveCharacterChunker(
            chunk_size=12,
            chunk_overlap=2,
            separators=[". ", ""],
        )
        chunks = chunker.split(text)

        self.assertTrue(chunks)
        self.assertTrue(all(len(chunk) <= 12 for chunk in chunks))
        reconstructed = chunks[0]
        for chunk in chunks[1:]:
            reconstructed += chunk[2:]
        self.assertEqual(reconstructed, text)

    def test_custom_separator_priority_is_respected(self):
        text = "alpha beta|||gamma"
        custom_first = RecursiveCharacterChunker(
            chunk_size=15,
            chunk_overlap=2,
            separators=["|||", " ", ""],
        )
        self.assertEqual(custom_first.split(text)[0], "alpha beta|||")

        space_first = RecursiveCharacterChunker(
            chunk_size=15,
            chunk_overlap=2,
            separators=[" ", "|||", ""],
        )
        self.assertEqual(space_first.split(text)[0], "alpha ")

    def test_custom_separator_can_never_exceed_chunk_size(self):
        text = "ab||cdefghijkl||mnop"
        chunker = RecursiveCharacterChunker(
            chunk_size=6,
            chunk_overlap=2,
            separators=["||", " ", ""],
        )
        chunks = chunker.split(text)

        self.assertTrue(all(len(chunk) <= 6 for chunk in chunks))
        reconstructed = chunks[0]
        for chunk in chunks[1:]:
            reconstructed += chunk[2:]
        self.assertEqual(reconstructed, text)

    def test_large_input_has_bounded_chunks_and_character_preservation(self):
        text = ("Large paragraph with Unicode 你好🙂 and punctuation.\n" * 20000)
        chunker = RecursiveCharacterChunker(chunk_size=512, chunk_overlap=64)

        tracemalloc.start()
        try:
            chunks = chunker.split(text)
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        self.assertGreaterEqual(len(text), 1_000_000)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 512 for chunk in chunks))

        reconstructed = chunks[0]
        for chunk in chunks[1:]:
            reconstructed += chunk[64:]
        self.assertEqual(reconstructed, text)
        self.assertLess(peak_bytes, 128 * 1024 * 1024)


if __name__ == "__main__":
    unittest.main()
