import unittest

from rag.chunking import SentenceChunker, split_sentences


class SentenceChunkerTests(unittest.TestCase):
    def test_strict_constructor_validation(self):
        invalid_positive = (True, False, 300.0, "300", None)
        for value in invalid_positive:
            with self.subTest(parameter="min", value=value):
                with self.assertRaises(TypeError):
                    SentenceChunker(min_chunk_chars=value)

        for value in (True, False, 1800.0, "1800", None):
            with self.subTest(parameter="max", value=value):
                with self.assertRaises(TypeError):
                    SentenceChunker(max_chunk_chars=value)

        for value in (True, False, 1.0, "1", None):
            with self.subTest(parameter="overlap", value=value):
                with self.assertRaises(TypeError):
                    SentenceChunker(overlap_sentences=value)

        with self.assertRaises(ValueError):
            SentenceChunker(min_chunk_chars=0)
        with self.assertRaises(ValueError):
            SentenceChunker(min_chunk_chars=100, max_chunk_chars=99)
        with self.assertRaises(ValueError):
            SentenceChunker(overlap_sentences=-1)

    def test_split_validates_text_type_and_empty_input(self):
        chunker = SentenceChunker(min_chunk_chars=5, max_chunk_chars=30)

        with self.assertRaises(TypeError):
            chunker.split(None)
        for text in ("", "   ", "\t\n"):
            with self.subTest(text=repr(text)):
                self.assertEqual(chunker.split(text), [])

    def test_split_sentences_validates_arguments(self):
        for text in (None, 123, []):
            with self.subTest(text=text):
                with self.assertRaises(TypeError):
                    split_sentences(text)

        for max_chars in (True, False, 100.0, "100", None):
            with self.subTest(max_chars=max_chars):
                with self.assertRaises(TypeError):
                    split_sentences("text", max_chars)

        for max_chars in (0, -1):
            with self.subTest(max_chars=max_chars):
                with self.assertRaises(ValueError):
                    split_sentences("text", max_chars)

        self.assertEqual(split_sentences("", 100), [])
        self.assertEqual(split_sentences(" \n\t ", 100), [])

    def test_intelligently_merges_small_adjacent_groups(self):
        text = (
            "Tiny. "
            "This is a substantially larger sentence that forms a group. "
            "End."
        )
        chunker = SentenceChunker(
            min_chunk_chars=20,
            max_chunk_chars=70,
            overlap_sentences=0,
        )
        chunks = chunker.split(text)

        self.assertTrue(chunks)
        self.assertTrue(all(len(chunk) <= 70 for chunk in chunks))
        joined = " ".join(chunks)
        self.assertIn("Tiny.", joined)
        self.assertIn("End.", joined)
        self.assertGreaterEqual(
            max(len(chunk) for chunk in chunks),
            chunker.min_chars,
        )

    def test_overlap_never_exceeds_max_chunk_chars(self):
        text = (
            "A first sentence that is fairly long. "
            "A second sentence that is also fairly long. "
            "A third sentence remains here."
        )
        chunker = SentenceChunker(
            min_chunk_chars=10,
            max_chunk_chars=55,
            overlap_sentences=10,
        )
        chunks = chunker.split(text)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 55 for chunk in chunks))
        for chunk in chunks:
            self.assertTrue(chunk)

    def test_long_sentence_is_hard_split_without_losing_punctuation(self):
        text = "A" * 45 + ". " + "B" * 45 + "!"
        chunker = SentenceChunker(
            min_chunk_chars=20,
            max_chunk_chars=30,
            overlap_sentences=0,
        )
        chunks = chunker.split(text)

        self.assertTrue(all(len(chunk) <= 30 for chunk in chunks))
        combined = " ".join(chunks)
        self.assertIn(".", combined)
        self.assertIn("!", combined)
        self.assertIn("A", combined)
        self.assertIn("B", combined)

    def test_sentence_boundaries_handle_closing_quotes_and_brackets(self):
        text = 'The first is here." Next question? (The third!) Final.'
        sentences = split_sentences(text, 500)

        self.assertEqual(
            sentences,
            [
                'The first is here."',
                "Next question?",
                "(The third!)",
                "Final.",
            ],
        )

    def test_text_without_sentence_punctuation_is_one_sentence(self):
        sentences = split_sentences("alpha beta gamma", 100)
        self.assertEqual(sentences, ["alpha beta gamma"])

    def test_large_input_respects_limits(self):
        text = ("A small sentence. " * 5000).strip()
        chunker = SentenceChunker(
            min_chunk_chars=200,
            max_chunk_chars=1000,
            overlap_sentences=3,
        )
        chunks = chunker.split(text)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 1000 for chunk in chunks))


if __name__ == "__main__":
    unittest.main()
