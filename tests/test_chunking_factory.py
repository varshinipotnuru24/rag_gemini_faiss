import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from rag.chunking import (
    FixedSizeChunker,
    RecursiveCharacterChunker,
    SemanticChunker,
    SentenceChunker,
    create_chunker,
)
from rag.config import Settings
from rag.loaders import Segment
from rag.pipeline import IngestionPipeline


class ChunkingFactoryTests(unittest.TestCase):
    def test_factory_selects_fixed_strategy(self):
        chunker = create_chunker(
            "fixed",
            max_chunk_chars=40,
            overlap_sentences=2,
        )
        self.assertIsInstance(chunker, FixedSizeChunker)
        self.assertEqual(chunker.chunk_size, 40)
        self.assertEqual(chunker.overlap, 39)

    def test_factory_selects_fixed_aliases_and_explicit_overlap(self):
        for name in ("fixed", "fixed_size", "character"):
            with self.subTest(name=name):
                chunker = create_chunker(
                    name,
                    chunk_size=25,
                    overlap=5,
                )
                self.assertIsInstance(chunker, FixedSizeChunker)
                self.assertEqual(chunker.chunk_size, 25)
                self.assertEqual(chunker.overlap, 5)

    def test_factory_selects_recursive_strategy(self):
        chunker = create_chunker(
            "recursive",
            chunk_size=30,
            chunk_overlap=7,
        )
        self.assertIsInstance(chunker, RecursiveCharacterChunker)
        self.assertEqual(chunker.chunk_size, 30)
        self.assertEqual(chunker.chunk_overlap, 7)

    def test_factory_selects_sentence_strategy(self):
        chunker = create_chunker(
            "sentence",
            min_chunk_chars=20,
            max_chunk_chars=80,
            overlap_sentences=2,
        )
        self.assertIsInstance(chunker, SentenceChunker)
        self.assertEqual(chunker.min_chars, 20)
        self.assertEqual(chunker.max_chars, 80)
        self.assertEqual(chunker.overlap, 2)

    def test_factory_selects_semantic_with_embedding_function(self):
        embed_fn = lambda texts: np.ones((len(texts), 2), dtype=np.float32)
        chunker = create_chunker(
            "semantic",
            embed_fn=embed_fn,
            breakpoint_percentile=85,
            buffer_size=2,
            min_chunk_chars=20,
            max_chunk_chars=80,
            overlap_sentences=1,
        )
        self.assertIsInstance(chunker, SemanticChunker)
        self.assertIs(chunker.embed_fn, embed_fn)
        self.assertEqual(chunker.percentile, 85)
        self.assertEqual(chunker.buffer, 2)
        self.assertEqual(chunker.min_chars, 20)
        self.assertEqual(chunker.max_chars, 80)
        self.assertEqual(chunker.overlap, 1)

    def test_factory_rejects_invalid_strategy(self):
        for strategy in (None, 123, "", "unknown", "   "):
            with self.subTest(strategy=strategy):
                with self.assertRaises((TypeError, ValueError)):
                    create_chunker(strategy)

    def test_factory_requires_callable_semantic_embedder(self):
        with self.assertRaisesRegex(ValueError, "embedding function"):
            create_chunker("semantic", embed_fn=None)
        with self.assertRaisesRegex(TypeError, "embed_fn"):
            create_chunker("semantic", embed_fn="not callable")

    def test_factory_validates_common_parameters(self):
        with self.assertRaises(TypeError):
            create_chunker("fixed", max_chunk_chars=True)
        with self.assertRaises(ValueError):
            create_chunker("sentence", min_chunk_chars=100, max_chunk_chars=50)
        with self.assertRaises(TypeError):
            create_chunker("recursive", overlap_sentences=True)
        with self.assertRaises(ValueError):
            create_chunker("recursive", chunk_size=10, overlap=-1)
        with self.assertRaises(ValueError):
            create_chunker("recursive", chunk_size=10, overlap=10)


class ChunkingConfigurationTests(unittest.TestCase):
    def test_from_env_reads_chunking_configuration(self):
        environment = {
            "CHUNKING_STRATEGY": "recursive",
            "BREAKPOINT_PERCENTILE": "85",
            "BUFFER_SIZE": "2",
            "MIN_CHUNK_CHARS": "40",
            "MAX_CHUNK_CHARS": "400",
            "OVERLAP_SENTENCES": "3",
            "EMBED_DIM": "128",
            "EMBED_BATCH_SIZE": "16",
            "EMBED_MIN_INTERVAL": "0",
        }
        with patch.dict(os.environ, environment, clear=True):
            settings = Settings.from_env()

        self.assertEqual(settings.chunking_strategy, "recursive")
        self.assertEqual(settings.breakpoint_percentile, 85)
        self.assertEqual(settings.buffer_size, 2)
        self.assertEqual(settings.min_chunk_chars, 40)
        self.assertEqual(settings.max_chunk_chars, 400)
        self.assertEqual(settings.overlap_sentences, 3)

    def test_from_env_normalizes_strategy_alias(self):
        with patch.dict(
            os.environ,
            {"CHUNKING_STRATEGY": "recursive_character"},
            clear=True,
        ):
            settings = Settings.from_env()
        self.assertEqual(settings.chunking_strategy, "recursive")

    def test_from_env_rejects_invalid_chunking_configuration(self):
        invalid_environment = {
            "CHUNKING_STRATEGY": "unsupported",
            "BUFFER_SIZE": "-1",
        }
        with patch.dict(os.environ, invalid_environment, clear=True):
            with self.assertRaises(ValueError):
                Settings.from_env()


class ChunkingIngestionIntegrationTests(unittest.TestCase):
    class FakeClient:
        dim = 2

        def __init__(self):
            self.semantic_calls = []
            self.document_calls = []

        def embed(self, texts, task_type="RETRIEVAL_DOCUMENT", progress=None):
            if task_type == "SEMANTIC_SIMILARITY":
                self.semantic_calls.append(list(texts))
            else:
                self.document_calls.append(list(texts))
            return np.ones((len(texts), 2), dtype=np.float32)

    class FakeStore:
        def __init__(self):
            self.saved = None

        def get_document(self, name):
            return None

        def add_document(self, name, sha256, pieces, embeddings):
            self.saved = (name, sha256, pieces, embeddings)

    def test_ingestion_uses_configured_recursive_strategy(self):
        settings = replace(
            Settings(
                data_dir=Path(tempfile.gettempdir()),
                embed_dim=2,
                chunking_strategy="recursive",
                min_chunk_chars=5,
                max_chunk_chars=20,
                overlap_sentences=1,
            )
        )
        client = self.FakeClient()
        store = self.FakeStore()
        pipeline = IngestionPipeline(store, client, settings)

        with tempfile.NamedTemporaryFile(
            suffix=".txt", mode="w", encoding="utf-8", delete=False
        ) as source:
            source.write("A short paragraph.\n\nA second paragraph.")
            source_path = Path(source.name)

        try:
            with patch(
                "rag.pipeline.create_chunker",
                wraps=create_chunker,
            ) as factory:
                result = pipeline.ingest_path(source_path)
        finally:
            source_path.unlink(missing_ok=True)

        self.assertEqual(result.status, "ingested")
        self.assertEqual(factory.call_args.args[0], "recursive")
        self.assertEqual(
            factory.call_args.kwargs["max_chunk_chars"],
            settings.max_chunk_chars,
        )
        self.assertEqual(
            factory.call_args.kwargs["overlap_sentences"],
            settings.overlap_sentences,
        )
        self.assertIsNotNone(store.saved)


if __name__ == "__main__":
    unittest.main()
