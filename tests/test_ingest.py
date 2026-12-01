"""Ingestion batching and collection replacement tests using a temporary Chroma DB."""

import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import chromadb

import ingest


class IngestionTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.client = chromadb.PersistentClient(path=self.directory.name)
        old = self.client.create_collection(ingest.collection_name)
        old.add(ids=["old"], documents=["previous document"], embeddings=[[1.0, 0.0, 0.0]],
                metadatas=[{"source": "old.md", "type": "company"}])
        self.db_patch = patch.object(ingest, "DB_NAME", self.directory.name)
        self.db_patch.start()
        self.addCleanup(self.db_patch.stop)
        self.openai_patch = patch.object(ingest, "openai", Mock())
        self.openai = self.openai_patch.start()
        self.addCleanup(self.openai_patch.stop)

    @staticmethod
    def chunks(count):
        return [ingest.Result(page_content=f"document {index}", metadata={"source": f"{index}.md", "type": "company"})
                for index in range(count)]

    @staticmethod
    def embedding_response(*, model, input):
        return SimpleNamespace(data=[SimpleNamespace(index=i, embedding=[1.0, float(i), 0.0])
                                     for i in range(len(input))])

    def test_process_document_uses_openai_structured_response(self):
        document = {"source": "company/about.md", "type": "company", "text": "Original."}
        parsed = ingest.Chunks(chunks=[ingest.Chunk(headline="Heading", summary="Summary", original_text="Original.")])
        self.openai.chat.completions.parse.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed))]
        )
        result = ingest.process_document(document)
        self.openai.chat.completions.parse.assert_called_once_with(
            model=ingest.MODEL, messages=ingest.make_messages(document), response_format=ingest.Chunks
        )
        self.assertEqual(result[0].page_content, "Heading\n\nSummary\n\nOriginal.")
        self.assertEqual(result[0].metadata, {"source": "company/about.md", "type": "company"})

    def test_process_document_reports_missing_structured_response(self):
        self.openai.chat.completions.parse.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(parsed=None))]
        )
        with self.assertRaisesRegex(ValueError, "did not return structured chunks"):
            ingest.process_document.__wrapped__({"source": "x.md", "type": "company", "text": "x"})

    def test_batches_embeddings_and_replaces_collection(self):
        self.openai.embeddings.create.side_effect = self.embedding_response
        ingest.create_embeddings(self.chunks(70))
        sizes = [len(call.kwargs["input"]) for call in self.openai.embeddings.create.call_args_list]
        self.assertEqual(sizes, [32, 32, 6])
        collection = self.client.get_collection(ingest.collection_name)
        self.assertEqual(collection.count(), 70)
        self.assertEqual(collection.get(ids=["0"])["documents"], ["document 0"])
        self.assertEqual([c.name for c in self.client.list_collections()], [ingest.collection_name])

    def test_failed_embedding_leaves_previous_collection_untouched(self):
        self.openai.embeddings.create.side_effect = RuntimeError("provider failure")
        with self.assertRaises(RuntimeError):
            ingest.create_embeddings(self.chunks(1))
        collection = self.client.get_collection(ingest.collection_name)
        self.assertEqual(collection.get(ids=["old"])["documents"], ["previous document"])

    def test_failed_staging_leaves_previous_collection_untouched(self):
        self.openai.embeddings.create.side_effect = self.embedding_response
        real_create = self.client.create_collection
        def create_failing_stage(name):
            stage = real_create(name)
            stage.add = Mock(side_effect=RuntimeError("storage failure"))
            return stage
        with patch.object(ingest, "PersistentClient", return_value=self.client), \
             patch.object(self.client, "create_collection", side_effect=create_failing_stage):
            with self.assertRaises(RuntimeError):
                ingest.create_embeddings(self.chunks(1))
        self.assertEqual(self.client.get_collection(ingest.collection_name).get(ids=["old"])["documents"], ["previous document"])
        self.assertEqual([c.name for c in self.client.list_collections()], [ingest.collection_name])

    def test_failed_promotion_restores_previous_collection_name(self):
        self.openai.embeddings.create.side_effect = self.embedding_response
        real_create = self.client.create_collection
        def create_stage_with_failed_promotion(name):
            stage = real_create(name)
            stage.modify = Mock(side_effect=RuntimeError("promotion failure"))
            return stage
        with patch.object(ingest, "PersistentClient", return_value=self.client), \
             patch.object(self.client, "create_collection", side_effect=create_stage_with_failed_promotion):
            with self.assertRaises(RuntimeError):
                ingest.create_embeddings(self.chunks(1))
        collection = self.client.get_collection(ingest.collection_name)
        self.assertEqual(collection.get(ids=["old"])["documents"], ["previous document"])
        self.assertEqual([c.name for c in self.client.list_collections()], [ingest.collection_name])


if __name__ == "__main__":
    unittest.main()
