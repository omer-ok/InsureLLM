import logging
import os
from uuid import uuid4
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from chromadb import PersistentClient
from tqdm import tqdm
from multiprocessing import Pool
from tenacity import retry, stop_after_attempt, wait_exponential


load_dotenv(override=True)

MODEL = os.getenv("INGEST_MODEL", "gpt-4.1-mini").removeprefix("openai/")

DB_NAME = str(Path(__file__).resolve().parent / "preprocessed_db")
collection_name = "docs"
embedding_model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-large")
KNOWLEDGE_BASE_PATH = Path(__file__).resolve().parent / "knowledge-base"
AVERAGE_CHUNK_SIZE = 100
wait = wait_exponential(multiplier=1, min=1, max=4)


WORKERS = 3
# 32 inputs keeps a request below the API's total-token limit even if every
# individual input reaches the embedding model's 8,192-token limit.
EMBEDDING_BATCH_SIZE = 32
logger = logging.getLogger(__name__)

openai = OpenAI()


class Result(BaseModel):
    page_content: str
    metadata: dict


class Chunk(BaseModel):
    headline: str = Field(
        description="A brief heading for this chunk, typically a few words, that is most likely to be surfaced in a query",
    )
    summary: str = Field(
        description="A few sentences summarizing the content of this chunk to answer common questions"
    )
    original_text: str = Field(
        description="The original text of this chunk from the provided document, exactly as is, not changed in any way"
    )

    def as_result(self, document):
        metadata = {"source": document["source"], "type": document["type"]}
        return Result(
            page_content=self.headline + "\n\n" + self.summary + "\n\n" + self.original_text,
            metadata=metadata,
        )


class Chunks(BaseModel):
    chunks: list[Chunk]


def fetch_documents():
    """A homemade version of the LangChain DirectoryLoader"""

    documents = []

    for folder in KNOWLEDGE_BASE_PATH.iterdir():
        doc_type = folder.name
        for file in folder.rglob("*.md"):
            with open(file, "r", encoding="utf-8") as f:
                documents.append({"type": doc_type, "source": file.as_posix(), "text": f.read()})

    print(f"Loaded {len(documents)} documents")
    return documents


def make_prompt(document):
    how_many = (len(document["text"]) // AVERAGE_CHUNK_SIZE) + 1
    return f"""
You take a document and you split the document into overlapping chunks for a KnowledgeBase.

The document is from the shared drive of a company called Insurellm.
The document is of type: {document["type"]}
The document has been retrieved from: {document["source"]}

A chatbot will use these chunks to answer questions about the company.
You should divide up the document as you see fit, being sure that the entire document is returned across the chunks - don't leave anything out.
This document should probably be split into at least {how_many} chunks, but you can have more or less as appropriate, ensuring that there are individual chunks to answer specific questions.
There should be overlap between the chunks as appropriate; typically about 25% overlap or about 50 words, so you have the same text in multiple chunks for best retrieval results.

For each chunk, you should provide a headline, a summary, and the original text of the chunk.
Together your chunks should represent the entire document with overlap.

Here is the document:

{document["text"]}

Respond with the chunks.
"""


def make_messages(document):
    return [
        {"role": "user", "content": make_prompt(document)},
    ]


@retry(wait=wait, stop=stop_after_attempt(3), reraise=True)
def process_document(document):
    messages = make_messages(document)
    response = openai.chat.completions.parse(
        model=MODEL, messages=messages, response_format=Chunks
    )
    parsed = response.choices[0].message.parsed
    if parsed is None:
        raise ValueError("The ingestion model did not return structured chunks")
    return [chunk.as_result(document) for chunk in parsed.chunks]


def create_chunks(documents):
    """
    Create chunks using a number of workers in parallel.
    If you get a rate limit error, set the WORKERS to 1.
    """
    chunks = []
    with Pool(processes=WORKERS) as pool:
        for result in tqdm(pool.imap_unordered(process_document, documents), total=len(documents)):
            chunks.extend(result)
    return chunks


def create_embeddings(chunks):
    """Embed and stage all chunks before replacing the live collection."""
    if not chunks:
        raise ValueError("No chunks to ingest")

    # Provider failures must leave the currently serving collection untouched.
    vectors = []
    for start in range(0, len(chunks), EMBEDDING_BATCH_SIZE):
        texts = [chunk.page_content for chunk in chunks[start:start + EMBEDDING_BATCH_SIZE]]
        response = openai.embeddings.create(model=embedding_model, input=texts)
        data = sorted(response.data, key=lambda item: item.index)
        if len(data) != len(texts) or [item.index for item in data] != list(range(len(texts))):
            raise ValueError("Embedding response did not contain one vector per input")
        vectors.extend(item.embedding for item in data)

    chroma = PersistentClient(path=DB_NAME)
    stage_name = f"{collection_name}-stage-{uuid4().hex}"
    backup_name = f"{collection_name}-backup-{uuid4().hex}"
    stage = chroma.create_collection(stage_name)
    promoted = False
    try:
        # Chroma has its own maximum insertion size, independent of the API limit.
        batch_size = chroma.get_max_batch_size()
        for start in range(0, len(chunks), batch_size):
            end = min(start + batch_size, len(chunks))
            stage.add(
                ids=[str(i) for i in range(start, end)],
                embeddings=vectors[start:end],
                documents=[chunk.page_content for chunk in chunks[start:end]],
                metadatas=[chunk.metadata for chunk in chunks[start:end]],
            )

        old = None
        if collection_name in [collection.name for collection in chroma.list_collections()]:
            old = chroma.get_collection(collection_name)
            old.modify(name=backup_name)
        try:
            stage.modify(name=collection_name)
            promoted = True
        except Exception:
            if old is not None:
                old.modify(name=collection_name)
            raise
        if old is not None:
            try:
                chroma.delete_collection(backup_name)
            except Exception:
                # The new collection is already live; the backup is safe to keep.
                logger.warning("Could not remove previous collection backup %s", backup_name)
        print(f"Vectorstore created with {stage.count()} documents")
    finally:
        if not promoted:
            try:
                chroma.delete_collection(stage_name)
            except Exception:
                logger.warning("Could not remove incomplete staging collection %s", stage_name)


if __name__ == "__main__":
    documents = fetch_documents()
    chunks = create_chunks(documents)
    create_embeddings(chunks)
    print("Ingestion complete")
