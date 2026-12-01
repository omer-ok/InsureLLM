import logging
import os
import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from openai import OpenAI
from dotenv import load_dotenv
from chromadb import PersistentClient
from pydantic import BaseModel, Field
from pathlib import Path


load_dotenv(override=True)

MODEL = os.getenv("CHAT_MODEL", "gpt-4.1-mini").removeprefix("openai/")
DB_NAME = str(Path(__file__).resolve().parent / "preprocessed_db")
KNOWLEDGE_BASE_PATH = Path(__file__).resolve().parent / "knowledge-base"
SUMMARIES_PATH = Path(__file__).resolve().parent / "summaries"

collection_name = "docs"
embedding_model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-large")
logger = logging.getLogger(__name__)
MAX_RATE_LIMIT_ATTEMPTS = 4
MAX_RATE_LIMIT_WAIT = 90.0
DEFAULT_RATE_LIMIT_WAIT = 60.0

openai = OpenAI()

chroma = PersistentClient(path=DB_NAME)
collection = chroma.get_or_create_collection(collection_name)

RETRIEVAL_K = 20
FINAL_K = 10

SYSTEM_PROMPT = """
You are a knowledgeable, friendly assistant representing the company Insurellm.
You are chatting with a user about Insurellm.
Your answer will be evaluated for accuracy, relevance and completeness, so make sure it only answers the question and fully answers it.
If you don't know the answer, say so.
For context, here are specific extracts from the Knowledge Base that might be directly relevant to the user's question:
{context}

With this context, please answer the user's question. Be accurate, relevant and complete.
"""


def _rate_limit_wait(exc: Exception) -> float:
    """Return the provider reset delay, or a conservative minute if unavailable."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) or getattr(exc, "headers", None) or {}
    retry_after = headers.get("retry-after") or headers.get("Retry-After")
    if retry_after:
        try:
            return max(0.0, float(retry_after))
        except (TypeError, ValueError):
            try:
                reset = parsedate_to_datetime(retry_after)
                return max(0.0, (reset - datetime.now(timezone.utc)).total_seconds())
            except (TypeError, ValueError, OverflowError):
                pass
    retry_after_ms = headers.get("retry-after-ms")
    if retry_after_ms:
        try:
            return max(0.0, float(retry_after_ms) / 1000)
        except (TypeError, ValueError):
            pass
    match = re.search(r"try again in\s+([\d.\s\w]+)", str(exc), re.IGNORECASE)
    if match:
        values = re.findall(r"(\d+(?:\.\d+)?)\s*(ms|s|m|h|d)(?![a-z])", match.group(1), re.IGNORECASE)
        if values:
            scale = {"ms": .001, "s": 1, "m": 60, "h": 3600, "d": 86400}
            return sum(float(value) * scale[unit.lower()] for value, unit in values)
    return DEFAULT_RATE_LIMIT_WAIT


def _call_with_rate_limit_retry(call, **kwargs):
    """Retry only the throttled provider call, never the whole retrieval pipeline."""
    for attempt in range(1, MAX_RATE_LIMIT_ATTEMPTS + 1):
        try:
            return call(**kwargs)
        except Exception as exc:
            status = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
            text = str(exc).lower()
            if attempt == MAX_RATE_LIMIT_ATTEMPTS:
                raise
            if status == 429:
                if "insufficient_quota" in text or "request too large" in text:
                    raise
                delay = _rate_limit_wait(exc)
                # Long daily quota resets need user action rather than a futile short retry.
                if delay > MAX_RATE_LIMIT_WAIT:
                    raise
                delay = max(1.0, delay + 1.0)
                logger.warning("Provider rate limit reached; retrying request in %.1f seconds", delay)
            elif (status == 408 or isinstance(status, int) and 500 <= status <= 599
                  or isinstance(exc, (TimeoutError, ConnectionError))
                  or type(exc).__name__ in {"Timeout", "APITimeoutError", "APIConnectionError"}):
                delay = min(2 ** (attempt - 1), 4)
                logger.warning("Provider temporarily unavailable; retrying request in %s seconds", delay)
            else:
                raise
            time.sleep(delay)


class Result(BaseModel):
    page_content: str
    metadata: dict


class RankOrder(BaseModel):
    order: list[int] = Field(
        description="The order of relevance of chunks, from most relevant to least relevant, by chunk id number"
    )


def rerank(question, chunks):
    system_prompt = """
You are a document re-ranker.
You are provided with a question and a list of relevant chunks of text from a query of a knowledge base.
The chunks are provided in the order they were retrieved; this should be approximately ordered by relevance, but you may be able to improve on that.
You must rank order the provided chunks by relevance to the question, with the most relevant chunk first.
Reply only with the list of ranked chunk ids, nothing else. Include all the chunk ids you are provided with, reranked.
"""
    user_prompt = f"The user has asked the following question:\n\n{question}\n\nOrder all the chunks of text by relevance to the question, from most relevant to least relevant. Include all the chunk ids you are provided with, reranked.\n\n"
    user_prompt += "Here are the chunks:\n\n"
    for index, chunk in enumerate(chunks):
        user_prompt += f"# CHUNK ID: {index + 1}:\n\n{chunk.page_content}\n\n"
    user_prompt += "Reply only with the list of ranked chunk ids, nothing else."
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    if not chunks:
        return []
    response = _call_with_rate_limit_retry(
        openai.chat.completions.parse, model=MODEL, messages=messages, response_format=RankOrder
    )
    parsed = response.choices[0].message.parsed
    if parsed is None:
        raise ValueError("The model did not return a structured ranking")
    order = parsed.order
    if sorted(order) != list(range(1, len(chunks) + 1)):
        # Keep valid ranked IDs and append omitted chunks in their retrieval order.
        logger.warning("Reranker returned an incomplete or invalid ordering; preserving all chunks")
        seen = set()
        valid = []
        for index in order:
            if 1 <= index <= len(chunks) and index not in seen:
                seen.add(index)
                valid.append(index)
        order = valid + [index for index in range(1, len(chunks) + 1) if index not in seen]
    return [chunks[i - 1] for i in order]


def make_rag_messages(question, history, chunks):
    context = "\n\n".join(
        f"Extract from {chunk.metadata['source']}:\n{chunk.page_content}" for chunk in chunks
    )
    system_prompt = SYSTEM_PROMPT.format(context=context)
    return (
        [{"role": "system", "content": system_prompt}]
        + history
        + [{"role": "user", "content": question}]
    )


def rewrite_query(question, history=None):
    """Rewrite the user's question to be a more specific question that is more likely to surface relevant content in the Knowledge Base."""
    if history is None:
        history = []

    message = f"""
You are in a conversation with a user.
You are about to look up information in a Knowledge Base to answer the user's question.

This is the history of your conversation so far with the user:
{history}

And this is the user's current question:
{question}

Since the conversation is contextual, understand the meaning of the user question and add details based on the history.
Condense everything in a single contextually-rich VERY short and specific question, most likely to surface content.

EXAMPLE:
user: Who is the founder? -> Query: who is the founder?
assistant: The founder is FooBar
user: What role covers? -> Query: What role FooBar covers?
...

IMPORTANT: Respond ONLY with the precise knowledgebase query, nothing else.
"""
    response = _call_with_rate_limit_retry(
        openai.chat.completions.create, model=MODEL, messages=[{"role": "system", "content": message}]
    )
    return response.choices[0].message.content


def merge_chunks(chunks, reranked):
    merged = chunks[:]
    existing = [chunk.page_content for chunk in chunks]
    for chunk in reranked:
        if chunk.page_content not in existing:
            merged.append(chunk)
    return merged


def fetch_context_unranked(question):
    query = _call_with_rate_limit_retry(openai.embeddings.create, model=embedding_model, input=[question]).data[0].embedding
    results = collection.query(query_embeddings=[query], n_results=RETRIEVAL_K)
    chunks = []
    for result in zip(results["documents"][0], results["metadatas"][0]):
        chunks.append(Result(page_content=result[0], metadata=result[1]))
    return chunks


def fetch_context(original_question, history=None):
    rewritten_question = rewrite_query(original_question, history)
    print(rewritten_question)
    chunks1 = fetch_context_unranked(original_question)
    chunks2 = fetch_context_unranked(rewritten_question)
    chunks = merge_chunks(chunks1, chunks2)
    reranked = rerank(original_question, chunks)
    return reranked[:FINAL_K]


def answer_question(question: str, history: list[dict] | None = None) -> tuple[str, list]:
    """
    Answer a question using RAG and return the answer and the retrieved context
    """
    history = history or []
    chunks = fetch_context(question, history)
    messages = make_rag_messages(question, history, chunks)
    response = _call_with_rate_limit_retry(openai.chat.completions.create, model=MODEL, messages=messages)
    return response.choices[0].message.content, chunks
