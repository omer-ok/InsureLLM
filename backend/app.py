"""FastAPI endpoints for the existing synchronous RAG implementation."""

import logging
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from backend.evaluation import router as evaluation_router

logger = logging.getLogger(__name__)
app = FastAPI(title="InsureLLM API")
app.include_router(evaluation_router)


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=20_000)

    @field_validator("content")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Message cannot be blank")
        return value


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=20_000)
    history: list[ChatMessage] = Field(default_factory=list, max_length=100)

    @field_validator("question")
    @classmethod
    def not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Question cannot be blank")
        return value


class Source(BaseModel):
    content: str
    metadata: dict


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]


class HealthResponse(BaseModel):
    status: str


def public_metadata(metadata: dict) -> dict:
    """Keep source paths useful without exposing server filesystem locations."""
    result = dict(metadata)
    source = result.get("source")
    if isinstance(source, str):
        path = Path(source)
        if path.is_absolute():
            parts = path.parts
            if "knowledge-base" in parts:
                result["source"] = str(Path(*parts[parts.index("knowledge-base"):]))
            else:
                result["source"] = path.name
    return result


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    # A sync endpoint runs in FastAPI's thread pool, keeping the event loop free.
    try:
        from answer import answer_question, collection

        if collection.count() == 0:
            raise HTTPException(
                status_code=503,
                detail="The knowledge base has not been ingested. Run ingestion and restart the API.",
            )
        answer, chunks = answer_question(
            request.question, [message.model_dump() for message in request.history]
        )
        return ChatResponse(
            answer=answer,
            sources=[Source(content=chunk.page_content, metadata=public_metadata(chunk.metadata)) for chunk in chunks],
        )
    except HTTPException:
        raise
    except Exception:
        logger.exception("Chat request failed")
        raise HTTPException(
            status_code=502,
            detail="Unable to answer right now. Check the API configuration and try again.",
        ) from None
