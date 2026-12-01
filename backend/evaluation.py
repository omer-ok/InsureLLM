"""Evaluation endpoints backed by the project's existing RAG evaluation code."""

from __future__ import annotations

import asyncio
import hashlib
import importlib
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
import logging
import os
import re
import shutil
from pathlib import Path
import threading
import time
from typing import Any, Literal
from uuid import uuid4

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from evaluation.test import TEST_FILE, load_tests

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/evaluation", tags=["evaluation"])
RESULTS_FILE = Path(__file__).resolve().parent.parent / "evaluation" / "results" / "latest.json"
CHECKPOINT_FILE = RESULTS_FILE.with_name("checkpoint.json")
MAX_CASE_ATTEMPTS = 4
MAX_RETRY_DELAY = 120.0


class EvaluationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    limit: int | None = Field(default=None, ge=1, le=150)


class Source(BaseModel):
    content: str
    metadata: dict[str, Any]


class RetrievalScores(BaseModel):
    mrr: float
    ndcg: float
    keywords_found: int
    total_keywords: int
    keyword_coverage: float


class AnswerScores(BaseModel):
    feedback: str
    accuracy: float
    completeness: float
    relevance: float


class EvaluationCase(BaseModel):
    index: int
    question: str
    category: str
    keywords: list[str]
    reference_answer: str
    generated_answer: str | None = None
    sources: list[Source] = Field(default_factory=list)
    retrieval: RetrievalScores | None = None
    answer: AnswerScores | None = None
    error: str | None = None
    retryable: bool = False


class EvaluationDataset(BaseModel):
    name: str
    total_questions: int
    evaluated_questions: int


class EvaluationSummary(BaseModel):
    mrr: float
    ndcg: float
    keyword_coverage: float
    accuracy: float
    completeness: float
    relevance: float


class EvaluationResult(BaseModel):
    created_at: datetime
    duration_seconds: float
    dataset: EvaluationDataset
    summary: EvaluationSummary | None
    cases: list[EvaluationCase]


class EvaluationState(BaseModel):
    status: Literal["idle", "running", "complete", "error"] = "idle"
    completed: int = 0
    total: int = 0
    error: str | None = None
    result: EvaluationResult | None = None


_lock = threading.Lock()
_state: EvaluationState | None = None
_tasks: set[asyncio.Task] = set()


def _get_state() -> EvaluationState:
    global _state
    if _state is None:
        _state = EvaluationState()
        # A checkpoint represents an interrupted or incomplete run. The last
        # fully successful result remains untouched on disk in latest.json.
        if CHECKPOINT_FILE.exists():
            try:
                checkpoint = json.loads(CHECKPOINT_FILE.read_text(encoding="utf-8"))
                result = EvaluationResult.model_validate(checkpoint["result"])
                _state = EvaluationState(
                    status="error", completed=len(result.cases), total=checkpoint["total"], result=result,
                    error="The previous evaluation did not finish. Run again to resume compatible progress or start a fresh run if the configuration changed.",
                )
            except (OSError, ValueError, KeyError, TypeError):
                logger.warning("Could not load the evaluation checkpoint")
        if _state.result is None and RESULTS_FILE.exists():
            try:
                result = EvaluationResult.model_validate_json(RESULTS_FILE.read_text(encoding="utf-8"))
                failures = sum(case.error is not None or case.answer is None or case.retrieval is None for case in result.cases)
                _state = EvaluationState(
                    status="error" if failures else "complete", completed=len(result.cases), total=len(result.cases), result=result,
                    error=(f"The saved evaluation contains {failures} failed questions. Run again to evaluate the dataset." if failures else None),
                )
            except (OSError, ValueError):
                logger.warning("Could not load the saved evaluation result")
    return _state


def _source(chunk: Any) -> Source:
    metadata = dict(chunk.metadata or {})
    if isinstance(metadata.get("source"), str):
        # Documents are saved with local paths; expose only the knowledge-base-relative name.
        path = Path(metadata["source"])
        try:
            root = Path(__file__).resolve().parent.parent / "knowledge-base"
            metadata["source"] = str(path.resolve().relative_to(root))
        except (ValueError, OSError):
            metadata["source"] = path.name
    return Source(content=chunk.page_content, metadata=metadata)


def _provider_status(exc: Exception) -> int | None:
    response = getattr(exc, "response", None)
    status = getattr(exc, "status_code", None) or getattr(response, "status_code", None)
    return status if isinstance(status, int) else None


def _transient(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    if isinstance(code, str) and code.lower() in {"insufficient_quota", "billing_hard_limit_reached"}:
        return False
    status = _provider_status(exc)
    if status is not None:
        return status in (408, 409, 429) or status >= 500
    return isinstance(exc, (TimeoutError, ConnectionError)) or type(exc).__name__ in {
        "APIConnectionError", "APITimeoutError", "TimeoutException", "ConnectError",
        "ReadTimeout", "WriteTimeout", "RemoteProtocolError", "ServiceUnavailableError",
    }


def _retry_delay(exc: Exception, attempt: int) -> float:
    # Providers may send Retry-After as seconds or an HTTP date.
    delay = max(float(2 ** attempt), 20.0 if _provider_status(exc) == 429 else 0.0)
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) or getattr(exc, "headers", None) or {}
    lowered = {str(key).lower(): value for key, value in headers.items()}
    value = lowered.get("retry-after")
    if value is not None:
        try:
            delay = max(delay, float(value))
        except (TypeError, ValueError):
            try:
                retry_at = parsedate_to_datetime(str(value))
                if retry_at.tzinfo is None:
                    retry_at = retry_at.replace(tzinfo=timezone.utc)
                delay = max(delay, (retry_at - datetime.now(timezone.utc)).total_seconds())
            except (TypeError, ValueError, OverflowError):
                pass
    for header in ("x-ratelimit-reset-tokens", "x-ratelimit-reset-requests"):
        value = lowered.get(header)
        if value is None:
            continue
        # Providers may return durations such as 15.344s, 250ms, or 1m2s.
        matches = re.findall(r"(\d+(?:\.\d+)?)(ms|s|m|h)", str(value).lower())
        if matches:
            units = {"ms": 0.001, "s": 1, "m": 60, "h": 3600}
            delay = max(delay, sum(float(number) * units[unit] for number, unit in matches))
    return min(MAX_RETRY_DELAY, delay)


def _evaluate_with_retries(test: Any, evaluate_answer: Any, index: int) -> tuple:
    for attempt in range(1, MAX_CASE_ATTEMPTS + 1):
        try:
            return evaluate_answer(test)
        except Exception as exc:
            status = _provider_status(exc)
            if attempt == MAX_CASE_ATTEMPTS or not _transient(exc):
                logger.warning("Evaluation case %s failed (type=%s, status=%s)", index, type(exc).__name__, status)
                raise
            delay = _retry_delay(exc, attempt)
            logger.warning("Evaluation case %s retrying (type=%s, status=%s, wait=%.1fs)",
                           index, type(exc).__name__, status, delay)
            time.sleep(delay)
    raise RuntimeError("Evaluation retry loop ended unexpectedly")


def _summary(cases: list[EvaluationCase]) -> EvaluationSummary | None:
    successful = [case for case in cases if case.retrieval is not None and case.answer is not None]
    if not successful:
        return None
    n = len(successful)
    return EvaluationSummary(
        mrr=sum(case.retrieval.mrr for case in successful) / n,
        ndcg=sum(case.retrieval.ndcg for case in successful) / n,
        keyword_coverage=sum(case.retrieval.keyword_coverage for case in successful) / n,
        accuracy=sum(case.answer.accuracy for case in successful) / n,
        completeness=sum(case.answer.completeness for case in successful) / n,
        relevance=sum(case.answer.relevance for case in successful) / n,
    )


def _checkpoint_key(tests: list, limit: int) -> str:
    answer = importlib.import_module("answer")
    eval_module = importlib.import_module("evaluation.eval")
    payload = {
        "dataset": [test.model_dump(mode="json") for test in tests], "limit": limit,
        "collection_id": str(answer.collection.id), "collection_count": answer.collection.count(),
        "chat_model": answer.MODEL, "embedding_model": answer.embedding_model,
        "evaluation_model": eval_module.MODEL,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _checkpoint(result: EvaluationResult, key: str, total: int, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    payload = {"key": key, "total": total, "result": result.model_dump(mode="json")}
    temp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(temp, path)


def _evaluate(limit: int, *, checkpoint_path: Path | None = None) -> EvaluationResult:
    # Import lazily: reading a previous result does not require API credentials or a vector DB.
    from evaluation.eval import calculate_mrr, calculate_ndcg, evaluate_answer

    tests = load_tests()
    selected = tests[:limit]
    if not selected:
        raise ValueError("The evaluation dataset is empty")
    started = time.monotonic()
    previous_duration = 0.0
    by_index: dict[int, EvaluationCase] = {}
    key = _checkpoint_key(tests, len(selected)) if checkpoint_path is not None else ""
    if checkpoint_path is not None and checkpoint_path.exists():
        try:
            saved = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            if saved.get("key") == key:
                previous = EvaluationResult.model_validate(saved["result"])
                previous_duration = previous.duration_seconds
                by_index = {case.index: case for case in previous.cases
                            if 0 <= case.index < len(selected) and case.retrieval is not None and case.answer is not None}
                logger.info("Resuming evaluation with %s completed questions", len(by_index))
            else:
                archive = checkpoint_path.with_name(f"{checkpoint_path.stem}-archive-{uuid4().hex}.json")
                shutil.copy2(checkpoint_path, archive)
                logger.info("Archived an incompatible evaluation checkpoint before starting fresh")
        except (OSError, ValueError, KeyError, TypeError):
            logger.warning("Could not load or archive evaluation checkpoint")
            raise
    with _lock:
        _get_state().completed = len(by_index)

    def current_result() -> EvaluationResult:
        cases = [by_index[index] for index in sorted(by_index)]
        return EvaluationResult(
            created_at=datetime.now(timezone.utc), duration_seconds=previous_duration + time.monotonic() - started,
            dataset=EvaluationDataset(name=Path(TEST_FILE).name, total_questions=len(tests),
                                      evaluated_questions=sum(case.retrieval is not None and case.answer is not None for case in cases)),
            summary=_summary(cases), cases=cases,
        )

    # Persist immediately, so even a run interrupted before its first answer can be resumed.
    if checkpoint_path is not None:
        _checkpoint(current_result(), key, len(selected), checkpoint_path)
    # Give transient failures one further pass after the rest of the dataset.
    for pass_number in range(2):
        for index, test in enumerate(selected):
            previous_case = by_index.get(index)
            if previous_case is not None and (previous_case.answer is not None or not previous_case.retryable):
                continue
            case = EvaluationCase(index=index, question=test.question, category=test.category,
                                  keywords=test.keywords, reference_answer=test.reference_answer)
            try:
                answer_scores, generated_answer, chunks = _evaluate_with_retries(test, evaluate_answer, index)
                scores = [calculate_mrr(keyword, chunks) for keyword in test.keywords]
                count = len(test.keywords)
                found = sum(score > 0 for score in scores)
                case.retrieval = RetrievalScores(
                    mrr=sum(scores) / count if count else 0.0,
                    ndcg=sum(calculate_ndcg(keyword, chunks) for keyword in test.keywords) / count if count else 0.0,
                    keywords_found=found, total_keywords=count,
                    keyword_coverage=found / count * 100 if count else 0.0,
                )
                case.answer = AnswerScores.model_validate(answer_scores.model_dump())
                case.generated_answer = generated_answer
                case.sources = [_source(chunk) for chunk in chunks]
            except Exception as exc:
                # Never send provider response bodies, stack traces, or credentials to the browser.
                status = _provider_status(exc)
                case.retryable = _transient(exc)
                if status == 429:
                    case.error = "The provider rate limit was reached. Run again to retry this question."
                else:
                    case.error = "This question could not be evaluated. Check server logs and run again to retry."
            by_index[index] = case
            result = current_result()
            if checkpoint_path is not None:
                _checkpoint(result, key, len(selected), checkpoint_path)
            with _lock:
                state = _get_state()
                state.completed = len(by_index)
                state.result = result
        if not any(case.error and case.retryable for case in by_index.values()):
            break
    return current_result()


def _save(result: EvaluationResult) -> None:
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    temp = RESULTS_FILE.with_suffix(".tmp")
    temp.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    os.replace(temp, RESULTS_FILE)


async def _run(limit: int) -> None:
    try:
        result = await asyncio.to_thread(_evaluate, limit, checkpoint_path=CHECKPOINT_FILE)
        failed = len(result.cases) - result.dataset.evaluated_questions
        if failed:
            with _lock:
                state = _get_state()
                state.result = result
                state.status = "error"
                state.error = (f"{failed} of {len(result.cases)} questions could not be evaluated. "
                               "Run again to retry failed questions; summary scores include successful questions only.")
            return
        await asyncio.to_thread(_save, result)
        CHECKPOINT_FILE.unlink(missing_ok=True)
        with _lock:
            state = _get_state()
            state.result = result
            state.status = "complete"
    except Exception:
        logger.exception("Evaluation run failed")
        with _lock:
            state = _get_state()
            state.status = "error"
            state.error = "The evaluation could not be completed. Check the server logs and run again to resume."


@router.get("", response_model=EvaluationState)
def get_evaluation() -> EvaluationState:
    with _lock:
        return _get_state().model_copy(deep=True)


def _knowledge_base_has_documents() -> bool:
    # Count locally before starting a potentially expensive provider-backed run.
    from answer import collection
    return collection.count() > 0


@router.post("/run", response_model=EvaluationState, status_code=202)
async def run_evaluation(request: EvaluationRequest) -> EvaluationState:
    try:
        dataset_size = len(load_tests())
        total = min(request.limit, dataset_size) if request.limit is not None else dataset_size
    except (OSError, ValueError):
        raise HTTPException(status_code=503, detail="The evaluation dataset could not be loaded.")
    if not total:
        raise HTTPException(status_code=503, detail="The evaluation dataset is empty.")
    try:
        has_documents = await asyncio.to_thread(_knowledge_base_has_documents)
    except Exception:
        raise HTTPException(status_code=503, detail="The knowledge base could not be checked. Check the server configuration.")
    if not has_documents:
        raise HTTPException(status_code=503, detail="The knowledge base is empty. Run ingestion before starting evaluation.")
    with _lock:
        state = _get_state()
        if state.status == "running":
            raise HTTPException(status_code=409, detail="An evaluation is already running.")
        state.status = "running"
        state.completed = 0
        state.total = total
        state.error = None
        snapshot = state.model_copy(deep=True)
    task = asyncio.create_task(_run(total))
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)
    return snapshot
