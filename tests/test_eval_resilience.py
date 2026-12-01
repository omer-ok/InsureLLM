"""Evaluation retries, checkpoint recovery, and result publication."""

import asyncio
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from backend.app import app

from backend import evaluation
from evaluation.test import TestQuestion


class ProviderError(Exception):
    def __init__(self, status_code, headers=None):
        self.status_code = status_code
        self.response = types.SimpleNamespace(status_code=status_code, headers=headers or {})
        super().__init__("private provider details")


def make_result(success=True):
    case = evaluation.EvaluationCase(index=0, question="Q", category="c", keywords=["word"], reference_answer="A")
    if success:
        case.answer = evaluation.AnswerScores(feedback="ok", accuracy=5, completeness=4, relevance=5)
        case.retrieval = evaluation.RetrievalScores(mrr=1, ndcg=1, keywords_found=1, total_keywords=1, keyword_coverage=100)
    else:
        case.error = "Unable to evaluate"
    return evaluation.EvaluationResult(
        created_at=evaluation.datetime.now(evaluation.timezone.utc), duration_seconds=1,
        dataset=evaluation.EvaluationDataset(name="tests.jsonl", total_questions=1, evaluated_questions=int(success)),
        summary=evaluation._summary([case]), cases=[case])


class EvaluationRetryTests(unittest.TestCase):
    def test_retry_honors_groq_reset_headers_and_limits(self):
        err = ProviderError(429, {"x-ratelimit-reset-tokens": "1m2.5s", "Retry-After": "5"})
        self.assertEqual(evaluation._retry_delay(err, 1), 62.5)
        self.assertEqual(evaluation._retry_delay(ProviderError(429, {"retry-after": "999"}), 1), 120)
        call = Mock(side_effect=[err, "success"])
        with patch.object(evaluation.time, "sleep") as sleep, self.assertLogs("backend.evaluation", level="WARNING"):
            self.assertEqual(evaluation._evaluate_with_retries(None, call, 0), "success")
        sleep.assert_called_once_with(62.5)

    def test_nontransient_errors_do_not_retry_or_leak(self):
        call = Mock(side_effect=ProviderError(401))
        with patch.object(evaluation.time, "sleep") as sleep, self.assertLogs("backend.evaluation", level="WARNING") as log:
            with self.assertRaises(ProviderError):
                evaluation._evaluate_with_retries(None, call, 0)
        self.assertEqual(call.call_count, 1)
        sleep.assert_not_called()
        self.assertNotIn("private provider details", " ".join(log.output))

    def test_checkpoint_resumes_successes_and_retries_failures(self):
        cases = [TestQuestion(question=f"question {i}", keywords=["word"], reference_answer="A", category="c") for i in range(3)]
        chunk = types.SimpleNamespace(page_content="word", metadata={"source": "about.md"})
        score = types.SimpleNamespace(model_dump=lambda: {"feedback": "ok", "accuracy": 5, "completeness": 4, "relevance": 5})
        fake = types.ModuleType("evaluation.eval")
        fake.calculate_mrr = lambda keyword, chunks: 1.0
        fake.calculate_ndcg = lambda keyword, chunks: 1.0
        fake.evaluate_answer = Mock(side_effect=[(score, "a0", [chunk]), ProviderError(401), (score, "a2", [chunk])])
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {"evaluation.eval": fake}), \
             patch.object(evaluation, "load_tests", return_value=cases), \
             patch.object(evaluation, "_checkpoint_key", return_value="dataset-model-db"), \
             patch.object(evaluation, "_state", evaluation.EvaluationState(status="running")), \
             self.assertLogs("backend.evaluation", level="WARNING"):
            path = Path(tmp) / "checkpoint.json"
            first = evaluation._evaluate(3, checkpoint_path=path)
            self.assertEqual(first.dataset.evaluated_questions, 2)
            self.assertIsNotNone(first.cases[1].error)
            saved = json.loads(path.read_text())
            self.assertEqual(len(saved["result"]["cases"]), 3)
            fake.evaluate_answer.reset_mock(side_effect=True)
            fake.evaluate_answer.return_value = (score, "a1", [chunk])
            second = evaluation._evaluate(3, checkpoint_path=path)
            self.assertEqual(fake.evaluate_answer.call_count, 1)
            self.assertEqual(fake.evaluate_answer.call_args.args[0].question, "question 1")
            self.assertEqual(second.dataset.evaluated_questions, 3)
            self.assertEqual([case.generated_answer for case in second.cases], ["a0", "a1", "a2"])
            self.assertEqual(second.summary.mrr, 1)

    def test_changed_configuration_archives_checkpoint_and_starts_fresh(self):
        test = TestQuestion(question="new question", keywords=["word"], reference_answer="a", category="c")
        chunk = types.SimpleNamespace(page_content="word", metadata={"source": "about.md"})
        score = types.SimpleNamespace(model_dump=lambda: {"feedback": "ok", "accuracy": 5, "completeness": 4, "relevance": 5})
        fake = types.ModuleType("evaluation.eval")
        fake.calculate_mrr = fake.calculate_ndcg = lambda keyword, chunks: 1
        fake.evaluate_answer = Mock(return_value=(score, "new answer", [chunk]))
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {"evaluation.eval": fake}), \
             patch.object(evaluation, "load_tests", return_value=[test]), \
             patch.object(evaluation, "_checkpoint_key", return_value="new-model"), \
             patch.object(evaluation, "_state", evaluation.EvaluationState(status="running")):
            path = Path(tmp) / "checkpoint.json"
            evaluation._checkpoint(make_result(), "old-model", 1, path)
            old_content = path.read_text()
            result = evaluation._evaluate(1, checkpoint_path=path)
            archives = list(Path(tmp).glob("checkpoint-archive-*.json"))
            self.assertEqual(len(archives), 1)
            self.assertEqual(archives[0].read_text(), old_content)
            self.assertEqual(result.cases[0].generated_answer, "new answer")
            fake.evaluate_answer.assert_called_once()

    def test_transient_failure_gets_second_pass(self):
        test = TestQuestion(question="q", keywords=["word"], reference_answer="a", category="c")
        chunk = types.SimpleNamespace(page_content="word", metadata={"source": "about.md"})
        score = types.SimpleNamespace(model_dump=lambda: {"feedback": "ok", "accuracy": 5, "completeness": 4, "relevance": 5})
        fake = types.ModuleType("evaluation.eval")
        fake.calculate_mrr = fake.calculate_ndcg = lambda keyword, chunks: 1
        fake.evaluate_answer = Mock(side_effect=[ProviderError(429)] * evaluation.MAX_CASE_ATTEMPTS + [(score, "ok", [chunk])])
        with patch.dict(sys.modules, {"evaluation.eval": fake}), patch.object(evaluation, "load_tests", return_value=[test]), \
             patch.object(evaluation.time, "sleep"), patch.object(evaluation, "_state", evaluation.EvaluationState(status="running")), \
             self.assertLogs("backend.evaluation", level="WARNING"):
            result = evaluation._evaluate(1)
        self.assertEqual(result.dataset.evaluated_questions, 1)
        self.assertEqual(fake.evaluate_answer.call_count, evaluation.MAX_CASE_ATTEMPTS + 1)


class EvaluationAPITests(unittest.TestCase):
    def test_default_run_selects_entire_dataset(self):
        async def fake_run(_limit):
            return None
        with TestClient(app) as client, \
             patch.object(evaluation, "_state", evaluation.EvaluationState()), \
             patch.object(evaluation, "load_tests", return_value=[object()] * 150), \
             patch.object(evaluation, "_knowledge_base_has_documents", return_value=True), \
             patch.object(evaluation, "_run", side_effect=fake_run):
            response = client.post("/api/evaluation/run", json={})
        self.assertEqual(response.status_code, 202)
        self.assertEqual(response.json()["total"], 150)
        self.assertEqual(response.json()["status"], "running")

    def test_interrupted_run_is_visible_after_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "checkpoint.json"
            evaluation._checkpoint(make_result(False), "test-key", 150, checkpoint)
            with patch.object(evaluation, "_state", None), \
                 patch.object(evaluation, "CHECKPOINT_FILE", checkpoint), \
                 patch.object(evaluation, "RESULTS_FILE", Path(tmp) / "missing.json"):
                state = evaluation._get_state()
            self.assertEqual(state.status, "error")
            self.assertEqual(state.total, 150)
            self.assertEqual(len(state.result.cases), 1)
            self.assertIn("resume", state.error)


class EvaluationPublicationTests(unittest.IsolatedAsyncioTestCase):
    async def test_failure_does_not_replace_last_complete_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            latest, checkpoint = Path(tmp) / "latest.json", Path(tmp) / "checkpoint.json"
            latest.write_text("previous successful result")
            checkpoint.write_text("checkpoint")
            state = evaluation.EvaluationState(status="running")
            with patch.object(evaluation, "RESULTS_FILE", latest), patch.object(evaluation, "CHECKPOINT_FILE", checkpoint), \
                 patch.object(evaluation, "_state", state), patch.object(evaluation, "_evaluate", return_value=make_result(False)):
                await evaluation._run(1)
            self.assertEqual(latest.read_text(), "previous successful result")
            self.assertTrue(checkpoint.exists())
            self.assertEqual(state.status, "error")
            self.assertIn("successful questions only", state.error)

    async def test_success_publishes_result_and_removes_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            latest, checkpoint = Path(tmp) / "latest.json", Path(tmp) / "checkpoint.json"
            checkpoint.write_text("checkpoint")
            state = evaluation.EvaluationState(status="running")
            with patch.object(evaluation, "RESULTS_FILE", latest), patch.object(evaluation, "CHECKPOINT_FILE", checkpoint), \
                 patch.object(evaluation, "_state", state), patch.object(evaluation, "_evaluate", return_value=make_result()):
                await evaluation._run(1)
            self.assertEqual(state.status, "complete")
            self.assertEqual(json.loads(latest.read_text())["dataset"]["evaluated_questions"], 1)
            self.assertFalse(checkpoint.exists())


if __name__ == "__main__":
    unittest.main()
