"""API contract checks without external provider calls."""

import sys
import types
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from backend.app import app
from backend import evaluation


class APITests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.addCleanup(self.client.close)
        self.fake_answer = types.ModuleType("answer")
        self.fake_answer.collection = Mock()
        self.fake_answer.collection.count.return_value = 1
        self.fake_answer.answer_question = Mock(return_value=(
            "Avery Lancaster founded Insurellm.",
            [types.SimpleNamespace(page_content="Avery founded Insurellm.", metadata={
                "source": "/private/path/knowledge-base/company/about.md", "type": "company"
            })],
        ))
        self.module_patch = patch.dict(sys.modules, {"answer": self.fake_answer})
        self.module_patch.start()
        self.addCleanup(self.module_patch.stop)

    def test_chat_passes_history_and_returns_retrieved_sources(self):
        history = [{"role": "user", "content": "Tell me about the company"},
                   {"role": "assistant", "content": "What would you like to know?"}]
        response = self.client.post("/api/chat", json={"question": " Who founded it? ", "history": history})
        self.assertEqual(response.status_code, 200)
        self.fake_answer.answer_question.assert_called_once_with("Who founded it?", history)
        self.assertEqual(response.json()["sources"][0]["metadata"]["source"], "knowledge-base/company/about.md")

    def test_chat_rejects_invalid_requests(self):
        for payload in [{"question": "  "}, {"question": "Hi", "history": [{"role": "system", "content": "x"}]}]:
            with self.subTest(payload=payload):
                self.assertEqual(self.client.post("/api/chat", json=payload).status_code, 422)

    def test_chat_reports_empty_database(self):
        self.fake_answer.collection.count.return_value = 0
        response = self.client.post("/api/chat", json={"question": "Hi"})
        self.assertEqual(response.status_code, 503)
        self.assertIn("ingested", response.json()["detail"])
        self.fake_answer.answer_question.assert_not_called()

    def test_chat_hides_provider_error(self):
        self.fake_answer.answer_question.side_effect = RuntimeError("secret internal provider details")
        with self.assertLogs("backend.app", level="ERROR"):
            response = self.client.post("/api/chat", json={"question": "Hi"})
        self.assertEqual(response.status_code, 502)
        self.assertNotIn("secret internal", response.text)

    def test_health_and_evaluation_empty_state(self):
        with patch.object(evaluation, "_state", evaluation.EvaluationState()):
            self.assertEqual(self.client.get("/api/health").json(), {"status": "ok"})
            result = self.client.get("/api/evaluation")
            self.assertEqual(result.status_code, 200)
            self.assertEqual(result.json()["status"], "idle")
            self.assertIsNone(result.json()["result"])

    def test_evaluation_validates_limit_and_checks_for_documents(self):
        self.assertEqual(self.client.post("/api/evaluation/run", json={"limit": 151}).status_code, 422)
        self.fake_answer.collection.count.return_value = 0
        response = self.client.post("/api/evaluation/run", json={"limit": 1})
        self.assertEqual(response.status_code, 503)
        self.assertIn("empty", response.json()["detail"])


class EvaluationServiceTests(unittest.TestCase):
    def test_evaluation_uses_actual_case_data_and_excludes_failures(self):
        from evaluation.test import TestQuestion

        cases = [TestQuestion(question="Who founded Insurellm?", keywords=["Avery"],
                              reference_answer="Avery Lancaster", category="direct_fact"),
                 TestQuestion(question="Another question", keywords=["missing"],
                              reference_answer="Reference", category="direct_fact")]
        chunk = types.SimpleNamespace(page_content="Founded by Avery Lancaster", metadata={
            "source": "/private/path/knowledge-base/company/about.md", "type": "company"})
        scores = types.SimpleNamespace(model_dump=lambda: {"feedback": "Good", "accuracy": 5,
                                                           "completeness": 4, "relevance": 5})
        fake_eval = types.ModuleType("evaluation.eval")
        fake_eval.calculate_mrr = lambda keyword, chunks: 1.0 if keyword in chunks[0].page_content else 0.0
        fake_eval.calculate_ndcg = fake_eval.calculate_mrr
        fake_eval.evaluate_answer = Mock(side_effect=[(scores, "Avery Lancaster", [chunk]), RuntimeError("provider failure")])
        with patch.dict(sys.modules, {"evaluation.eval": fake_eval}), \
             patch.object(evaluation, "load_tests", return_value=cases), \
             patch.object(evaluation, "_state", evaluation.EvaluationState(status="running")):
            result = evaluation._evaluate(2)
        self.assertEqual(result.dataset.evaluated_questions, 1)
        self.assertEqual(result.summary.accuracy, 5)
        self.assertEqual(result.summary.keyword_coverage, 100)
        self.assertEqual(result.cases[0].generated_answer, "Avery Lancaster")
        self.assertEqual(result.cases[0].sources[0].metadata["source"], "about.md")
        self.assertIsNotNone(result.cases[1].error)
        self.assertNotIn("provider failure", result.cases[1].error)


if __name__ == "__main__":
    unittest.main()
