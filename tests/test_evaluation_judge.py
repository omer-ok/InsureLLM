"""OpenAI structured-output evaluation without network calls."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from evaluation import eval as evaluation
from evaluation.test import TestQuestion


class JudgeTests(unittest.TestCase):
    def setUp(self):
        self.test = TestQuestion(question="Who founded Insurellm?", keywords=["Avery"],
                                 reference_answer="Avery Lancaster", category="direct_fact")
        self.chunks = [SimpleNamespace(page_content="Founded by Avery", metadata={"source": "about.md"})]

    def test_judge_uses_openai_structured_scores_and_returns_context(self):
        expected = evaluation.AnswerEval(feedback="Correct", accuracy=5, completeness=5, relevance=5)
        reply = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed=expected))])
        with patch.object(evaluation, "answer_question", return_value=("Avery Lancaster", self.chunks)), \
             patch.object(evaluation.openai.chat.completions, "parse", return_value=reply) as parse:
            scores, answer, chunks = evaluation.evaluate_answer(self.test)
        self.assertEqual(scores, expected)
        self.assertEqual(answer, "Avery Lancaster")
        self.assertIs(chunks, self.chunks)
        self.assertIs(parse.call_args.kwargs["response_format"], evaluation.AnswerEval)
        self.assertEqual(parse.call_args.kwargs["model"], evaluation.MODEL)
        self.assertIn("Avery Lancaster", parse.call_args.kwargs["messages"][1]["content"])

    def test_unparsed_judge_response_is_an_error(self):
        reply = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed=None))])
        with patch.object(evaluation, "answer_question", return_value=("A", self.chunks)), \
             patch.object(evaluation.openai.chat.completions, "parse", return_value=reply):
            with self.assertRaisesRegex(ValueError, "did not return structured scores"):
                evaluation.evaluate_answer(self.test)


if __name__ == "__main__":
    unittest.main()
