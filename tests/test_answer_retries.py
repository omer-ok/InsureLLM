"""Retry behavior for provider rate limits without external API calls."""

import importlib
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch


class ProviderError(Exception):
    def __init__(self, message="rate limited", status=429, headers=None):
        super().__init__(message)
        self.status_code = status
        self.response = SimpleNamespace(headers=headers or {})


class AnswerRetryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Avoid opening the user's live database or requiring credentials on import.
        with patch("chromadb.PersistentClient"), patch("openai.OpenAI"):
            cls.answer = importlib.import_module("answer")

    def test_final_answer_retries_provider_without_retrieving_again(self):
        chunk = self.answer.Result(page_content="Avery founded the company.", metadata={"source": "about.md"})
        response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Avery"))])
        with patch.object(self.answer, "fetch_context", return_value=[chunk]) as retrieve, \
             patch.object(self.answer.openai.chat.completions, "create", side_effect=[ProviderError(headers={"retry-after": "2"}), response]) as call, \
             patch.object(self.answer.time, "sleep") as sleep:
            answer, result = self.answer.answer_question("Who founded it?")
        self.assertEqual(answer, "Avery")
        self.assertEqual(result, [chunk])
        self.assertEqual(retrieve.call_count, 1)
        self.assertEqual(call.call_count, 2)
        sleep.assert_called_once_with(3.0)

    def test_rerank_uses_openai_structured_output(self):
        chunks = [self.answer.Result(page_content=text, metadata={"source": "about.md"}) for text in ("first", "second")]
        response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed=self.answer.RankOrder(order=[2, 1])))])
        with patch.object(self.answer.openai.chat.completions, "parse", return_value=response) as parse:
            self.assertEqual(self.answer.rerank("Which?", chunks), list(reversed(chunks)))
        self.assertEqual(parse.call_args.kwargs["model"], self.answer.MODEL)
        self.assertIs(parse.call_args.kwargs["response_format"], self.answer.RankOrder)

    def test_invalid_ranking_keeps_all_retrieved_chunks(self):
        chunks = [self.answer.Result(page_content=text, metadata={"source": "about.md"}) for text in ("first", "second")]
        response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed=self.answer.RankOrder(order=[1, 1])))])
        with patch.object(self.answer.openai.chat.completions, "parse", return_value=response), self.assertLogs(self.answer.logger, level="WARNING"):
            self.assertEqual(self.answer.rerank("Which?", chunks), chunks)

    def test_incomplete_ranking_keeps_valid_order_and_restores_omissions(self):
        chunks = [self.answer.Result(page_content=text, metadata={"source": "about.md"}) for text in ("first", "second", "third")]
        response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed=self.answer.RankOrder(order=[2, 2, 99])))])
        with patch.object(self.answer.openai.chat.completions, "parse", return_value=response), self.assertLogs(self.answer.logger, level="WARNING"):
            self.assertEqual(self.answer.rerank("Which?", chunks), [chunks[1], chunks[0], chunks[2]])

    def test_provider_reset_and_default_delays(self):
        self.assertEqual(self.answer._rate_limit_wait(ProviderError("Please try again in 1m11.5s.")), 71.5)
        self.assertEqual(self.answer._rate_limit_wait(ProviderError("Rate limit reached")), 60.0)
        self.assertEqual(self.answer._rate_limit_wait(ProviderError(headers={"retry-after-ms": "500"})), .5)

    def test_non_rate_errors_and_long_quota_reset_are_not_retried(self):
        for error in [ProviderError("authentication failed", status=401),
                      ProviderError("Please try again in 5m2s"),
                      ProviderError("insufficient_quota")]:
            with self.subTest(error=str(error)):
                call = Mock(side_effect=error)
                with patch.object(self.answer.time, "sleep") as sleep:
                    with self.assertRaises(ProviderError):
                        self.answer._call_with_rate_limit_retry(call)
                call.assert_called_once()
                sleep.assert_not_called()

    def test_transient_errors_retry_at_call_level(self):
        for error in (ProviderError("server error", status=503), TimeoutError("timed out"), ConnectionError("offline")):
            call = Mock(side_effect=[error, "ok"])
            with self.subTest(error=type(error).__name__), patch.object(self.answer.time, "sleep") as sleep:
                self.assertEqual(self.answer._call_with_rate_limit_retry(call), "ok")
                self.assertEqual(call.call_count, 2)
                sleep.assert_called_once_with(1)

    def test_rate_limit_attempts_are_bounded(self):
        call = Mock(side_effect=ProviderError(headers={"retry-after": "1"}))
        with patch.object(self.answer.time, "sleep") as sleep:
            with self.assertRaises(ProviderError):
                self.answer._call_with_rate_limit_retry(call)
        self.assertEqual(call.call_count, 4)
        self.assertEqual(sleep.call_count, 3)


if __name__ == "__main__":
    unittest.main()
