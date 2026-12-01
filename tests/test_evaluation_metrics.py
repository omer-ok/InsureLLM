"""Check the project's keyword-based retrieval metrics against known ranks."""

import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from evaluation.eval import calculate_mrr, calculate_ndcg, evaluate_retrieval
from evaluation.test import TestQuestion


class RetrievalMetricTests(unittest.TestCase):
    def test_reciprocal_rank_and_ndcg(self):
        chunks = [SimpleNamespace(page_content=text) for text in ["none", "Alpha", "alpha", "other"]]
        self.assertAlmostEqual(calculate_mrr("ALPHA", chunks), 1 / 2)
        self.assertEqual(calculate_mrr("missing", chunks), 0)
        expected = (1 / math.log2(3) + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
        self.assertAlmostEqual(calculate_ndcg("alpha", chunks), expected)
        self.assertEqual(calculate_ndcg("missing", chunks), 0)

    def test_per_question_averages_keywords_and_coverage(self):
        test = TestQuestion(question="Example", keywords=["alpha", "beta", "missing"],
                            reference_answer="Example", category="test")
        chunks = [SimpleNamespace(page_content="alpha"), SimpleNamespace(page_content="beta")]
        with patch("evaluation.eval.fetch_context", return_value=chunks):
            result = evaluate_retrieval(test)
        self.assertAlmostEqual(result.mrr, (1 + 0.5 + 0) / 3)
        self.assertAlmostEqual(result.ndcg, (1 + 1 / math.log2(3) + 0) / 3)
        self.assertEqual(result.keywords_found, 2)
        self.assertEqual(result.total_keywords, 3)
        self.assertAlmostEqual(result.keyword_coverage, 200 / 3)


if __name__ == "__main__":
    unittest.main()
