import json
import os
import unittest

from router.scoring import score
from router.sweep import sweep

HERE = os.path.dirname(os.path.abspath(__file__))


class TestScoring(unittest.TestCase):
    def test_exact_label(self):
        self.assertEqual(score({"expected": "billing"}, " Billing "), 1.0)
        self.assertEqual(score({"expected": "billing"}, "technical"), 0.0)

    def test_extraction_partial_and_null(self):
        item = {"expected": {"a": "x", "b": None}}
        self.assertEqual(score(item, {"a": "x", "b": None}), 1.0)
        self.assertEqual(score(item, {"a": "x", "b": "oops"}), 0.5)
        self.assertEqual(score(item, "not a dict"), 0.0)

    def test_contains_any_and_not_found(self):
        self.assertEqual(score({"expected_contains": ["1889"]}, "In 1889."), 1.0)
        self.assertEqual(score({"expected_any": ["no", "not"]}, "It is excluded, so no."), 1.0)
        self.assertEqual(score({"expected_not_found": True}, "NOT_FOUND"), 1.0)
        self.assertEqual(score({"expected_not_found": True}, "Gustave Eiffel"), 0.0)

    def test_testset_is_valid(self):
        with open(os.path.join(HERE, "..", "eval", "testset.json"), encoding="utf-8") as f:
            items = json.load(f)
        self.assertGreaterEqual(len(items), 20)
        self.assertEqual({i["task"] for i in items},
                         {"classification", "extraction", "summarisation", "qa"})


class TestSweep(unittest.TestCase):
    ROWS = [
        {"cheap_conf": 0.9, "hard_reasons": [], "cheap_score": 1, "strong_score": 1, "cheap_cost": 1, "strong_cost": 4},
        {"cheap_conf": 0.6, "hard_reasons": [], "cheap_score": 0, "strong_score": 1, "cheap_cost": 1, "strong_cost": 4},
    ]

    def test_higher_threshold_escalates_more(self):
        out = {r["threshold"]: r for r in sweep(self.ROWS, [0.5, 0.7, 0.95])}
        self.assertEqual(out[0.5]["escalation_rate"], 0.0)
        self.assertEqual(out[0.7]["escalation_rate"], 0.5)
        self.assertEqual(out[0.95]["escalation_rate"], 1.0)
        self.assertEqual(out[0.7]["accuracy"], 1.0)   # the weak cheap answer got escalated
        self.assertEqual(out[0.5]["accuracy"], 0.5)
        self.assertGreater(out[0.5]["savings_pct"], out[0.95]["savings_pct"])


if __name__ == "__main__":
    unittest.main()
