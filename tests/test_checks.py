import unittest

from router.checks import answers_agree, assess, get_confidence, parse_json, precheck


class TestChecks(unittest.TestCase):
    L = {"labels": ["billing", "technical"]}

    def test_clean_answer_is_trusted(self):
        p = {"answer": "billing", "confidence": 0.9, "complexity": "simple"}
        self.assertEqual(assess("classification", p, self.L), [])

    def test_low_confidence_escalates(self):
        p = {"answer": "billing", "confidence": 0.4, "complexity": "simple"}
        self.assertTrue(any("low_confidence" in r for r in assess("classification", p, self.L)))

    def test_threshold_override(self):
        p = {"answer": "billing", "confidence": 0.8, "complexity": "simple"}
        self.assertEqual(assess("classification", p, self.L, threshold=0.75), [])
        self.assertTrue(assess("classification", p, self.L, threshold=0.9))

    def test_bad_label_escalates(self):
        p = {"answer": "spam", "confidence": 0.99, "complexity": "simple"}
        self.assertIn("label_not_in_allowed_set", assess("classification", p, self.L))

    def test_invalid_json_escalates(self):
        self.assertEqual(assess("qa", None, {}), ["invalid_json"])

    def test_missing_confidence(self):
        self.assertIn("missing_confidence", assess("qa", {"answer": "x"}, {}))

    def test_model_flagged_complex(self):
        p = {"answer": "x", "confidence": 0.9, "complexity": "complex"}
        self.assertIn("model_flagged_complex", assess("qa", p, {}))

    def test_extraction_schema_mismatch(self):
        p = {"answer": {"a": 1}, "confidence": 0.9, "complexity": "simple"}
        self.assertIn("extraction_schema_mismatch", assess("extraction", p, {"fields": ["a", "b"]}))

    def test_qa_not_found_escalates(self):
        p = {"answer": "NOT_FOUND", "confidence": 0.9, "complexity": "simple"}
        self.assertIn("qa_not_found", assess("qa", p, {}))

    def test_summary_too_short(self):
        p = {"answer": "ok", "confidence": 0.9, "complexity": "simple"}
        self.assertIn("summary_too_short", assess("summarisation", p, {}))

    def test_parse_json_handles_fences_and_garbage(self):
        self.assertEqual(parse_json('```json\n{"a": 1}\n```'), {"a": 1})
        self.assertIsNone(parse_json("no json here"))
        self.assertIsNone(parse_json("{broken"))

    def test_confidence_normalisation(self):
        self.assertEqual(get_confidence({"confidence": 85}), 0.85)
        self.assertIsNone(get_confidence({"confidence": "high"}))
        self.assertIsNone(get_confidence({"confidence": True}))

    def test_precheck(self):
        self.assertEqual(precheck("hi", True), "user_flagged_complex")
        self.assertEqual(precheck("word " * 5000), "input_too_long")
        self.assertIsNone(precheck("short text"))

    def test_answers_agree(self):
        self.assertTrue(answers_agree({"answer": "Billing"}, {"answer": " billing "}))
        self.assertFalse(answers_agree({"answer": {"a": "1"}}, {"answer": {"a": "2"}}))


if __name__ == "__main__":
    unittest.main()
