from io import BytesIO
import json
import os
import tempfile
import unittest
import urllib.error
from unittest.mock import patch

os.environ["PROVIDER"] = "mock"

from router import config, llm, store  # noqa: E402
from router.router import RouterError, route  # noqa: E402

LABELS = {"labels": ["billing", "technical", "other"]}


def fake(model, system, user, max_tokens=None, temperature=0.0, *, conf=0.95, answer="billing", cost=0.001):
    text = json.dumps({"answer": answer, "confidence": conf, "complexity": "simple"})
    return {"model": model, "text": text, "in_tokens": 100, "out_tokens": 20, "cost": cost, "latency": 0.1}


class TestRouter(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.tmp.close()
        patcher = patch.dict(os.environ, {"ROUTER_DB": self.tmp.name})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(os.unlink, self.tmp.name)

    def test_confident_cheap_answer_is_not_escalated(self):
        calls = []

        def f(model, *a, **k):
            calls.append(model)
            return fake(model, *a, cost=0.0001 if model == config.CHEAP_MODEL else 0.01)
        with patch("router.llm.call_model", f):
            r = route("classification", "charged twice", LABELS, use_cache=False)
        self.assertEqual(calls, [config.CHEAP_MODEL])
        self.assertFalse(r["escalated"])
        self.assertEqual(r["model_used"], config.CHEAP_MODEL)
        self.assertGreater(r["savings"], 0)

    def test_low_confidence_escalates_and_counts_both_costs(self):
        def f(model, system, user, max_tokens=None, temperature=0.0):
            if model == config.CHEAP_MODEL:
                return fake(model, system, user, conf=0.3, cost=0.001)
            return fake(model, system, user, conf=0.97, cost=0.01)
        with patch("router.llm.call_model", f):
            r = route("classification", "hmm", LABELS, use_cache=False)
        self.assertTrue(r["escalated"])
        self.assertEqual(r["model_used"], config.STRONG_MODEL)
        self.assertIn("low_confidence", r["escalation_reason"])
        self.assertAlmostEqual(r["cost"], 0.011)       # wasted cheap attempt is included
        self.assertAlmostEqual(r["savings"], -0.001)   # honest: negative savings on escalation

    def test_user_flag_skips_cheap_model(self):
        calls = []

        def f(model, system, user, max_tokens=None, temperature=0.0):
            calls.append(model)
            return fake(model, system, user)
        with patch("router.llm.call_model", f):
            r = route("classification", "x", LABELS, flagged_complex=True, use_cache=False)
        self.assertEqual(calls, [config.STRONG_MODEL])
        self.assertEqual(r["escalation_reason"], "user_flagged_complex")

    def test_cheap_model_error_falls_back_to_strong(self):
        def f(model, system, user, max_tokens=None, temperature=0.0):
            if model == config.CHEAP_MODEL:
                raise TimeoutError("down")
            return fake(model, system, user)
        with patch("router.llm.call_model", f):
            r = route("classification", "x", LABELS, use_cache=False)
        self.assertIn("cheap_model_error", r["escalation_reason"])
        self.assertEqual(r["model_used"], config.STRONG_MODEL)

    def test_both_models_failing_raises(self):
        def f(*a, **k):
            raise TimeoutError("down")
        with patch("router.llm.call_model", f):
            with self.assertRaises(RouterError):
                route("classification", "x", LABELS, use_cache=False)

    def test_self_consistency_disagreement_escalates(self):
        seq = iter(["billing", "technical"])

        def f(model, system, user, max_tokens=None, temperature=0.0):
            if model == config.CHEAP_MODEL:
                return fake(model, system, user, answer=next(seq))
            return fake(model, system, user, answer="billing")
        with patch("router.llm.call_model", f):
            r = route("classification", "x", LABELS, use_cache=False, self_consistency=True)
        self.assertIn("inconsistent_samples", r["escalation_reason"])

    def test_cache_hit_is_free(self):
        with patch("router.llm.call_model", fake):
            first = route("classification", "same text", LABELS)
            second = route("classification", "same text", LABELS)
        self.assertFalse(first["cache_hit"])
        self.assertTrue(second["cache_hit"])
        self.assertEqual(second["cost"], 0.0)
        self.assertEqual(second["savings"], 0.0)

    def test_unknown_task_type_raises(self):
        with self.assertRaises(ValueError):
            route("poetry", "x")

    def test_log_and_load_roundtrip(self):
        with patch("router.llm.call_model", fake):
            store.log(route("classification", "hello", LABELS, use_cache=False))
            store.log(route("extraction", "hello", {"fields": ["a"]}, use_cache=False))
        df = store.load()
        self.assertEqual(len(df), 2)
        self.assertIn("escalation_reason", df.columns)

    def test_mock_provider_end_to_end(self):
        r = route("classification", "My invoice shows a billing error", LABELS, use_cache=False)
        self.assertEqual(r["answer"], "billing")
        r = route("qa", "Paris is the capital of France.", {"question": "What is the capital of France?"}, use_cache=False)
        self.assertIn("Paris", r["answer"])

    def test_google_config_defaults_present(self):
        self.assertIn("google", config._DEFAULTS)
        self.assertEqual(config._DEFAULTS["google"]["cheap"], "gemini-3.5-flash-lite")
        self.assertEqual(config._DEFAULTS["google"]["strong"], "gemini-3-flash-preview")
        self.assertIn("google", llm._PROVIDERS)

    def test_google_requires_api_key(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "", "GOOGLE_API_KEY": ""}):
            with self.assertRaises(RuntimeError):
                llm._google("gemini-4-hydrogen", "sys", "usr", 100, 0.0)

    def test_google_provider_request_and_response(self):
        captured = {}
        payload = {
            "candidates": [{
                "content": {
                    "parts": [
                        {"text": "thinking...", "thought": True},
                        {"text": '{"answer": "billing", "confidence": 0.92, "complexity": "simple"}'},
                    ]
                }
            }],
            "usageMetadata": {
                "promptTokenCount": 50,
                "candidatesTokenCount": 20,
                "thoughtsTokenCount": 10,
            },
        }

        class FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps(payload).encode()

        def fake_urlopen(req, timeout=120):
            captured["url"] = req.full_url
            captured["headers"] = {k.lower(): v for k, v in req.header_items()}
            captured["body"] = json.loads(req.data.decode())
            return FakeResp()

        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
            with patch("urllib.request.urlopen", fake_urlopen):
                text, in_t, out_t = llm._google("gemini-4-hydrogen", "sys prompt", "user prompt", 256, 0.0)

        self.assertIn("gemini-4-hydrogen:generateContent", captured["url"])
        self.assertEqual(captured["headers"]["x-goog-api-key"], "test-key")
        self.assertEqual(captured["body"]["generationConfig"]["responseMimeType"], "application/json")
        self.assertEqual(captured["body"]["systemInstruction"]["parts"][0]["text"], "sys prompt")
        self.assertEqual(json.loads(text)["answer"], "billing")
        self.assertEqual(in_t, 50)
        self.assertEqual(out_t, 30)

    def test_google_http_error_surfaces_message(self):
        err = urllib.error.HTTPError(
            "https://example.com", 400, "Bad Request", {},
            BytesIO(json.dumps({"error": {"message": "API key not valid"}}).encode()),
        )
        with patch.dict(os.environ, {"GEMINI_API_KEY": "bad-key"}):
            with patch("urllib.request.urlopen", side_effect=err):
                with self.assertRaises(RuntimeError) as ctx:
                    llm._google("gemini-4-hydrogen", "sys", "usr", 100, 0.0)
        self.assertIn("API key not valid", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
