"""Cheap-first routing with confidence checks and escalation to the strong model."""
from . import checks, config, llm, store
from .prompts import build


class RouterError(RuntimeError):
    """Raised when the strong model also fails, so no answer can be produced."""


def route(task_type, text, opts=None, flagged_complex=False, use_cache=True,
          threshold=None, self_consistency=None):
    """Run a task through the router and return a result dict (see keys at the bottom)."""
    opts = opts or {}
    threshold = config.CONFIDENCE_THRESHOLD if threshold is None else threshold
    self_consistency = config.SELF_CONSISTENCY if self_consistency is None else self_consistency
    system, user = build(task_type, text, opts)  # also validates task_type

    key = store.cache_key(task_type, text, opts, config.CHEAP_MODEL, config.STRONG_MODEL,
                          flagged_complex, threshold, self_consistency)
    if use_cache:
        hit = store.cache_get(key)
        if hit:  # repeated request: free, and not counted as savings
            hit.update(cache_hit=True, cost=0.0, baseline_cost=0.0, savings=0.0,
                       latency=0.0, escalation_reason="cache_hit", escalated=False)
            return hit

    attempts, reasons = [], []
    pre = checks.precheck(text, flagged_complex)
    if pre:
        reasons = [pre]
    else:
        try:
            first = llm.call_model(config.CHEAP_MODEL, system, user)
            attempts.append(first)
            reasons = checks.assess(task_type, checks.parse_json(first["text"]), opts, threshold)
            if not reasons and self_consistency and task_type in ("classification", "extraction"):
                second = llm.call_model(config.CHEAP_MODEL, system, user, temperature=0.8)
                attempts.append(second)
                if not checks.answers_agree(checks.parse_json(first["text"]),
                                            checks.parse_json(second["text"])):
                    reasons.append("inconsistent_samples")
        except Exception as e:  # cheap model down / rate limited: fall back to the strong model
            reasons = [f"cheap_model_error({type(e).__name__})"]

    if reasons:
        try:
            final = llm.call_model(config.STRONG_MODEL, system, user)
        except Exception as e:
            raise RouterError(f"Strong model failed: {e}") from e
        attempts.append(final)
        baseline = final["cost"]  # a Sonnet-only run would have cost exactly this
    else:
        final = attempts[0]
        baseline = llm.estimate_cost(config.STRONG_MODEL, final["in_tokens"], final["out_tokens"])

    actual = sum(a["cost"] for a in attempts)  # includes the wasted cheap attempt on escalation
    parsed = checks.parse_json(final["text"]) or {}
    answer = parsed["answer"] if "answer" in parsed else final["text"]
    result = {
        "task_type": task_type, "input": text[:500], "answer": answer,
        "confidence": checks.get_confidence(parsed), "model_used": final["model"],
        "escalated": bool(reasons), "escalation_reason": "; ".join(reasons),
        "cache_hit": False, "cost": actual, "baseline_cost": baseline,
        "savings": baseline - actual, "latency": sum(a["latency"] for a in attempts),
    }
    if use_cache:
        store.cache_put(key, result)
    return result
