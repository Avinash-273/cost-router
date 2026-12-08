"""Deterministic scoring for the held-out test set (no judge model needed)."""


def _norm(x):
    return " ".join(str(x).lower().split())


def _field_match(expected, got):
    if expected is None:
        return got is None or _norm(got) in {"", "null", "none", "n/a"}
    if got is None or _norm(got) == "":
        return False
    e, g = _norm(expected), _norm(got)
    return e == g or e in g or g in e


def score(item, answer):
    """Return a score in [0, 1] for one test item."""
    if item.get("expected_not_found"):
        return float(_norm(answer) == "not_found")
    exp = item.get("expected")
    if isinstance(exp, dict):
        if not isinstance(answer, dict):
            return 0.0  # malformed extraction gets no credit, even for null fields
        got = answer
        return sum(_field_match(v, got.get(k)) for k, v in exp.items()) / len(exp)
    if exp is not None:
        return float(_norm(answer) == _norm(exp))
    text = _norm(answer)
    if "expected_contains" in item:
        return float(all(_norm(k) in text for k in item["expected_contains"]))
    if "expected_any" in item:
        return float(any(_norm(k) in text for k in item["expected_any"]))
    raise ValueError("Test item has no expected value")
