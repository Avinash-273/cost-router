"""Confidence and validation signals. Any signal that fires triggers escalation to the strong model;
its name becomes the logged escalation reason."""
import json

from . import config


def parse_json(text):
    """Extract the first {...} block from model output; None if it is not valid JSON."""
    try:
        return json.loads(text[text.index("{"): text.rindex("}") + 1])
    except (ValueError, json.JSONDecodeError, AttributeError):
        return None


def get_confidence(parsed):
    """Return confidence as a float in [0, 1], or None if missing/invalid."""
    conf = (parsed or {}).get("confidence")
    if isinstance(conf, bool) or not isinstance(conf, (int, float)):
        return None
    if 1 < conf <= 100:  # model answered on a 0-100 scale
        conf = conf / 100
    return float(conf) if 0 <= conf <= 1 else None


def precheck(text, user_flagged_complex=False):
    """Decide BEFORE spending anything on the cheap model."""
    if user_flagged_complex:
        return "user_flagged_complex"
    if len(text.split()) > config.MAX_INPUT_WORDS_FOR_CHEAP:
        return "input_too_long"
    return None


def assess(task_type, parsed, opts, threshold=None):
    """Return a list of reasons to escalate (empty list = trust the cheap answer)."""
    threshold = config.CONFIDENCE_THRESHOLD if threshold is None else threshold
    opts = opts or {}
    if parsed is None:
        return ["invalid_json"]
    reasons = []
    conf = get_confidence(parsed)
    if conf is None:
        reasons.append("missing_confidence")
    elif conf < threshold:
        reasons.append(f"low_confidence({conf:.2f})")
    if parsed.get("complexity") == "complex":
        reasons.append("model_flagged_complex")

    ans = parsed.get("answer")
    if task_type == "classification" and ans not in opts.get("labels", []):
        reasons.append("label_not_in_allowed_set")
    if task_type == "extraction":
        if not isinstance(ans, dict) or set(ans) != set(opts.get("fields", [])):
            reasons.append("extraction_schema_mismatch")
    if task_type == "qa" and str(ans).strip() == "NOT_FOUND":
        reasons.append("qa_not_found")
    if task_type == "summarisation" and (not ans or len(str(ans)) < 20):
        reasons.append("summary_too_short")
    return reasons


def answers_agree(a, b):
    """Compare two parsed answers (used by the self-consistency check)."""
    def norm(x):
        if isinstance(x, dict):
            return {k: " ".join(str(v).lower().split()) for k, v in x.items()}
        return " ".join(str(x).lower().split())
    return norm((a or {}).get("answer")) == norm((b or {}).get("answer"))
