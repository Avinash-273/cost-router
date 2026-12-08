"""Replay the escalation decision offline at many confidence thresholds (no API calls)."""
DEFAULT_THRESHOLDS = [round(0.5 + 0.05 * i, 2) for i in range(10)]  # 0.50 .. 0.95


def sweep(rows, thresholds=None):
    """rows: records from eval/run_eval.py. Returns one dict per threshold."""
    thresholds = thresholds or DEFAULT_THRESHOLDS
    n = len(rows)
    strong_cost = sum(r["strong_cost"] for r in rows)
    strong_acc = sum(r["strong_score"] for r in rows) / n
    out = []
    for t in thresholds:
        acc = cost = esc = 0.0
        for r in rows:
            conf = r.get("cheap_conf")
            escalate = bool(r["hard_reasons"]) or conf is None or conf < t
            if escalate:
                acc += r["strong_score"]
                cost += r["cheap_cost"] + r["strong_cost"]
            else:
                acc += r["cheap_score"]
                cost += r["cheap_cost"]
            esc += escalate
        out.append({"threshold": t, "accuracy": acc / n, "escalation_rate": esc / n,
                    "routed_cost": cost, "strong_only_cost": strong_cost,
                    "strong_only_accuracy": strong_acc,
                    "savings_pct": (1 - cost / strong_cost) if strong_cost else 0.0})
    return out
