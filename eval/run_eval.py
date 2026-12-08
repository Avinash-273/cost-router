"""Evaluate routing on the held-out test set.

For every item this runs BOTH models once (cheap + strong) and then derives the routed outcome
from the cheap result, because at temperature 0 that is exactly what the router would do.
Results go to eval/results.json and are used by the dashboard and threshold_sweep.py.

Usage:  python eval/run_eval.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from router import checks, config, llm  # noqa: E402
from router.prompts import build  # noqa: E402
from router.scoring import score  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def evaluate_item(it):
    system, user = build(it["task"], it["text"], it["opts"])
    row = {"task": it["task"], "input": it["text"][:80]}

    # --- cheap model
    try:
        cheap = llm.call_model(config.CHEAP_MODEL, system, user)
        parsed = checks.parse_json(cheap["text"])
        ans = (parsed or {}).get("answer")
        row.update(cheap_answer=ans, cheap_conf=checks.get_confidence(parsed),
                   cheap_cost=cheap["cost"], cheap_score=score(it, ans),
                   hard_reasons=checks.assess(it["task"], parsed, it["opts"], threshold=0.0))
    except Exception as e:
        row.update(cheap_answer=None, cheap_conf=None, cheap_cost=0.0, cheap_score=0.0,
                   hard_reasons=[f"cheap_model_error({type(e).__name__})"])

    # --- strong model (also the always-Sonnet baseline)
    strong = llm.call_model(config.STRONG_MODEL, system, user)
    s_ans = (checks.parse_json(strong["text"]) or {}).get("answer")
    row.update(strong_answer=s_ans, strong_cost=strong["cost"], strong_score=score(it, s_ans))

    # --- routed outcome at the configured threshold
    conf = row["cheap_conf"]
    escalate = bool(row["hard_reasons"]) or conf is None or conf < config.CONFIDENCE_THRESHOLD
    row["escalated"] = escalate
    row["routed_score"] = row["strong_score"] if escalate else row["cheap_score"]
    row["routed_cost"] = row["cheap_cost"] + row["strong_cost"] if escalate else row["cheap_cost"]
    return row


def main():
    items = json.load(open(os.path.join(HERE, "testset.json"), encoding="utf-8"))
    print(f"Provider={config.PROVIDER}  cheap={config.CHEAP_MODEL}  strong={config.STRONG_MODEL}  "
          f"threshold={config.CONFIDENCE_THRESHOLD}  items={len(items)}")
    rows = []
    for i, it in enumerate(items, 1):
        rows.append(evaluate_item(it))
        print(f"  [{i}/{len(items)}] {it['task']:<14} routed={rows[-1]['routed_score']:.2f} "
              f"strong={rows[-1]['strong_score']:.2f} escalated={rows[-1]['escalated']}")
    n = len(rows)
    r_cost, s_cost = sum(r["routed_cost"] for r in rows), sum(r["strong_cost"] for r in rows)
    print("\n=== RESULTS ===")
    print(f"Routed accuracy      : {sum(r['routed_score'] for r in rows) / n:.1%}")
    print(f"Strong-only accuracy : {sum(r['strong_score'] for r in rows) / n:.1%}")
    print(f"Cheap-only accuracy  : {sum(r['cheap_score'] for r in rows) / n:.1%}")
    print(f"Escalation rate      : {sum(r['escalated'] for r in rows) / n:.1%}")
    print(f"Cost routed ${r_cost:.5f} vs strong-only ${s_cost:.5f}  "
          f"(saving {1 - r_cost / s_cost:.1%})" if s_cost else "")
    json.dump(rows, open(os.path.join(HERE, "results.json"), "w", encoding="utf-8"),
              indent=2, ensure_ascii=False, default=str)
    print("Saved eval/results.json")


if __name__ == "__main__":
    main()
