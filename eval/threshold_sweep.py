"""Replay escalation at thresholds 0.50-0.95 using eval/results.json (no API calls).

Usage:  python eval/threshold_sweep.py
Outputs a table, eval/threshold_sweep.csv and (if matplotlib is installed) eval/threshold_sweep.png.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd  # noqa: E402

from router.sweep import sweep  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
src = os.path.join(HERE, "results.json")
if not os.path.exists(src):
    sys.exit("Run `python eval/run_eval.py` first.")

df = pd.DataFrame(sweep(json.load(open(src, encoding="utf-8"))))
print(df.to_string(index=False, formatters={
    "accuracy": "{:.1%}".format, "escalation_rate": "{:.1%}".format,
    "savings_pct": "{:.1%}".format, "strong_only_accuracy": "{:.1%}".format,
    "routed_cost": "${:.5f}".format, "strong_only_cost": "${:.5f}".format}))
df.to_csv(os.path.join(HERE, "threshold_sweep.csv"), index=False)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(df.threshold, df.accuracy * 100, "o-", label="Routed accuracy (%)")
    ax.plot(df.threshold, df.savings_pct * 100, "s--", label="Cost savings vs strong-only (%)")
    ax.axhline(df.strong_only_accuracy.iloc[0] * 100, color="grey", ls=":", label="Strong-only accuracy")
    ax.set_xlabel("Confidence threshold"); ax.set_ylabel("%"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "threshold_sweep.png"), dpi=150)
    print("Saved eval/threshold_sweep.png")
except ImportError:
    print("(pip install matplotlib to also get a PNG chart)")
