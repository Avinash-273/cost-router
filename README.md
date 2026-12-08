# Cost-Aware Multi-Model Router

Route every request to the cheapest model that can actually handle it. A fast, low-cost model (Claude Haiku)
answers first; if its answer looks unreliable, the request is escalated to a stronger model (Claude Sonnet),
and the reason is logged. A Streamlit dashboard shows which model handled each request, cost per request,
cumulative savings versus always using the strong model, and accuracy on a 24-input held-out test set.

```
User task -> [pre-check] -> Haiku -> [confidence + validation checks] -- pass --> answer
                 |                               |
                 +---- flagged complex ----------+-- fail --> Sonnet --> answer
                         every request is logged to SQLite -> Streamlit dashboard
```

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                 # then put your ANTHROPIC_API_KEY in .env
streamlit run app.py
```

No API key yet? Set `PROVIDER=mock` in `.env` to explore the UI with fake answers.
Want to develop for free? Install [Ollama](https://ollama.com), run `ollama pull llama3.2:3b` and
`ollama pull qwen2.5:7b`, and set `PROVIDER=ollama` (uses virtual prices so the cost maths still works).
Do your final evaluation with `PROVIDER=anthropic`.

## Pricing: check before you trust the cost numbers

`router/config.py` ships default prices (USD per 1M tokens) of Haiku $1 in / $5 out and Sonnet $3 in / $15 out.
These are assumptions. Check Anthropic's pricing page and override them in `.env`
(`CHEAP_PRICE_IN`, `CHEAP_PRICE_OUT`, `STRONG_PRICE_IN`, `STRONG_PRICE_OUT`).
Model IDs default to `claude-haiku-5-5` and `claude-sonnet-5-5` (override with `CHEAP_MODEL` / `STRONG_MODEL`).

## How escalation works

Self-reported confidence is unreliable on its own, so several independent signals are combined.
Any one of them triggers escalation, and its name is logged as the reason:

| Signal | Meaning |
|---|---|
| `user_flagged_complex`, `input_too_long` | Pre-check, so the cheap model is skipped and no money is wasted |
| `low_confidence(x)` | Self-reported confidence below the threshold |
| `model_flagged_complex` | The cheap model says the task is complex |
| `invalid_json`, `missing_confidence` | Output unusable |
| `label_not_in_allowed_set` | Classification outside the allowed labels |
| `extraction_schema_mismatch` | Extracted keys differ from the requested fields |
| `qa_not_found` | Cheap model could not answer; the strong model double-checks |
| `summary_too_short` | Degenerate summary |
| `inconsistent_samples` | Optional: two Haiku samples disagree (`SELF_CONSISTENCY=1`) |
| `cheap_model_error(...)` | Cheap model failed or was rate limited; fall back to the strong model |

**Honest cost accounting:** an escalated request pays for both models, so its savings can be negative.
Savings are measured against what the strong model alone would have cost. For escalated requests that is
exact (the strong call really happened). For non-escalated requests it is an estimate from the cheap call's
token counts. Cache hits cost $0 and count as zero savings.

## Evaluation

```bash
python eval/run_eval.py          # runs cheap + strong on all 24 test items, writes eval/results.json
python eval/threshold_sweep.py   # replays escalation at thresholds 0.50-0.95 (no API calls)
```

`eval/run_eval.py` runs both models once per item and derives the routed outcome from the cheap result
(identical to the live router at temperature 0), so you get routed vs cheap-only vs strong-only accuracy
from 48 API calls. The sweep does not include the optional self-consistency check.
Scoring is deterministic (exact label, per-field extraction match, keyword checks), with no judge model.
Edit `eval/testset.json` to add your own items; keep at least 20.

### Results (fill in after your run)

| Metric | Value |
|---|---|
| Routed accuracy | |
| Strong-only accuracy | |
| Escalation rate | |
| Cost saving vs strong-only | |
| Chosen threshold and why | |

## Tests

```bash
pytest -q        # uses the offline mock provider, so no API calls and no cost
```

## Project layout

```
app.py                  Streamlit UI (run task / dashboard / evaluation)
router/config.py        models, prices, thresholds (env-overridable)
router/llm.py           provider wrapper: anthropic | ollama | mock
router/prompts.py       JSON-forcing prompts for 4 task types
router/checks.py        confidence and validation signals
router/router.py        cheap-first routing and escalation
router/store.py         SQLite request log and response cache
router/scoring.py       deterministic test-set scoring
router/sweep.py         threshold replay
eval/                   testset.json, run_eval.py, threshold_sweep.py
tests/                  unit tests (no API needed)
```

## Deploy free (Streamlit Community Cloud)

Push to GitHub, create an app at share.streamlit.io pointing at `app.py`, and add `ANTHROPIC_API_KEY`
under Secrets. Note that its filesystem is ephemeral, so the SQLite log resets when the app restarts.

## Limitations

- Self-reported confidence is imperfect; the extra validation checks and optional self-consistency reduce, not remove, wrong-but-confident answers.
- A 24-item test set is small. Report results with that caveat and extend the set if you can.
- Summarisation and Q&A are scored by keyword presence, which is a coarse proxy for quality.
- Baseline cost for non-escalated requests is an estimate, not a measurement.
