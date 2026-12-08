"""Cost-Aware Multi-Model Router: Streamlit UI.  Run with:  streamlit run app.py"""
import json
import os

import pandas as pd
import streamlit as st

from router import config, store
from router.router import RouterError, route
from router.sweep import sweep

st.set_page_config(page_title="Cost-Aware Router", layout="wide")
st.title("Cost-Aware Multi-Model Router")
st.caption("Try the cheap model first. Escalate to the strong model only when the answer looks unreliable.")

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Settings")
    st.write(f"**Provider:** `{config.PROVIDER}`")
    st.write(f"**Cheap model:** `{config.CHEAP_MODEL}`")
    st.write(f"**Strong model:** `{config.STRONG_MODEL}`")
    threshold = st.slider("Confidence threshold", 0.50, 0.95, config.CONFIDENCE_THRESHOLD, 0.05,
                          help="Cheap answers below this confidence are escalated.")
    consistency = st.checkbox("Self-consistency check", value=config.SELF_CONSISTENCY,
                              help="Sample the cheap model twice (classification/extraction). Disagreement escalates.")
    use_cache = st.checkbox("Use response cache", value=True)
    if config.PROVIDER == "mock":
        st.warning("Mock provider: fake answers for demo only. Accuracy numbers are not meaningful.")
    if st.button("Clear request log"):
        store.clear_log()
        st.rerun()

tab_run, tab_dash, tab_eval = st.tabs(["Run a task", "Dashboard", "Evaluation"])

# ------------------------------------------------------------------ run a task
with tab_run:
    task = st.selectbox("Task type", config.TASK_TYPES)
    text = st.text_area("Input text" if task != "qa" else "Context", height=180)
    opts = {}
    if task == "classification":
        opts["labels"] = [s.strip() for s in st.text_input(
            "Labels (comma-separated)", "positive,negative,neutral").split(",") if s.strip()]
    elif task == "extraction":
        opts["fields"] = [s.strip() for s in st.text_input(
            "Fields (comma-separated)", "name,date,amount").split(",") if s.strip()]
    elif task == "summarisation":
        opts["n"] = st.slider("Max sentences", 1, 6, 3)
    else:
        opts["question"] = st.text_input("Question")
    complex_flag = st.checkbox("I know this is complex (skip the cheap model)")

    if st.button("Run", type="primary"):
        if not text.strip():
            st.error("Please enter some input text.")
        elif task == "qa" and not opts["question"].strip():
            st.error("Please enter a question.")
        elif task == "classification" and len(opts["labels"]) < 2:
            st.error("Provide at least two labels.")
        elif task == "extraction" and not opts["fields"]:
            st.error("Provide at least one field.")
        else:
            try:
                with st.spinner("Routing..."):
                    res = route(task, text, opts, complex_flag, use_cache=use_cache,
                                threshold=threshold, self_consistency=consistency)
                    store.log(res)
            except RouterError as e:
                st.error(f"Both models failed: {e}")
            except Exception as e:
                st.error(f"Something went wrong: {e}")
            else:
                if res["cache_hit"]:
                    st.info("Served from cache (cost $0).")
                st.success(f"Handled by **{res['model_used']}**")
                st.write("**Answer:**")
                st.json(res["answer"]) if isinstance(res["answer"], (dict, list)) else st.write(res["answer"])
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Cost", f"${res['cost']:.6f}")
                c2.metric("Strong-only cost", f"${res['baseline_cost']:.6f}")
                c3.metric("Savings", f"${res['savings']:.6f}")
                c4.metric("Latency", f"{res['latency']:.1f}s")
                if res["escalated"]:
                    st.warning(f"Escalated to {config.STRONG_MODEL}: {res['escalation_reason']}")

# ------------------------------------------------------------------ dashboard
with tab_dash:
    if st.button("Run the 24-item test set through the router"):
        items = json.load(open("eval/testset.json", encoding="utf-8"))
        bar = st.progress(0.0)
        for i, it in enumerate(items, 1):
            try:
                store.log(route(it["task"], it["text"], it["opts"], use_cache=False,
                                threshold=threshold, self_consistency=consistency))
            except Exception as e:
                st.warning(f"Item {i} failed: {e}")
            bar.progress(i / len(items))
        st.rerun()

    df = store.load()
    if df.empty:
        st.info("No requests yet. Run a task, or load the test set with the button above.")
    else:
        a, b, c, d, e = st.columns(5)
        a.metric("Requests", len(df))
        b.metric("Handled by cheap model", f"{(df.model_used == config.CHEAP_MODEL).mean():.0%}")
        c.metric("Escalation rate", f"{df.escalated.mean():.0%}")
        d.metric("Total cost", f"${df.cost.sum():.5f}")
        e.metric("Cumulative savings", f"${df.savings.sum():.5f}")

        left, right = st.columns(2)
        with left:
            st.subheader("Requests per model")
            st.bar_chart(df.model_used.value_counts())
            st.subheader("Cost per request")
            st.bar_chart(df.set_index("id")["cost"])
        with right:
            st.subheader("Cumulative savings vs always using the strong model")
            st.line_chart(df.set_index("id")["savings"].cumsum())
            st.subheader("Escalation reasons")
            reasons = (df[df.escalated == 1].escalation_reason.str.split("; ").explode()
                       .str.replace(r"\(.*\)", "", regex=True).value_counts())
            if reasons.empty:
                st.caption("Nothing escalated yet.")
            else:
                st.bar_chart(reasons)
        st.subheader("Request log")
        st.dataframe(df.drop(columns=["input"]))

# ------------------------------------------------------------------ evaluation
with tab_eval:
    path = "eval/results.json"
    if not os.path.exists(path):
        st.info("Run `python eval/run_eval.py` in a terminal first, then refresh this page.")
    else:
        r = pd.DataFrame(json.load(open(path, encoding="utf-8")))
        n = len(r)
        st.caption(f"Held-out test set: {n} inputs")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Routed accuracy", f"{r.routed_score.mean():.0%}")
        m2.metric("Strong-only accuracy", f"{r.strong_score.mean():.0%}")
        m3.metric("Escalation rate", f"{r.escalated.mean():.0%}")
        m4.metric("Cost saving", f"{1 - r.routed_cost.sum() / r.strong_cost.sum():.0%}")
        st.subheader("Accuracy by task")
        st.dataframe(r.groupby("task")[["routed_score", "strong_score", "cheap_score"]].mean())
        st.subheader("Threshold sweep")
        sw = pd.DataFrame(sweep(r.to_dict("records")))
        st.line_chart(sw.set_index("threshold")[["accuracy", "savings_pct"]])
        st.dataframe(sw)
        st.subheader("Per-item results")
        st.dataframe(r)
