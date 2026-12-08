"""Thin provider-agnostic wrapper. Every call returns the same dict with text, tokens, cost, latency."""
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request

from . import config

_client = None


def _cost(model, in_t, out_t):
    p = config.PRICING.get(model, {"in": 0.0, "out": 0.0})
    return (in_t * p["in"] + out_t * p["out"]) / 1_000_000


def estimate_cost(model, in_t, out_t):
    """Cost this many tokens would have had on `model`."""
    return _cost(model, in_t, out_t)


# ---------------------------------------------------------------- Anthropic
def _anthropic(model, system, user, max_tokens, temperature):
    global _client
    import anthropic
    if _client is None:
        _client = anthropic.Anthropic(max_retries=3)  # reads ANTHROPIC_API_KEY
    kwargs = dict(model=model, max_tokens=max_tokens, system=system,
                  messages=[{"role": "user", "content": user}])
    try:
        resp = _client.messages.create(**kwargs)
    except anthropic.BadRequestError as e:
        # Some models reject an explicit temperature; retry with the model's default.
        if "temperature" in str(e).lower():
            resp = _client.messages.create(**kwargs)
        else:
            raise
    text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
    return text, resp.usage.input_tokens, resp.usage.output_tokens


# ---------------------------------------------------------------- Google Gemini
def _google(model, system, user, max_tokens, temperature):
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY (or GOOGLE_API_KEY) is not set in .env or environment.")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{urllib.parse.quote(model, safe='')}:generateContent"
    body = json.dumps({
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max(max_tokens, 1024),
            "responseMimeType": "application/json",
        },
    }).encode()
    req = urllib.request.Request(
        url, data=body,
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
    )
    data = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                data = json.load(r)
            break
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            try:
                msg = json.loads(err_body).get("error", {}).get("message", err_body)
            except Exception:
                msg = err_body
            if e.code in (500, 502, 503, 504) and attempt < 2:
                time.sleep(2 ** attempt)
                continue
            if e.code == 429 and "per day" not in msg.lower() and attempt < 2:
                time.sleep(2 ** attempt)
                continue
            raise RuntimeError(f"Google Gemini API error ({e.code}): {msg}") from e
        except (TimeoutError, urllib.error.URLError):
            if attempt < 2:
                time.sleep(2 ** attempt)
                continue
            raise

    candidates = data.get("candidates") or []
    if not candidates:
        reason = (data.get("promptFeedback") or {}).get("blockReason", "no candidates returned")
        raise RuntimeError(f"Google Gemini returned no candidates ({reason}).")
    parts = (candidates[0].get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    if not text:
        finish = candidates[0].get("finishReason", "empty response")
        raise RuntimeError(f"Google Gemini returned empty text ({finish}).")
    usage = data.get("usageMetadata") or {}
    in_t = usage.get("promptTokenCount", 0)
    out_t = usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0)
    return text, in_t, out_t


# ---------------------------------------------------------------- Ollama
def _ollama(model, system, user, max_tokens, temperature):
    body = json.dumps({
        "model": model, "stream": False,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "options": {"temperature": temperature, "num_predict": max_tokens},
    }).encode()
    req = urllib.request.Request(f"{config.OLLAMA_URL}/api/chat", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = json.load(r)
    return (data["message"]["content"],
            data.get("prompt_eval_count", 0), data.get("eval_count", 0))


# ---------------------------------------------------------------- Mock (offline demo / tests)
def _mock(model, system, user, max_tokens, temperature):
    """Deterministic fake model so the app and tests run with no API. NOT a real accuracy signal."""
    strong = model == config.STRONG_MODEL
    task = system.split("Task:", 1)[1] if "Task:" in system else ""
    low = user.lower()
    if "Classify" in task:
        labels = [l.strip() for l in task.split("from:")[1].split(".")[0].split(",")]
        hit = next((l for l in labels if l.lower() in low), None)
        ans, conf = (hit, 0.9) if hit else (labels[-1], 0.95 if strong else 0.5)
    elif "Extract" in task:
        fields = [f.strip() for f in task.split("fields:")[1].split(".")[0].split(",")]
        ans, conf = {f: None for f in fields}, 0.9 if strong else 0.5
    elif "Summarise" in task:
        n = int(re.search(r"at most (\d+)", task).group(1))
        sents = re.split(r"(?<=[.!?])\s+", user.strip())
        ans, conf = " ".join(sents[:n]), 0.95 if strong else (0.85 if len(user) < 400 else 0.5)
    else:  # qa
        ctx, _, q = user.partition("Question:")
        words = {w.strip("?.,").lower() for w in q.split() if len(w) > 3}
        sents = re.split(r"(?<=[.!?])\s+", ctx.replace("Context:", "").strip())
        best = next((s for s in sents if words & {w.strip("?.,").lower() for w in s.split()}), None)
        ans, conf = (best, 0.85) if best else ("NOT_FOUND", 0.9)
    text = json.dumps({"answer": ans, "confidence": conf, "complexity": "simple"})
    in_t = int((len(system.split()) + len(user.split())) * 1.3)
    return text, in_t, int(len(text.split()) * 1.3)


_PROVIDERS = {"anthropic": _anthropic, "google": _google, "ollama": _ollama, "mock": _mock}


def call_model(model, system, user, max_tokens=None, temperature=0.0):
    """Call a model and return {model, text, in_tokens, out_tokens, cost, latency}."""
    start = time.time()
    text, in_t, out_t = _PROVIDERS[config.PROVIDER](
        model, system, user, max_tokens or config.MAX_TOKENS, temperature)
    return {"model": model, "text": text, "in_tokens": in_t, "out_tokens": out_t,
            "cost": _cost(model, in_t, out_t), "latency": time.time() - start}
