"""SQLite persistence: request log (dashboard data) and response cache."""
import hashlib
import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime

import pandas as pd

COLS = ["task_type", "input", "answer", "confidence", "model_used", "escalated",
        "escalation_reason", "cache_hit", "cost", "baseline_cost", "savings", "latency"]


def _path():
    return os.getenv("ROUTER_DB", "router.db")


def _conn():
    c = sqlite3.connect(_path())
    c.execute("""CREATE TABLE IF NOT EXISTS requests(
        id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, task_type TEXT, input TEXT, answer TEXT,
        confidence REAL, model_used TEXT, escalated INTEGER, escalation_reason TEXT,
        cache_hit INTEGER, cost REAL, baseline_cost REAL, savings REAL, latency REAL)""")
    c.execute("CREATE TABLE IF NOT EXISTS cache(key TEXT PRIMARY KEY, value TEXT, ts TEXT)")
    return c


def log(result):
    """Append one routed request to the log."""
    vals = []
    for k in COLS:
        v = result.get(k)
        if k == "answer":
            v = v if isinstance(v, str) or v is None else json.dumps(v, ensure_ascii=False)
        elif k in ("escalated", "cache_hit"):
            v = int(bool(v))
        vals.append(v)
    with closing(_conn()) as c, c:
        c.execute(f"INSERT INTO requests(ts,{','.join(COLS)}) VALUES(?,{','.join('?' * len(COLS))})",
                  [datetime.now().isoformat(timespec="seconds"), *vals])


def load():
    """All logged requests as a DataFrame."""
    with closing(_conn()) as c:
        return pd.read_sql("SELECT * FROM requests ORDER BY id", c)


def clear_log():
    with closing(_conn()) as c, c:
        c.execute("DELETE FROM requests")


def cache_key(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


def cache_get(key):
    with closing(_conn()) as c:
        row = c.execute("SELECT value FROM cache WHERE key=?", (key,)).fetchone()
    return json.loads(row[0]) if row else None


def cache_put(key, result):
    with closing(_conn()) as c, c:
        c.execute("INSERT OR REPLACE INTO cache(key,value,ts) VALUES(?,?,?)",
                  (key, json.dumps(result, default=str), datetime.now().isoformat(timespec="seconds")))
