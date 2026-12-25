"""Counts how often each part of the site is used. Daily totals only: no cookie, no address, no
identifier and nothing anybody typed. Totals are kept in memory and written every few minutes,
so counting does not keep a hosted database awake.
"""
from __future__ import annotations

import datetime as dt
import re
import threading
from collections import Counter

from .store import store

# Anything else is dropped, so nobody can store text here.
ALLOWED = re.compile(r"^(?:visit|first|open:tab-[a-z]{2,12}|lang:(?:tr|en|de|es|fr|pt|ar)|claim:(?:return|compare|promise|strategy|salary)|tg:(?:start|text|photo|answer|none)|link|share|image|source)$")
_buf: Counter = Counter()
_lock = threading.Lock()


def add(*events: str) -> None:
    day = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    with _lock:
        for e in events:
            if ALLOWED.match(e):
                _buf[(day, e)] += 1


def flush() -> int:
    with _lock:
        rows = list(_buf.items())
        _buf.clear()
    try:
        for (d, k), n in rows:
            store().run("INSERT INTO usage (d, k, n) VALUES (?, ?, ?) ON CONFLICT (d, k) DO UPDATE SET n = usage.n + excluded.n", (d, k, n))
    except Exception:
        with _lock:
            for key, n in rows:
                _buf[key] += n
        raise
    return len(rows)


def report(days: int = 30) -> dict:
    flush()
    since = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days - 1)).strftime("%Y-%m-%d")
    rows, _ = store().run("SELECT d, k, n FROM usage WHERE d >= ? ORDER BY d", (since,))
    total: Counter = Counter()
    by_day: dict[str, dict[str, int]] = {}
    for d, k, n in rows:
        total[k] += n
        by_day.setdefault(d, {})[k] = n
    return {"since": since, "days": days, "total": dict(total.most_common()), "by_day": by_day}
