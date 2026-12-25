"""The site's own report card: what happened after each of its signals, including the wrong ones.

live     signals written down on the day they appeared; rows are never edited afterwards.
history  the same fixed rule applied to the past five years, for context.
"""
from __future__ import annotations

import json
import logging
import time

import numpy as np
import pandas as pd

from .data import CACHE, REGIONS, DataError, raw_closes
from .quant import macd_hist, rsi, screen_row
from .store import store

MARKETS = ("TR", "US", "DE", "FR", "GB", "JP", "IN", "BR")
UNIVERSE = {s: REGIONS[r][2] for r in MARKETS for s in REGIONS[r][3]}
SIGNALS = ("oversold_turning", "dip_in_uptrend", "overbought")
AHEAD = 20  # trading days
log = logging.getLogger("inertia.track")


def signal_series(s: pd.Series) -> pd.Series:
    """Exactly the screener's rule, for every day at once."""
    r, h, m = rsi(s), macd_hist(s), s / s.shift(20) - 1
    out = np.select([(r < 38) & (h > 0), (r < 48) & (m > 0), r > 72], SIGNALS, "neutral")
    out[:39] = "neutral"
    return pd.Series(out, s.index)


def log_today() -> int:
    """Writes down today's signals once per price date. Safe to call often."""
    db = store()
    last = float(db.setting("track_run") or 0)
    if time.time() - last < 6 * 3600:
        return 0
    db.put("track_run", str(time.time()))
    px, n = raw_closes(list(UNIVERSE), "1y"), 0
    today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    for sym in px.columns:
        s = px[sym].dropna()
        # The bar of the current day may still be moving, so the last finished one is recorded.
        s = s[s.index < today]
        row = screen_row(sym, s) if len(s) else None
        if row and (today - s.index[-1]).days <= 5:
            n += max(0, db.run("INSERT INTO track (d, symbol, signal, price, logged) VALUES (?, ?, ?, ?, ?) ON CONFLICT (d, symbol) DO NOTHING", (s.index[-1].strftime("%Y-%m-%d"), sym, row["signal"], float(s.iloc[-1]), time.time()))[1])
    if n:
        CACHE.drop("track_live")
    return n


def _summary(rows: list[tuple[str, float, str]], seed: int = 3) -> dict:
    """rows = (group, excess return %, month). The range comes from resampling whole months."""
    out = {}
    f = pd.DataFrame(rows, columns=["g", "x", "m"])
    rng = np.random.default_rng(seed)
    for g, d in f.groupby("g"):
        by = [v.to_numpy() for _, v in d.groupby("m")["x"]]
        lo = hi = None
        if len(by) >= 6:
            tot, cnt = np.array([b.sum() for b in by]), np.array([len(b) for b in by])
            pick = rng.integers(0, len(by), size=(1500, len(by)))
            means = tot[pick].sum(axis=1) / cnt[pick].sum(axis=1)
            lo, hi = (round(float(v), 2) for v in np.percentile(means, [5, 95]))
        out[g] = {"n": len(d), "mean": round(float(d["x"].mean()), 2), "hit": round(float((d["x"] > 0).mean()) * 100, 1), "low": lo, "high": hi}
    return out


def history() -> dict:
    db, today = store(), time.strftime("%Y-%m-%d", time.gmtime())
    saved = db.setting("track_history")
    old = json.loads(saved) if saved else None
    if old and time.time() - old["at"] < 7 * 86400:
        return old
    try:
        px = raw_closes(list(UNIVERSE) + sorted(set(UNIVERSE.values())), "5y")
    except DataError:
        if old:
            return old
        raise
    rows, used = [], 0
    for sym, ix in UNIVERSE.items():
        if sym not in px.columns or ix not in px.columns:
            continue
        both = px[[sym, ix]].dropna()
        if len(both) < 300:
            continue
        used += 1
        s, b = both[sym], both[ix]
        # Signal at a close, bought at the next close, measured AHEAD days later against the home index.
        x = ((s.shift(-1 - AHEAD) / s.shift(-1)) - (b.shift(-1 - AHEAD) / b.shift(-1))) * 100
        sig = signal_series(s)
        first = sig != sig.shift(1)
        for d, g, v, new in zip(s.index, sig, x, first):
            if np.isnan(v):
                continue
            if d.dayofyear % 5 == 0:
                rows.append(("any_day", v, d.strftime("%Y-%m")))
            if new and g != "neutral":
                rows.append((g, v, d.strftime("%Y-%m")))
    if not rows:
        raise DataError("no_data", "The price source returned nothing for these symbols.", 404)
    res = {"at": time.time(), "date": today, "symbols": used, "start": px.index[0].strftime("%Y-%m-%d"), "ahead": AHEAD, "groups": _summary(rows)}
    db.put("track_history", json.dumps(res))
    return res


def live() -> dict:
    hit = CACHE.get("track_live", 3 * 3600)
    if hit is not None:
        return hit
    rows, _ = store().run("SELECT d, symbol, signal, price FROM track ORDER BY d")
    days = sorted({r[0] for r in rows})
    out = {"days": len(days), "since": days[0] if days else None, "logged": len(rows), "groups": {}, "open": 0, "recent": []}
    prev: dict[str, str] = {}
    calls = []
    for d, sym, sig, price in rows:
        if sig != "neutral" and prev.get(sym) != sig:
            calls.append((d, sym, sig, price))
        prev[sym] = sig
    if calls:
        try:
            px = raw_closes(list(UNIVERSE) + sorted(set(UNIVERSE.values())), "1y" if (pd.Timestamp.now() - pd.Timestamp(calls[0][0])).days < 330 else "5y")
        except DataError:
            px = None
        done = []
        for d, sym, sig, _ in calls:
            ix = UNIVERSE.get(sym)
            res = None
            if px is not None and ix in px.columns and sym in px.columns:
                both = px[[sym, ix]].dropna()
                after = both[both.index > pd.Timestamp(d)]
                if len(after) > AHEAD:
                    res = float((after[sym].iloc[AHEAD] / after[sym].iloc[0] - after[ix].iloc[AHEAD] / after[ix].iloc[0]) * 100)
                    done.append((sig, res, d[:7]))
                else:
                    out["open"] += 1
                    if len(after) > 1:
                        res = float((after[sym].iloc[-1] / after[sym].iloc[0] - after[ix].iloc[-1] / after[ix].iloc[0]) * 100)
            out["recent"].append({"date": d, "symbol": sym, "signal": sig, "excess": None if res is None else round(res, 2), "done": bool(done and done[-1][1] == res and res is not None)})
        out["groups"] = _summary(done) if done else {}
        out["recent"] = out["recent"][-40:][::-1]
    return CACHE.set("track_live", out)


def report() -> dict:
    return {"live": live(), "history": history(), "ahead": AHEAD, "markets": list(MARKETS)}
