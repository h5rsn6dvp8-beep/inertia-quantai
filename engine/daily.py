"""Chart of the Day: everyone gets the same hidden piece of market history on the same date."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import random
import secrets
import time

import numpy as np
import pandas as pd

from .data import REGIONS, DataError, raw_closes
from .store import store

FIRST = dt.date(2026, 12, 25)
SHOWN, STEPS, STEP = 90, 12, 10  # trading days visible at the start, decisions, days per decision
EXTRA = ["^GSPC", "^IXIC", "GC=F", "BTC-USD", "^N225", "^GDAXI", "XU100.IS", "CL=F", "TSLA", "KO", "DIS", "BA", "NKE", "INTC", "PFE"]
POOL = sorted({s for r in ("TR", "US", "DE", "FR", "GB", "JP", "IN", "BR", "NL", "ES") for s in REGIONS[r][3]} | set(EXTRA))


def _make(key: str, d: dt.date) -> dict:
    rng = random.Random(int(hashlib.sha256(f"inertia-daily-{key}".encode()).hexdigest(), 16))
    need = SHOWN + STEPS * STEP + 1
    for _ in range(12):
        sym = rng.choice(POOL)
        want = dt.date(2008, 1, 1) + dt.timedelta(days=rng.randrange((d - dt.date(2008, 1, 1)).days - 420))
        try:
            s = raw_closes([sym], "max").iloc[:, 0].dropna()
        except DataError:
            continue
        i = int(s.index.searchsorted(pd.Timestamp(want)))
        if i == 0 or i + need > len(s):
            continue
        w = s.iloc[i : i + need]
        if w.pct_change().abs().max() > 0.45 or (w.index.to_series().diff().dt.days.max() or 0) > 25 or w.nunique() < need * 0.6:
            continue  # splits, holes and dead prices make an unfair puzzle
        v = w / w.iloc[SHOWN] * 100
        return {"symbol": sym, "start": w.index[SHOWN].strftime("%Y-%m-%d"), "end": w.index[-1].strftime("%Y-%m-%d"), "prices": [round(float(x), 3) for x in v]}
    raise DataError("no_data", "The price source returned nothing for these symbols.", 404)


def parse_day(d: str | None) -> dt.date:
    now = dt.datetime.now(dt.timezone.utc).date()
    try:
        day = dt.date.fromisoformat(d) if d else now
    except ValueError as e:
        raise DataError("bad_day", "Unknown day.", 400) from e
    if not FIRST <= day <= now + dt.timedelta(days=1):  # tomorrow is already here east of Greenwich
        raise DataError("bad_day", "Unknown day.", 400)
    return day


def _pick(k: str, day: dt.date) -> dict:
    db = store()
    rows, _ = db.run("SELECT payload FROM daily_pick WHERE d = ?", (k,))
    if not rows:
        db.run("INSERT INTO daily_pick (d, payload) VALUES (?, ?) ON CONFLICT (d) DO NOTHING", (k, json.dumps(_make(k, day))))
        rows, _ = db.run("SELECT payload FROM daily_pick WHERE d = ?", (k,))
    return json.loads(rows[0][0])


def puzzle(d: str | None) -> dict:
    day = parse_day(d)
    return {"day": day.isoformat(), "no": (day - FIRST).days + 1, "shown": SHOWN, "steps": STEPS, "step": STEP, "prices": _pick(day.isoformat(), day)["prices"]}


def score(p: dict, holds: list[int], cost_bps: float = 10) -> dict:
    if len(holds) != STEPS or any(h not in (0, 1) for h in holds):
        raise DataError("bad_game", "Unfinished game.", 400)
    marks = np.array(p["prices"][SHOWN:])[::STEP]
    legs = marks[1:] / marks[:-1]
    h = np.array(holds)
    switches = int(np.abs(np.diff(np.concatenate([[0], h]))).sum())
    mine = float(np.prod(np.where(h == 1, legs, 1.0)) * (1 - cost_bps / 1e4) ** switches)
    keep = float(marks[-1] / marks[0])
    return {"symbol": p["symbol"], "start": p["start"], "end": p["end"], "mine_pct": round((mine - 1) * 100, 1), "hold_pct": round((keep - 1) * 100, 1), "edge_pct": round((mine / keep - 1) * 100, 1), "switches": switches,
            "right": [int((x > 1) == bool(y)) for x, y in zip(legs, holds)], "legs_pct": [round((float(x) - 1) * 100, 1) for x in legs]}


SHARED = ("mine_pct", "hold_pct", "edge_pct", "switches", "right")


def finish(d: str, holds: list[int], parent: str | None = None) -> dict:
    """Scores a finished game on the server, so the shared figure cannot be typed in."""
    day = parse_day(d)
    res, db, k = score(_pick(day.isoformat(), day), holds), store(), day.isoformat()
    rows, _ = db.run("SELECT COUNT(*), SUM(CASE WHEN edge < ? THEN 1 ELSE 0 END) FROM daily_result WHERE d = ?", (res["edge_pct"], k))
    n, below = int(rows[0][0] or 0), int(rows[0][1] or 0)
    db.run("INSERT INTO daily_result (d, edge) VALUES (?, ?)", (k, res["edge_pct"]))
    rival = game(parent) if parent else None
    if rival and rival["day"] != k:
        rival = parent = None
    gid = secrets.token_urlsafe(9)
    db.run("INSERT INTO games (id, d, parent, payload, created) VALUES (?, ?, ?, ?, ?)", (gid, k, parent if rival else None, json.dumps({x: res[x] for x in SHARED}), time.time()))
    db.run("DELETE FROM games WHERE created < ?", (time.time() - 60 * 86400,))
    return {"day": k, **res, "players": n, "better_than_pct": round(below / n * 100) if n >= 20 else None, "game": gid, "rival": {x: rival[x] for x in SHARED} if rival else None}


def game(gid: str) -> dict | None:
    rows, _ = store().run("SELECT d, payload FROM games WHERE id = ?", (gid[:20],))
    return {"day": rows[0][0], **json.loads(rows[0][1])} if rows else None


def duel(gid: str) -> dict:
    """What may be known before playing: the day and the steps, not the size or direction of the move."""
    g = game(gid)
    if not g:
        raise DataError("no_duel", "This challenge has expired.", 404)
    return {"day": g["day"], "no": (dt.date.fromisoformat(g["day"]) - FIRST).days + 1, "right": g["right"], "beat": g["edge_pct"] > 0}


def replies(gid: str) -> dict:
    """Results of the friends who answered a challenge. Only the challenger knows the address before anyone plays."""
    g = game(gid)
    if not g:
        raise DataError("no_duel", "This challenge has expired.", 404)
    rows, _ = store().run("SELECT payload FROM games WHERE parent = ? ORDER BY created LIMIT 100", (gid,))
    return {"day": g["day"], "replies": [{k: x[k] for k in ("mine_pct", "edge_pct", "right")} for x in (json.loads(r[0]) for r in rows)]}
