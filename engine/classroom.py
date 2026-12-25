"""Teacher mode: one code, the same hidden charts for the whole class, one result table.

Students pick a nickname; nothing else about them is stored. Nicknames are shown only to the
teacher's key, and the whole class is deleted after 30 days.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import json
import re
import secrets
import time

from . import daily
from .data import DataError
from .store import store

LETTERS = "ABCDEFGHJKMNPQRSTVWXYZ23456789"  # nothing that looks like another character
KEEP = 30 * 86400
MAX_STUDENTS = 80
NICK = re.compile(r"^[\w .-]{2,16}$")


def _hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def _class(code: str) -> tuple[str, str, int, float]:
    code = re.sub(r"[^A-Z0-9]", "", code.upper())[:6]
    rows, _ = store().run("SELECT code, secret, charts, created FROM classes WHERE code = ? AND created > ?", (code, time.time() - KEEP))
    if not rows:
        raise DataError("no_class", "No class with this code.", 404)
    return rows[0]


def clean_old() -> None:
    db, old = store(), time.time() - KEEP
    for code, in db.run("SELECT code FROM classes WHERE created <= ? LIMIT 50", (old,))[0]:
        _drop(code)


def _drop(code: str) -> None:
    for t in ("class_results", "class_members", "classes"):
        store().run(f"DELETE FROM {t} WHERE code = ?", (code,))
    store().run("DELETE FROM daily_pick WHERE d LIKE ?", (f"c-{code}-%",))


def create(charts: int) -> dict:
    clean_old()
    code, key = "".join(secrets.choice(LETTERS) for _ in range(6)), secrets.token_hex(16)
    store().run("INSERT INTO classes (code, secret, charts, created) VALUES (?, ?, ?, ?)", (code, _hash(key), charts, time.time()))
    return {"code": code, "key": key, "charts": charts, "days": KEEP // 86400}


def info(code: str) -> dict:
    c = _class(code)
    return {"code": c[0], "charts": c[2], "days": max(0, round((c[3] + KEEP - time.time()) / 86400))}


def join(code: str, nick: str, who: str) -> dict:
    c, nick, db = _class(code), " ".join(nick.split()), store()
    if not NICK.match(nick):
        raise DataError("bad_nick", "Use 2 to 16 letters or digits.", 400)
    if db.run("SELECT COUNT(*) FROM class_members WHERE code = ?", (c[0],))[0][0][0] >= MAX_STUDENTS:
        raise DataError("class_full", f"At most {MAX_STUDENTS} students per class.", 400, limit=MAX_STUDENTS)
    db.run("INSERT INTO class_members (code, nick, who) VALUES (?, ?, ?) ON CONFLICT (code, nick) DO NOTHING", (c[0], nick, _hash(who)))
    _member(c[0], nick, who)
    done = [r[0] for r in db.run("SELECT n FROM class_results WHERE code = ? AND nick = ?", (c[0], nick))[0]]
    return {**info(c[0]), "nick": nick, "done": sorted(done)}


def _member(code: str, nick: str, who: str) -> None:
    rows, _ = store().run("SELECT who FROM class_members WHERE code = ? AND nick = ?", (code, nick))
    if not rows or not hmac.compare_digest(rows[0][0], _hash(who)):
        raise DataError("nick_taken", "Someone in this class already uses this nickname.", 409)


def _puzzle(c: tuple, n: int) -> dict:
    if not 1 <= n <= c[2]:
        raise DataError("bad_game", "No such chart in this class.", 400)
    return daily._pick(f"c-{c[0]}-{n}", dt.datetime.fromtimestamp(c[3], dt.timezone.utc).date())


def play(code: str, n: int) -> dict:
    c = _class(code)
    return {"day": "", "no": n, "of": c[2], "shown": daily.SHOWN, "steps": daily.STEPS, "step": daily.STEP, "prices": _puzzle(c, n)["prices"]}


def finish(code: str, nick: str, who: str, n: int, holds: list[int]) -> dict:
    c = _class(code)
    _member(c[0], nick, who)
    res = daily.score(_puzzle(c, n), holds)
    # The first result counts: a second try would be played with the answer known.
    store().run("INSERT INTO class_results (code, nick, n, payload) VALUES (?, ?, ?, ?) ON CONFLICT (code, nick, n) DO NOTHING", (c[0], nick, n, json.dumps({k: res[k] for k in ("mine_pct", "hold_pct", "edge_pct", "switches")})))
    return {"day": "", **res, "better_than_pct": None, "game": None, "rival": None}


def _summary(rows: list[dict]) -> dict:
    n = len(rows)
    few, many = [r["edge_pct"] for r in rows if r["switches"] <= 3], [r["edge_pct"] for r in rows if r["switches"] >= 6]
    mean = lambda a: round(sum(a) / len(a), 1) if a else None
    return {"games": n, "beat": sum(r["edge_pct"] > 0 for r in rows), "mean_edge": mean([r["edge_pct"] for r in rows]), "calm": {"n": len(few), "mean_edge": mean(few)}, "busy": {"n": len(many), "mean_edge": mean(many)}}


def board(code: str, key: str = "") -> dict:
    c = _class(code)
    teacher = bool(key) and hmac.compare_digest(c[1], _hash(key))
    if key and not teacher:
        raise DataError("forbidden", "Wrong class key.", 403)
    rows = [{"nick": r[0], "n": r[1], **json.loads(r[2])} for r in store().run("SELECT nick, n, payload FROM class_results WHERE code = ? ORDER BY nick, n", (c[0],))[0]]
    out = {**info(c[0]), "students": store().run("SELECT COUNT(*) FROM class_members WHERE code = ?", (c[0],))[0][0][0], "summary": _summary(rows)}
    if teacher:
        by: dict[str, dict] = {}
        for r in rows:
            by.setdefault(r["nick"], {})[r["n"]] = r
        out["table"] = sorted(({"nick": k, "done": len(v), "edge_pct": round(sum(x["edge_pct"] for x in v.values()) / len(v), 1), "beat": sum(x["edge_pct"] > 0 for x in v.values()), "switches": sum(x["switches"] for x in v.values()), "edges": {str(i): x["edge_pct"] for i, x in v.items()}} for k, v in by.items()), key=lambda x: (-x["done"], -x["edge_pct"]))
        # Shown only to the teacher, so that a student cannot look up an unplayed chart.
        out["answers"] = [{"n": i, **{k: p[k] for k in ("symbol", "start", "end")}} for i in range(1, c[2] + 1) for p in (_puzzle(c, i),)]
    return out


def remove(code: str, key: str) -> bool:
    c = _class(code)
    if not hmac.compare_digest(c[1], _hash(key)):
        raise DataError("forbidden", "Wrong class key.", 403)
    _drop(c[0])
    return True
