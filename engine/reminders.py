"""Notifications that are not about a price: a decision whose time is up, the chart of the day,
a new annual report. Stored: a random owner token, the symbol, the date and the push address.
Notes and reasons of a decision never reach the server.
"""
from __future__ import annotations

import datetime as dt
import logging
import secrets
import time

from . import alerts
from .data import DataError, clean_symbols
from .i18n import T, pick
from .pages import name
from .store import store

MAX_PER_OWNER = 60
EVERY = 12 * 3600  # how often a followed company is looked up
_next = {"at": None, "read": 0.0, "db": None}  # earliest due time kept in memory, so the loop lets a hosted database sleep
log = logging.getLogger("inertia.reminders")


def _touch():
    _next["at"] = None


def add(owner: str, kind: str, ref: str, due: str | None, hour: int | None, offset: int, lang: str, push: dict | None) -> dict:
    sub, db, now = alerts.valid_push(push), store(), time.time()
    if not sub:
        raise DataError("no_push", "Notifications are not allowed in this browser.", 400)
    state = None
    if kind == "decision":
        ref = clean_symbols([ref])[0]
        try:
            at = dt.datetime.fromisoformat(f"{due}T09:00:00+00:00").timestamp()
        except ValueError as e:
            raise DataError("bad_day", "Unknown day.", 400) from e
        if not now - 86400 < at < now + 6 * 366 * 86400:
            raise DataError("bad_day", "Unknown day.", 400)
    elif kind == "daily":
        ref, h = "daily", 9 if hour is None else hour
        db.run("DELETE FROM reminders WHERE owner = ? AND kind = 'daily'", (owner,))
        midnight = (now - offset * 60) // 86400 * 86400 + offset * 60  # offset: minutes to add to local time to get UTC
        at = midnight + h * 3600
        at += 86400 if at <= now else 0
    else:
        from rag_engine.sec_fetcher import latest_annual

        ref = ref.strip().upper()[:12]
        last = latest_annual(ref)
        ref, state, at = last["ticker"], last["accession_no"], now + EVERY
        db.run("DELETE FROM reminders WHERE owner = ? AND kind = 'filing' AND ref = ?", (owner, ref))
    if db.run("SELECT COUNT(*) FROM reminders WHERE owner = ?", (owner,))[0][0][0] >= MAX_PER_OWNER:
        raise DataError("too_many_alerts", f"At most {MAX_PER_OWNER} reminders.", 400, limit=MAX_PER_OWNER)
    rid = secrets.token_hex(8)
    db.run("INSERT INTO reminders (id, owner, kind, ref, due, lang, push, state, created) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", (rid, owner, kind, ref, at, pick(lang), sub, state, now))
    _touch()
    return {"id": rid, "due": at}


def listing(owner: str) -> list[dict]:
    return [{"id": r[0], "kind": r[1], "ref": r[2], "due": r[3]} for r in store().run("SELECT id, kind, ref, due FROM reminders WHERE owner = ? ORDER BY due", (owner,))[0]]


def remove(owner: str, rid: str) -> bool:
    _touch()
    return store().run("DELETE FROM reminders WHERE owner = ? AND id = ?", (owner, rid))[1] > 0


def _filing(ref: str, state: str, lang: str) -> tuple[str, str, str] | None:
    """(new state, title, body) when a newer annual report is out."""
    from rag_engine.compare import compare_reports, forget
    from rag_engine.sec_fetcher import FilingError, latest_annual

    try:
        last = latest_annual(ref)
        if last["accession_no"] == state:
            return None
        forget(ref)
        try:
            d = compare_reports(ref, lang)
            body = T("Risk bölümünde {a} yeni paragraf var, {b} paragraf çıkarılmış.|The risk section has {a} new paragraphs; {b} were removed.|Der Risikoteil hat {a} neue Absätze; {b} wurden entfernt.", lang, a=d["added_total"], b=d["removed_total"])
        except (FilingError, DataError):
            body = T("Raporu açıp sorunu sorabilirsin.|Open it and ask your question.|Öffne ihn und stelle deine Frage.", lang)
        return last["accession_no"], T("{s}: yeni yıllık rapor|{s}: new annual report|{s}: neuer Geschäftsbericht", lang, s=ref), body
    except (FilingError, DataError):
        return None


def check(send=None) -> dict:
    send, db, now = send or alerts.send_push, store(), time.time()
    if _next["db"] is not db or _next["at"] is None or now - _next["read"] > 6 * 3600:
        low = db.run("SELECT MIN(due) FROM reminders")[0][0][0]
        _next.update(at=float("inf") if low is None else low, read=now, db=db)
    if _next["at"] > now:
        return {"due": 0, "sent": 0}
    rows, _ = db.run("SELECT id, kind, ref, due, lang, push, state, owner FROM reminders WHERE due <= ? ORDER BY due LIMIT 500", (now,))
    sent = 0
    for rid, kind, ref, due, lang, push, state, owner in rows:
        # The row is claimed first: two overlapping checks must not notify twice.
        if kind == "decision":
            if db.run("DELETE FROM reminders WHERE id = ?", (rid,))[1] != 1:
                continue
            title, body, url = name(ref, lang), T("Kararının süresi doldu. Haklı mıydın?|The time you set for this decision is up. Were you right?|Die Frist deiner Entscheidung ist um. Lagst du richtig?", lang), "/?tab=tab-decisions"
        elif kind == "daily":
            nxt = due + 86400 * (int((now - due) // 86400) + 1)
            if db.run("UPDATE reminders SET due = ? WHERE id = ? AND due = ?", (nxt, rid, due))[1] != 1 or (now - due) % 86400 > 8 * 3600:
                continue  # the server slept through it; late in the evening nobody wants yesterday's reminder
            title, body, url = T("Günün Grafiği|Chart of the Day|Chart des Tages", lang), T("Yeni gizli grafik hazır. 12 karar, 1 dakika.|A new hidden chart is ready. Twelve decisions, one minute.|Ein neuer verborgener Chart ist da. Zwölf Entscheidungen, eine Minute.", lang), "/?tab=tab-daily"
        else:
            if db.run("UPDATE reminders SET due = ? WHERE id = ? AND due = ?", (now + EVERY, rid, due))[1] != 1:
                continue
            new = _filing(ref, state, lang)
            if not new:
                continue
            db.run("UPDATE reminders SET state = ? WHERE id = ?", (new[0], rid))
            title, body, url = new[1], new[2], f"/?tab=tab-rag&compare={ref}"
        res = send(push, title, body, url)
        sent += res == "sent"
        if res == "gone":
            db.run("DELETE FROM reminders WHERE push = ?", (push,))
        elif res == "failed" and kind == "decision":  # try again in an hour instead of losing it
            if int(state or 0) < 5:
                db.run("INSERT INTO reminders (id, owner, kind, ref, due, lang, push, state, created) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", (rid, owner, kind, ref, now + 3600, lang, push, str(int(state or 0) + 1), now))
    _touch()
    return {"due": len(rows), "sent": sent}
