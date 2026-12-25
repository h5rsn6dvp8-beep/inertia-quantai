"""Price alerts delivered as web push notifications.

Nothing personal is stored: an alert belongs to a random token created in the browser.
Alerts are checked by a background loop while the server is awake, and by /api/cron/alerts,
which an external scheduler can call to wake a sleeping free-tier server.
"""
from __future__ import annotations

import base64
import json
import re
import secrets
import time
from urllib.parse import urlparse

from .data import DataError, clean_symbols, raw_closes
from .store import store

KINDS = {"above", "below", "move"}
MAX_PER_OWNER = 20
PUSH_HOSTS = re.compile(r"^(fcm\.googleapis\.com|android\.googleapis\.com|updates\.push\.services\.mozilla\.com|([a-z0-9-]+\.)*push\.apple\.com|([a-z0-9-]+\.)*notify\.windows\.com)$")
ACTIVE_TTL = 3600
_active = {"at": 0.0, "rows": None, "ver": 0, "db": None}  # waiting alerts kept in memory, see active()
TEXT = {
    "en": "{s} is now {p} (your alert: {k} {l})", "tr": "{s} şu an {p} (alarmın: {k} {l})", "de": "{s} steht bei {p} (dein Alarm: {k} {l})", "es": "{s} está en {p} (tu alerta: {k} {l})", "fr": "{s} est à {p} (votre alerte : {k} {l})",
    "pt": "{s} está em {p} (seu alerta: {k} {l})", "ru": "{s} сейчас {p} (ваш сигнал: {k} {l})", "ar": "{s} الآن عند {p} (تنبيهك: {k} {l})", "zh": "{s} 现价 {p}（你的提醒：{k} {l}）",
}


def valid_push(sub: dict | None) -> str | None:
    """Accepts only real browser push services, so the server cannot be used to call arbitrary URLs."""
    if not sub:
        return None
    u = urlparse(str(sub.get("endpoint", "")))
    keys = sub.get("keys") or {}
    if u.scheme != "https" or not PUSH_HOSTS.match(u.hostname or "") or not keys.get("p256dh") or not keys.get("auth"):
        raise DataError("bad_push", "This push subscription is not accepted.", 400)
    return json.dumps({"endpoint": sub["endpoint"], "keys": {"p256dh": keys["p256dh"], "auth": keys["auth"]}})


def changed():
    _active["ver"] += 1
    _active["rows"] = None


def active(db) -> list[tuple]:
    """Waiting alerts. Read from memory between changes, so the five-minute check lets a pay-per-use database sleep."""
    if _active["rows"] is None or _active["db"] is not db or time.time() - _active["at"] > ACTIVE_TTL:
        ver = _active["ver"]
        rows, _ = db.run("SELECT id, symbol, kind, level, lang, push FROM alerts WHERE fired IS NULL")
        if ver != _active["ver"]:
            return rows  # something changed while reading: use it once, do not keep it
        _active.update(at=time.time(), rows=rows, db=db)
        return rows
    return _active["rows"]


def add(owner: str, symbol: str, kind: str, level: float, lang: str, push: dict | None) -> dict:
    if kind not in KINDS or not 0 < level < 1e12:
        raise DataError("bad_alert", "Choose above, below or move, and a level above zero.", 400)
    sym, sub, db = clean_symbols([symbol])[0], valid_push(push), store()
    raw_closes([sym], "5d")  # refuses symbols that do not exist
    if db.run("SELECT COUNT(*) FROM alerts WHERE owner = ?", (owner,))[0][0][0] >= MAX_PER_OWNER:
        raise DataError("too_many_alerts", f"At most {MAX_PER_OWNER} alerts.", 400, limit=MAX_PER_OWNER)
    aid = secrets.token_hex(8)
    db.run("INSERT INTO alerts (id, owner, symbol, kind, level, lang, push, created) VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (aid, owner, sym, kind, level, lang if lang in TEXT else "en", sub, time.time()))
    changed()
    return {"id": aid}


def listing(owner: str) -> list[dict]:
    rows, _ = store().run("SELECT id, symbol, kind, level, push, created, fired, fired_value FROM alerts WHERE owner = ? ORDER BY created DESC", (owner,))
    return [{"id": r[0], "symbol": r[1], "kind": r[2], "level": r[3], "push": bool(r[4]), "created": r[5], "fired": r[6], "fired_value": r[7]} for r in rows]


def remove(owner: str, aid: str) -> bool:
    n = store().run("DELETE FROM alerts WHERE owner = ? AND id = ?", (owner, aid))[1]
    changed()
    return n > 0


def vapid_private() -> str:
    import os

    def make():
        from cryptography.hazmat.primitives.asymmetric import ec

        n = ec.generate_private_key(ec.SECP256R1()).private_numbers().private_value
        return base64.urlsafe_b64encode(n.to_bytes(32, "big")).rstrip(b"=").decode()

    return os.getenv("VAPID_PRIVATE_KEY") or store().setting("vapid", make)


def vapid_public() -> str:
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

    raw = vapid_private()
    n = int.from_bytes(base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4)), "big")
    pub = ec.derive_private_key(n, ec.SECP256R1()).public_key().public_bytes(Encoding.X962, PublicFormat.UncompressedPoint)
    return base64.urlsafe_b64encode(pub).rstrip(b"=").decode()


def send_push(sub_json: str, title: str, body: str, url: str = "/?tab=tab-alerts") -> str:
    """Returns 'sent', 'gone' (the browser revoked it) or 'failed'."""
    import os

    from pywebpush import WebPushException, webpush

    contact = os.getenv("SEC_CONTACT_EMAIL") or "alerts@example.com"
    try:
        webpush(json.loads(sub_json), json.dumps({"title": title, "body": body, "url": url}), vapid_private_key=vapid_private(), vapid_claims={"sub": f"mailto:{contact}"}, ttl=43200, timeout=10)
        return "sent"
    except WebPushException as e:
        code = getattr(e.response, "status_code", None)
        return "gone" if code in (404, 410) else "failed"
    except Exception:
        return "failed"


def check(send=send_push) -> dict:
    db = store()
    rows = active(db)
    if not rows:
        return {"checked": 0, "fired": 0}
    syms = sorted({r[1] for r in rows})
    fired = 0
    for i in range(0, len(syms), 30):
        try:
            px = raw_closes(syms[i : i + 30], "5d")
        except DataError:
            continue
        for aid, sym, kind, level, lang, push in rows:
            if sym not in px.columns or sym not in syms[i : i + 30]:
                continue
            s = px[sym].dropna()
            last = float(s.iloc[-1])
            move = (last / float(s.iloc[-2]) - 1) * 100 if len(s) > 1 else 0.0
            if not (last >= level if kind == "above" else last <= level if kind == "below" else abs(move) >= level):
                continue
            # Mark first, atomically: two overlapping checks must not notify twice.
            marked = db.run("UPDATE alerts SET fired = ?, fired_value = ? WHERE id = ? AND fired IS NULL", (time.time(), last, aid))[1]
            changed()
            if marked != 1:
                continue
            fired += 1
            if push:
                sign = {"above": "≥", "below": "≤", "move": "±%"}[kind]
                res = send(push, f"{sym} · Inertia Quant", TEXT[lang].format(s=sym, p=f"{last:g}" + (f" ({move:+.1f}%)" if kind == "move" else ""), k=sign, l=f"{level:g}"))
                if res == "gone":
                    db.run("UPDATE alerts SET push = NULL WHERE id = ?", (aid,))
    return {"checked": len(rows), "fired": fired}
