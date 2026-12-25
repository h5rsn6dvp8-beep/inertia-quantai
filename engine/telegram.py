"""Telegram bot: forward a message with a claim, get the verdict and a picture back.

The bot answers only when it is written to: every message in a private chat, and in groups only a
command, a mention or a reply that calls it. Message texts are not stored or logged. A chat's
country and language, if changed, are kept under a hash that cannot be turned back into the chat.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import re
import time
from collections import defaultdict, deque
from typing import Callable, Optional
from urllib.parse import quote

import httpx

from . import claims, pages, usage
from .data import REGIONS, DataError
from .i18n import LANGS, T, pct
from .store import store

log = logging.getLogger("inertia.telegram")
for _n in ("httpx", "httpcore"):  # their info lines contain the request address, and with it the token
    logging.getLogger(_n).setLevel(logging.WARNING)
API = "https://api.telegram.org"
HOME = {"tr": "TR", "de": "DE", "es": "ES", "fr": "FR", "pt": "BR", "ar": "SA", "en": "US"}
_seen: deque = deque(maxlen=500)
_hits: dict[int, deque] = defaultdict(deque)
_me = {"name": ""}

HELLO = ("Merhaba! Parayla ilgili duyduğun şey doğru mu? Mesajı bana ilet ya da yaz, gerçek fiyatlarla sınayayım.\\n\\nÖrnekler:\\n• {a}\\n• {b}\\n• {c}\\n\\nEkran görüntüsü de gönderebilirsin. Grupta bir mesajı /denetle yazarak yanıtla.\\nÜlken: {r}. Değiştirmek için: /ulke DE\\n\\nMesajların saklanmaz. Cümleyi anlayamazsam ya da görüntü gönderirsen Google'ın dil modeline sorarım. Yatırım tavsiyesi değildir.|"
         "Hello! Is what you heard about money true? Forward the message or type it, and I will test it on real prices.\\n\\nExamples:\\n• {a}\\n• {b}\\n• {c}\\n\\nYou can also send a screenshot. In a group, reply to a message with /check.\\nYour country: {r}. To change it: /country DE\\n\\nYour messages are not stored. If I cannot read a sentence, or if you send a picture, I ask Google's language model. Not investment advice.|"
         "Hallo! Stimmt, was du über Geld gehört hast? Leite die Nachricht weiter oder tippe sie, und ich prüfe sie an echten Kursen.\\n\\nBeispiele:\\n• {a}\\n• {b}\\n• {c}\\n\\nDu kannst auch einen Screenshot schicken. Antworte in Gruppen mit /check auf eine Nachricht.\\nDein Land: {r}. Ändern: /country CH\\n\\nDeine Nachrichten werden nicht gespeichert. Verstehe ich einen Satz nicht oder schickst du ein Bild, frage ich Googles Sprachmodell. Keine Anlageberatung.").replace("\\n", "\n")
NONE = "Burada sınayabileceğim bir iddia bulamadım. Ne kadar kazandırdığı ve ne kadar sürede olduğu yazmalı, örneğin: {a}|I found no claim here that I can test. It should say how much and over how long, for example: {a}|Ich habe hier keine prüfbare Behauptung gefunden. Sie sollte sagen, wie viel und in welcher Zeit, zum Beispiel: {a}"


def token() -> str:
    return os.getenv("TELEGRAM_BOT_TOKEN", "").strip()


def secret() -> str:
    return hashlib.sha256(f"inertia-webhook:{token()}".encode()).hexdigest()[:48]


def allowed(header: str) -> bool:
    return bool(token()) and hmac.compare_digest(header or "", secret())


def call(method: str, data: dict, files: Optional[dict] = None) -> dict:
    """One request to Telegram. The token is part of the address, so errors are logged without it."""
    try:
        r = httpx.post(f"{API}/bot{token()}/{method}", data=data, files=files, timeout=25.0) if files else httpx.post(f"{API}/bot{token()}/{method}", json=data, timeout=25.0)
        d = r.json()
    except (httpx.HTTPError, ValueError) as e:
        log.warning("telegram %s failed: %s", method, type(e).__name__)
        return {}
    if not d.get("ok"):
        log.warning("telegram %s refused: %s", method, d.get("error_code"))
        return {}
    return d.get("result") or {}


def download(file_id: str) -> Optional[bytes]:
    path = call("getFile", {"file_id": file_id}).get("file_path", "")
    if not re.fullmatch(r"[\w./-]{1,200}", path) or ".." in path:
        return None
    try:
        r = httpx.get(f"{API}/file/bot{token()}/{path}", timeout=25.0)
        return r.content if r.status_code == 200 and len(r.content) < 1_000_000 else None
    except httpx.HTTPError:
        return None


def public_origin() -> str:
    host = os.getenv("PUBLIC_URL") or os.getenv("RENDER_EXTERNAL_URL") or (f"https://{os.environ['RAILWAY_PUBLIC_DOMAIN']}" if os.getenv("RAILWAY_PUBLIC_DOMAIN") else "")
    return host.rstrip("/")


def register() -> bool:
    """Tells Telegram where to deliver messages. Runs at start-up when a token is set."""
    if not token() or not public_origin().startswith("https://"):
        return False
    _me["name"] = call("getMe", {}).get("username", "")
    ok = bool(call("setWebhook", {"url": f"{public_origin()}/api/telegram", "secret_token": secret(), "allowed_updates": ["message"], "max_connections": 10}))
    for lang in LANGS:
        tr = lang == "tr"
        cmds = [("denetle" if tr else "check", T("Yanıtladığın mesajdaki iddiayı sınar|Test the claim in the message you reply to|Prüft die Behauptung, auf die du antwortest", lang)), ("ulke" if tr else "country", T("Ülkeni değiştirir|Change your country|Land ändern", lang)), ("start", T("Nasıl çalışır?|How it works|So funktioniert es", lang))]
        call("setMyCommands", {"commands": [{"command": c, "description": d} for c, d in cmds], **({} if lang == "en" else {"language_code": lang})})
    return ok


def _key(chat: int) -> str:
    return "tg:" + hashlib.sha256(f"{token()}:{chat}".encode()).hexdigest()[:32]


def _prefs(chat: int, code: str) -> tuple[str, str]:
    saved = json.loads(store().setting(_key(chat)) or "{}")
    lang = saved.get("lang") or (code[:2].lower() if code[:2].lower() in LANGS else "en")
    tail = code[-2:].upper() if len(code) == 5 else ""
    return lang, saved.get("region") or (tail if tail in REGIONS else HOME[lang])


def examples(lang: str, region: str) -> list[str]:
    w = REGIONS[region][3][0]
    s = w if w[0].isdigit() else w.split(".")[0]
    return [T("{s} 3 yılda 5 kat kazandırdı|{s} made 5x in 3 years|{s} brachte in 3 Jahren das 5-fache", lang, s=s), T("Maaşım 2 yılda %{p} arttı|My salary rose {p}% in 2 years|Mein Gehalt stieg in 2 Jahren um {p} %", lang, p=60 if region in ("TR", "AR") else 8), T("Ayda %10 garanti kazanç|Guaranteed 10% per month|Garantiert 10 % pro Monat", lang)]


def _complete(f: dict) -> bool:
    k = f["kind"]
    return bool(f["rate"] if k == "promise" else f["claimed"] if k == "salary" else f["symbols"] and (k == "strategy" or k == "compare" and len(f["symbols"]) > 1 or f["claimed"] and (f["months"] or f["since"])))


def find_claim(text: str, region: str, model: Optional[Callable] = None) -> Optional[dict]:
    """The first sentence that can be tested. Sentences are tried one by one, then the whole message."""
    text = re.sub(r"https?://\S+|@\w+", " ", text)[:1500]
    parts = [p.strip() for p in re.split(r"[\n!?]+|(?<=\D)\.\s+", text) if len(p.strip()) >= 6][:8]
    whole = " ".join(text.split())[:400]
    for p in [*parts, whole]:
        f = claims.read_claim(p[:400], region)
        if _complete(f):
            return f
    if model and len(whole) >= 6 and not claims._PAY.search(whole):
        try:
            f = model(whole, region)
        except Exception as e:
            log.warning("claim model failed: %s", type(e).__name__)
            return None
        return f if f and _complete(f) else None
    return None


def details_link(form: dict, lang: str) -> str:
    keep = {k: v for k, v in form.items() if v not in (None, [], {}, False) and k not in ("base", "region")}
    f = base64.urlsafe_b64encode(json.dumps(keep, separators=(",", ":")).encode()).decode().rstrip("=")
    return f"{public_origin()}/?tab=tab-claim&f={quote(f)}&lang={lang}&region={form['region']}"


def caption(row: dict, lang: str) -> str:
    v = pages.view(row, lang)
    lines = [v["title"], "", f"➡️ {v['verdict']}", f"{v['a'][0]}: {v['a'][1]}", f"{v['b'][0]}: {v['b'][1]}", *(f"{a}: {b}" for a, b in v["facts"][:3])]
    if row["result"]["kind"] == "promise" and row["result"]["verdict"] == "red_flag":
        lines += ["", T("Para göndermeden önce sor: lisansı var mı, paranı istediğin gün çekebiliyor musun?|Before you send money, ask: is it licensed, and can you withdraw any day?|Frag vor jeder Zahlung: Ist es zugelassen, und kommst du jederzeit an dein Geld?", lang)]
    return "\n".join([*lines, "", T("Yatırım tavsiyesi değildir|Not investment advice|Keine Anlageberatung", lang)])[:1000]


def _slow_down(chat: int) -> bool:
    now, q = time.time(), _hits[chat]
    while q and now - q[0] > 60:
        q.popleft()
    q.append(now)
    if len(_hits) > 3000:
        for k in [k for k, v in _hits.items() if now - v[-1] > 60]:
            _hits.pop(k, None)
    return len(q) > 10


def handle(update: dict, check: Callable, model: Optional[Callable] = None, read_image: Optional[Callable] = None, send: Callable = call, fetch: Callable = download) -> str:
    """Answers one update; returns what was done (for tests and the counter)."""
    uid, msg = update.get("update_id"), update.get("message")
    if not msg or uid in _seen:
        return "skip"
    _seen.append(uid)
    chat, code = msg["chat"]["id"], (msg.get("from") or {}).get("language_code") or "en"
    private, body = msg["chat"].get("type") == "private", (msg.get("text") or msg.get("caption") or "").strip()
    cmd = re.match(r"/(\w+)(?:@(\w+))?\s*(.*)", body, re.S)
    named = bool(_me["name"]) and f"@{_me['name']}".lower() in body.lower()
    if cmd and cmd.group(2) and _me["name"] and cmd.group(2).lower() != _me["name"].lower():
        return "skip"  # a command for another bot
    if not private and not cmd and not named:
        return "skip"
    if (msg.get("from") or {}).get("is_bot") or _slow_down(chat):
        return "skip"
    lang, region = _prefs(chat, code)
    say = lambda text: send("sendMessage", {"chat_id": chat, "text": text, "reply_parameters": {"message_id": msg["message_id"], "allow_sending_without_reply": True}, "link_preview_options": {"is_disabled": True}})
    ex = examples(lang, region)
    name = cmd.group(1).lower() if cmd else ""
    if name in ("start", "help", "yardim"):
        usage.add("tg:start")
        say(T(HELLO, lang, a=ex[0], b=ex[1], c=ex[2], r=region))
        return "start"
    if name in ("ulke", "country", "dil", "lang"):
        v = cmd.group(3).strip()
        ok = v.upper() in REGIONS if name in ("ulke", "country") else v.lower() in LANGS
        if ok:
            now = {"lang": lang, "region": region, **({"region": v.upper()} if name in ("ulke", "country") else {"lang": v.lower()})}
            store().put(_key(chat), json.dumps(now))
            lang, region = now["lang"], now["region"]
            say(T("Tamam. Ülke: {r}, dil: {l}|Done. Country: {r}, language: {l}|Erledigt. Land: {r}, Sprache: {l}", lang, r=region, l=LANGS[lang]))
        else:
            say(" · ".join(REGIONS if name in ("ulke", "country") else LANGS))
        return "set"
    if cmd and name not in ("denetle", "check"):
        return "skip"
    source = msg
    text = cmd.group(3) if cmd else body
    if named:
        text = re.sub(re.escape(f"@{_me['name']}"), " ", text, flags=re.I)
    if (not text.strip() and not msg.get("photo") or (not private and len(text.split()) < 3)) and msg.get("reply_to_message"):
        source = msg["reply_to_message"]
        text = source.get("text") or source.get("caption") or ""
    form = find_claim(text, region, model) if text.strip() else None
    if not form and source.get("photo") and read_image:
        usage.add("tg:photo")
        pic = next((p for p in reversed(source["photo"]) if (p.get("file_size") or 0) < 1_000_000), None)
        raw = fetch(pic["file_id"]) if pic else None
        try:
            found = read_image(raw) if raw else []
        except DataError:
            say(T("Dil modeli şu an yanıt vermiyor. Biraz sonra tekrar dene ya da cümleyi yaz.|The language model is not answering. Try again shortly, or type the sentence.|Das Sprachmodell antwortet gerade nicht. Versuche es später oder tippe den Satz.", lang))
            return "busy"
        form = next((f for c in found for f in [find_claim(c, region)] if f), None)
    elif form:
        usage.add("tg:text")
    if not form:
        usage.add("tg:none")
        say(T(NONE, lang, a=ex[0]))
        return "none"
    try:
        full, result = check(form, region)
    except DataError as e:
        log.info("claim not testable: %s", e.code)
        say(T("Bu iddia için yeterli fiyat geçmişi bulamadım. Sembolü yazarak tekrar dene, örneğin: {a}|I found too little price history for this claim. Try again with the symbol, for example: {a}|Für diese Behauptung fehlen Kursdaten. Versuche es mit dem Symbol, zum Beispiel: {a}", lang, a=ex[0]))
        return "nodata"
    row = {"form": full, "result": result}
    keys = json.dumps({"inline_keyboard": [[{"text": T("Ayrıntıları gör|See the details|Details ansehen", lang), "url": details_link(full, lang)}]]})
    reply = json.dumps({"message_id": msg["message_id"], "allow_sending_without_reply": True})
    done = send("sendPhoto", {"chat_id": str(chat), "caption": caption(row, lang), "reply_markup": keys, "reply_parameters": reply}, {"photo": ("iddia.png", pages.claim_picture(row, lang), "image/png")})
    if not done:
        send("sendMessage", {"chat_id": chat, "text": caption(row, lang), "reply_markup": json.loads(keys)})
    usage.add("tg:answer")
    return "answer"
