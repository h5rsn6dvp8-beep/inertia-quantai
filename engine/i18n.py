"""Texts and numbers for what the server writes itself: claim pages, link previews, notifications.
Uses the same "tr|en|de" strings and the same lang/*.json packs as the page."""
from __future__ import annotations

import datetime as dt
import json
import re
from functools import lru_cache
from pathlib import Path

LANGS = {"tr": "Türkçe", "en": "English", "de": "Deutsch", "es": "Español", "fr": "Français", "pt": "Português", "ar": "العربية"}
MONTHS = {
    "tr": "Oca Şub Mar Nis May Haz Tem Ağu Eyl Eki Kas Ara", "en": "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec", "de": "Jan. Feb. März Apr. Mai Juni Juli Aug. Sept. Okt. Nov. Dez.", "es": "ene feb mar abr may jun jul ago sept oct nov dic",
    "fr": "janv. févr. mars avr. mai juin juil. août sept. oct. nov. déc.", "pt": "jan. fev. mar. abr. mai. jun. jul. ago. set. out. nov. dez.", "ar": "يناير فبراير مارس أبريل مايو يونيو يوليو أغسطس سبتمبر أكتوبر نوفمبر ديسمبر",
}


@lru_cache(maxsize=8)
def _pack(lang: str) -> dict:
    f = Path(__file__).resolve().parent.parent / "lang" / f"{lang}.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def pick(lang: str | None) -> str:
    return lang if lang in LANGS else "en"


def T(s: str, lang: str, /, **kw) -> str:
    a = s.split("|")
    out = a[0] if lang == "tr" else a[1] if lang == "en" else a[2] if lang == "de" else _pack(lang).get(a[1], a[1])
    return re.sub(r"\{(\w)\}", lambda m: str(kw.get(m.group(1), m.group(0))), out)


def num(v: float, lang: str, d: int = 0) -> str:
    s = f"{abs(v):,.{d}f}"
    if lang in ("tr", "de", "es", "pt"):
        s = s.translate(str.maketrans(",.", ".,"))
    elif lang == "fr":
        s = s.replace(",", "\u202f").replace(".", ",")
    return ("−" if v < 0 and s.strip("0.,") else "") + s


def pct(v: float, lang: str, d: int = 0, sign: bool = False) -> str:
    s = num(abs(v), lang, d)
    plus = ("−" if v < 0 else "+") if sign and s.strip("0.,") else ""
    return plus + (f"%{s}" if lang == "tr" else f"{s}\u00a0%" if lang in ("de", "fr", "es") else f"{s}%")


def day(iso: str, lang: str) -> str:
    d = dt.date.fromisoformat(iso[:10])
    m = MONTHS[lang].split()[d.month - 1]
    return f"{m} {d.day}, {d.year}" if lang == "en" else f"{d.day}. {m} {d.year}" if lang == "de" else f"{d.day} de {m} de {d.year}" if lang == "pt" else f"{d.day} {m} {d.year}"
