"""Public result pages: one address per claim, the archive, and the pictures link previews show.

A page never contains what the visitor typed. The sentence is rebuilt from the checked form and the
figures are computed by the server, so nobody can publish a name, an insult or an invented result.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import time
from html import escape
from pathlib import Path

from .claims import INDEX_NAMES
from .data import DataError
from .i18n import LANGS, T, day, num, pct
from .store import store

MAX_CLAIMS = 20000
FONTS = Path(__file__).resolve().parent.parent / "fonts"
ID = re.compile(r"^[A-Za-z0-9_-]{10}$")
NAMES = {"GC=F": "Altın|Gold|Gold", "SI=F": "Gümüş|Silver|Silber", "CL=F": "Ham petrol|Crude oil|Rohöl", "BTC-USD": "Bitcoin|Bitcoin|Bitcoin", "ETH-USD": "Ethereum|Ethereum|Ethereum", "^IXIC": "Nasdaq|Nasdaq|Nasdaq", "XU100.IS": "BIST 100|BIST 100|BIST 100",
         "^GSPC": "S&P 500|S&P 500|S&P 500", "^GDAXI": "DAX|DAX|DAX", "^N225": "Nikkei 225|Nikkei 225|Nikkei 225", "^FTSE": "FTSE 100|FTSE 100|FTSE 100", **{v: f"{k}|{k}|{k}" for k, v in INDEX_NAMES.items()}}
VERDICT = {
    "true": "İddia tutuyor|The claim holds|Die Behauptung stimmt", "understated": "Az bile söylenmiş|Even understated|Sogar untertrieben", "exaggerated": "Abartılı|Exaggerated|Übertrieben", "false": "Yanlış|False|Falsch",
    "sometimes": "Dönemine göre değişiyor|Depends on the period|Hängt vom Zeitraum ab", "red_flag": "Tehlike işareti|Red flag|Warnsignal", "ask_more": "Kanıt iste|Ask for proof|Verlange Belege", "plausible": "Olağan aralıkta|Within the usual range|Im üblichen Rahmen",
    "edge": "Şansla açıklanması zor|Hard to explain by luck|Schwer mit Glück zu erklären", "no_edge": "Şanstan ayırt edilemiyor|Cannot be told apart from luck|Nicht von Glück zu unterscheiden", "too_few": "Karar vermek için çok az işlem|Too few trades to judge|Zu wenige Trades für ein Urteil", "ahead": "Maaş enflasyonu geçmiş|Pay beat inflation|Das Gehalt schlug die Inflation", "even": "Enflasyonla başa baş|Level with inflation|Gleichauf mit der Inflation", "behind": "Maaş enflasyonun gerisinde kalmış|Pay fell behind inflation|Das Gehalt blieb hinter der Inflation",
    "never": "Kural hiç işlem açmamış|The rule never traded|Die Regel hat nie gehandelt",
}
FREQ = {"day": "günde|per day|pro Tag", "week": "haftada|per week|pro Woche", "month": "ayda|per month|pro Monat", "year": "yılda|per year|pro Jahr"}
RULE = {"rsi": "RSI|RSI|RSI", "ma": "Hareketli ortalama kesişimi|Moving average cross|Kreuzung gleitender Durchschnitte", "dip": "Düşünce al|Buy the dip|Rücksetzer kaufen"}


def name(sym: str, lang: str) -> str:
    if sym in NAMES:
        return T(NAMES[sym], lang)
    return "\u200e" + sym if lang == "ar" and sym[0].isdigit() else sym  # keeps 2222.SR in reading order


def times(v: float, lang: str) -> str:
    d = 0 if v >= 100 or abs(v - round(v)) < 0.005 else 1 if v >= 10 or abs(v * 10 - round(v * 10)) < 0.05 else 2
    return num(v, lang, d) + "×"


def gain(m: float, lang: str) -> str:
    return pct((m - 1) * 100, lang, 1 if abs(m - 1) < 0.1 else 0, sign=True)


def big(m: float, lang: str) -> str:
    return times(m, lang) if m >= 2 else gain(m, lang)


def span(f: dict, lang: str) -> str:
    if f.get("since"):
        return T("{y} yılından beri|since {y}|seit {y}", lang, y=f["since"])
    m = f.get("months") or 0
    y = m / 12
    if m >= 12 and abs(y - round(y)) < 0.02:
        return T("1 yıl|1 year|1 Jahr", lang) if round(y) == 1 else T("{n} yıl|{n} years|{n} Jahre", lang, n=round(y))
    return T("{n} ay|{n} months|{n} Monate", lang, n=num(m, lang, 0 if m == round(m) else 1))


def within(f: dict, lang: str) -> str:
    """The period as it stands inside a sentence."""
    if f.get("since"):
        return span(f, lang)
    m = f.get("months") or 0
    y = round(m / 12)
    if m >= 12 and abs(m / 12 - y) < 0.02:
        return T("1 yılda|in 1 year|in 1 Jahr", lang) if y == 1 else T("{n} yılda|in {n} years|in {n} Jahren", lang, n=y)
    return T("{n} ayda|in {n} months|in {n} Monaten", lang, n=num(m, lang, 0 if m == round(m) else 1))


def rule_text(f: dict, lang: str) -> str:
    p = f["params"]
    return f"RSI {p['buy']:g} / {p['sell']:g}" if f["rule"] == "rsi" else f"{T(RULE['ma'], lang)} {p['fast']:g} / {p['slow']:g}" if f["rule"] == "ma" else f"{T(RULE['dip'], lang)} (−{pct(p['drop'], lang)})"


def sentence(f: dict, lang: str) -> str:
    k = f["kind"]
    if k == "promise":
        x = pct(f["rate"], lang, 0 if f["rate"] == round(f["rate"]) else 1)
        return T("{f} {x} garantili getiri|{x} {f}, guaranteed|{x} {f}, garantiert" if f["sure"] else "{f} {x} getiri|{x} {f}|{x} {f}", lang, f=T(FREQ[f["freq"]], lang).capitalize() if lang == "tr" else T(FREQ[f["freq"]], lang), x=x)
    if k == "salary":
        up = f["claimed"] >= 1
        return T("Maaş {n} {x} arttı ({r})|Pay rose {x} {n} ({r})|Das Gehalt stieg {n} um {x} ({r})" if up else "Maaş {n} {x} düştü ({r})|Pay fell {x} {n} ({r})|Das Gehalt sank {n} um {x} ({r})", lang, n=within(f, lang), x=pct(abs(f["claimed"] - 1) * 100, lang), r=f["region"])
    a = name(f["symbols"][0], lang)
    if k == "return":
        return T("{s} {n} {x} kazandırdı|{s} made {x} {n}|{s} brachte {n} {x}" if f["claimed"] >= 1 else "{s} {n} {x} kaybettirdi|{s} lost {x} {n}|{s} verlor {n} {x}", lang, s=a, n=within(f, lang), x=big(f["claimed"], lang) if f["claimed"] >= 1 else pct((1 - f["claimed"]) * 100, lang)).replace("+", "")
    if k == "compare":
        return T("{a}, {b} karşısında önde ({n})|{a} beat {b} ({n})|{a} schlug {b} ({n})", lang, a=a, b=name(f["symbols"][1], lang), n=span(f, lang))
    return f"{a}: {rule_text(f, lang)}"


def view(row: dict, lang: str) -> dict:
    f, d = row["form"], row["result"]
    k, verdict = f["kind"], T(VERDICT[d["verdict"]], lang)
    if k == "return":
        w, h, use_x = d.get("windows"), d.get("home"), max(f["claimed"], d["actual"]) >= 3
        show = lambda m: times(m, lang) if use_x else gain(m, lang)
        a, b = (T("İddia|Claim|Behauptung", lang), show(f["claimed"])), (T("Gerçekte|In fact|Tatsächlich", lang), show(d["actual"]))
        facts = [(T("Yoldaki en sert düşüş|Worst drop on the way|Tiefster Rückgang", lang), pct(d["worst_dd"], lang, 0, True))]
        if w:
            facts.insert(0, (T("Bu sonuca ulaşan dönemlerin payı|Share of periods that reached it|Anteil der Zeiträume, die es erreichten", lang), pct(w["share"], lang)))
        if h and h["real_pct"] is not None:
            facts.append((T("Enflasyon sonrası|After inflation|Nach Inflation", lang) + f" ({h['currency']})", pct(h["real_pct"], lang, 0, True)))
    elif k == "compare":
        a, b = ((name(s, lang), big(m, lang)) for s, m in zip(f["symbols"], d["actual"]))
        facts = [(f"{name(s, lang)} · {T('En sert düşüş|Worst drop|Tiefster Rückgang', lang)}", pct(x, lang, 0, True)) for s, x in zip(f["symbols"], d["worst_dd"])]
        if d.get("windows"):
            facts.insert(0, (T("{x} önde bitiren dönemler|Periods {x} came out ahead|Zeiträume, in denen {x} vorn lag", lang, x=name(f["symbols"][0], lang)), pct(d["windows"]["share"], lang)))
    elif k == "salary":
        a, b = (T("Maaş|Pay|Gehalt", lang), gain(f["claimed"], lang)), (T("Fiyatlar|Prices|Preise", lang), gain(d["prices"], lang))
        facts = [(T("Alım gücü|Buying power|Kaufkraft", lang), pct(d["real_pct"], lang, 1 if abs(d["real_pct"]) < 10 else 0, True)), (T("Başa baş için gereken zam|Raise needed to break even|Nötige Erhöhung zum Ausgleich", lang), pct((d["prices"] - 1) * 100, lang, 0, True))]
    elif k == "promise":
        a = (T("Vaat|Promise|Versprechen", lang), f"{pct(f['rate'], lang, 0 if f['rate'] == round(f['rate']) else 1)}")
        b = (T("Yılda ettiği|Makes per year|Macht im Jahr", lang), "> 10⁹ %" if d["yearly_pct"] is None else pct(d["yearly_pct"], lang, 0, True))
        g = d["growth"]["5"]
        facts = [(T("1.000 birim, 5 yıl sonra|1,000 units, after 5 years|1.000 Einheiten, nach 5 Jahren", lang), num(1000 * g, lang) if g and g < 1e9 else "> 10¹²")]
        if d["sp500_yearly_pct"] is not None:
            facts.append((T("S&P 500, yıllık ortalama (15 yıl)|S&P 500, yearly average (15 years)|S&P 500, Jahresdurchschnitt (15 Jahre)", lang), pct(d["sp500_yearly_pct"], lang)))
    else:
        a, b = (T("Kural|Rule|Regel", lang), big(d["actual"], lang)), (T("Hiç dokunmasaydın|Just holding|Einfach halten", lang), big(d["hold"], lang))
        facts = [(T("Şans payı|Luck share|Glücksanteil", lang), pct(d["luck_pct"], lang)), (T("İşlem sayısı|Trades|Trades", lang), num(d["trades"], lang)), (T("En sert düşüş|Worst drop|Tiefster Rückgang", lang), pct(d["worst_dd"], lang, 0, True))]
    return {"title": sentence(f, lang), "verdict": verdict, "a": a, "b": b, "facts": facts, "series": d.get("series"), "until": d.get("end"), "from": d.get("start")}


# --------------------------------------------------------------------------- storing
def claim_id(form: dict) -> str:
    return base64.urlsafe_b64encode(hashlib.sha256(json.dumps(form, sort_keys=True).encode()).digest()).decode()[:10]


def save(form: dict, result: dict) -> str:
    """Same claim, same address: a second visitor raises the counter instead of adding a page."""
    cid, db, now = claim_id(form), store(), time.time()
    s = result.get("series")
    if s and len(s["value"]) > 140:
        step = len(s["value"]) / 139
        at = [min(len(s["value"]) - 1, round(i * step)) for i in range(140)]
        result = {**result, "series": {k: [v[i] for i in at] for k, v in s.items()}}
    db.run("INSERT INTO claims (id, payload, hits, created, checked) VALUES (?, ?, 1, ?, ?) ON CONFLICT (id) DO UPDATE SET payload = excluded.payload, hits = claims.hits + 1, checked = excluded.checked", (cid, json.dumps({"form": form, "result": result}), now, now))
    if db.run("SELECT COUNT(*) FROM claims")[0][0][0] > MAX_CLAIMS:
        db.run("DELETE FROM claims WHERE id IN (SELECT id FROM claims ORDER BY hits, checked LIMIT 500)")
    return cid


def load(cid: str) -> dict:
    rows = store().run("SELECT payload, hits, checked FROM claims WHERE id = ?", (cid,))[0] if ID.match(cid) else []
    if not rows:
        raise DataError("no_claim", "This claim page does not exist.", 404)
    return {**json.loads(rows[0][0]), "id": cid, "hits": rows[0][1], "checked": rows[0][2]}


def listing(lang: str, order: str = "hits", limit: int = 40) -> list[dict]:
    rows, _ = store().run(f"SELECT id, payload, hits, checked FROM claims ORDER BY {'hits DESC, checked DESC' if order == 'hits' else 'checked DESC'} LIMIT ?", (limit,))
    out = []
    for cid, p, hits, checked in rows:
        x = json.loads(p)
        v = view(x, lang)
        out.append({"id": cid, "title": v["title"], "verdict": v["verdict"], "a": v["a"], "b": v["b"], "hits": hits, "checked": time.strftime("%Y-%m-%d", time.gmtime(checked))})
    return out


# --------------------------------------------------------------------------- html
CSS = """:root{--bg:#f5f5f6;--card:#fff;--ink:#09090b;--soft:#52525b;--line:#dfdfe4;--on:#fff}@media(prefers-color-scheme:dark){:root{--bg:#0b0b0d;--card:#151518;--ink:#f4f4f5;--soft:#a1a1aa;--line:#2c2c31;--on:#09090b}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.6 Inter,'Segoe UI',system-ui,Arial,sans-serif}main{max-width:760px;margin:0 auto;padding:28px 16px 56px}a{color:inherit}header{display:flex;justify-content:space-between;gap:12px;font-weight:700;font-size:.85rem;margin-bottom:28px}header a{text-decoration:none}
h1{font-size:clamp(1.5rem,5vw,2.3rem);line-height:1.2;letter-spacing:-.02em;margin:0 0 20px;text-wrap:balance}h2{font-size:1.1rem;margin:32px 0 10px}.v{font-size:1.45rem;font-weight:800;margin:20px 0 6px}.pair{display:grid;grid-template-columns:1fr 1fr;border:1px solid var(--ink);border-radius:8px;overflow:hidden}.pair div{padding:18px 16px;background:var(--card);min-width:0}.pair div+div{background:var(--ink);color:var(--on)}.pair span{display:block;font-size:.85rem;font-weight:600}.pair b{display:block;font-size:clamp(1.5rem,8vw,3.2rem);line-height:1.15;font-weight:800;overflow-wrap:anywhere}
dl{margin:18px 0}dl div{display:flex;justify-content:space-between;gap:16px;padding:10px 0;border-top:1px solid var(--line)}dt{color:var(--soft)}dd{margin:0;font-weight:700;white-space:nowrap}svg{width:100%;height:auto;display:block;margin:18px 0 6px}.n{color:var(--soft);font-size:.86rem}.go{display:inline-block;background:var(--ink);color:var(--on);padding:12px 20px;border-radius:6px;font-weight:700;text-decoration:none;margin:10px 10px 0 0}.alt{background:none;color:var(--ink);border:1px solid var(--ink)}
ul{list-style:none;padding:0;margin:0}li{border-top:1px solid var(--line)}li a{display:flex;flex-wrap:wrap;justify-content:space-between;gap:4px 16px;padding:12px 0;text-decoration:none}li a:hover b{text-decoration:underline}li span{color:var(--soft)}.l{display:flex;flex-wrap:wrap;gap:6px 14px;margin-top:34px;font-size:.86rem}"""


def _shell(title: str, desc: str, path: str, lang: str, origin: str, body: str, image: str | None = None, index: bool = True) -> str:
    e, here = escape, f"{origin}{path}?l={lang}"
    og = f'<meta property="og:image" content="{e(origin + image)}"><meta property="og:image:width" content="1200"><meta property="og:image:height" content="630"><meta name="twitter:card" content="summary_large_image">' if image else ""
    alt = "".join(f'<link rel="alternate" hreflang="{c}" href="{e(origin + path)}?l={c}">' for c in LANGS) if index else '<meta name="robots" content="noindex">'
    links = "".join(f'<a href="{e(path)}?l={c}" lang="{c}">{n}</a>' for c, n in LANGS.items())
    return f"""<!DOCTYPE html><html lang="{lang}" dir="{'rtl' if lang == 'ar' else 'ltr'}"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{e(title)} · Inertia Quant</title><meta name="description" content="{e(desc)}"><link rel="canonical" href="{e(here)}">{alt}<link rel="icon" href="/icon.svg"><meta property="og:type" content="article"><meta property="og:site_name" content="Inertia Quant"><meta property="og:title" content="{e(title)}"><meta property="og:description" content="{e(desc)}"><meta property="og:url" content="{e(here)}">{og}<style>{CSS}</style></head><body><main><header><a href="/?lang={lang}">INERTIA QUANT</a><a href="/claims?l={lang}">{T("İddia Arşivi|Claim Archive|Behauptungs-Archiv", lang)}</a></header>{body}<nav class="l">{links}</nav><p class="n">{T("Yatırım tavsiyesi değildir|Not investment advice|Keine Anlageberatung", lang)}</p></main></body></html>"""


def _svg(s: dict) -> str:
    import math

    lines = [[math.log(max(v, 1e-9)) for v in s[k]] for k in ("value", "claimed")]
    lo, hi = min(map(min, lines)), max(map(max, lines))
    path = lambda L: " ".join(f"{'M' if i == 0 else 'L'}{i / (len(L) - 1) * 720:.1f} {212 - (v - lo) / ((hi - lo) or 1) * 204:.1f}" for i, v in enumerate(L))
    return f'<svg viewBox="0 0 720 220" role="img" aria-hidden="true"><path d="{path(lines[1])}" fill="none" stroke="currentColor" stroke-opacity=".45" stroke-width="2" stroke-dasharray="7 6"/><path d="{path(lines[0])}" fill="none" stroke="currentColor" stroke-width="3" stroke-linejoin="round"/></svg>'


def claim_page(row: dict, lang: str, origin: str) -> str:
    v, e = view(row, lang), escape
    when = time.strftime("%Y-%m-%d", time.gmtime(row["checked"]))
    legend = {"return": ("Gerçek yol|What happened|Tatsächlicher Verlauf", "İddia edilen yol|Claimed path|Behaupteter Verlauf"), "strategy": ("Kural|Rule|Regel", "Tut|Hold|Halten")}.get(row["form"]["kind"])
    keys = [name(s, lang) for s in row["form"]["symbols"]] if row["form"]["kind"] == "compare" else [T(x, lang) for x in legend] if legend else []
    chart = f'{_svg(v["series"])}<p class="n">━ {e(keys[0])} &nbsp; ┅ {e(keys[1])}{" · " + day(v["from"], lang) + " – " + day(v["until"], lang) if v["from"] else ""}</p>' if v["series"] else ""
    facts = "".join(f"<div><dt>{e(a)}</dt><dd><bdi>{e(b)}</bdi></dd></div>" for a, b in v["facts"])
    body = f"""<h1>{e(v['title'])}</h1><div class="pair"><div><span>{e(v['a'][0])}</span><b><bdi>{e(v['a'][1])}</bdi></b></div><div><span>{e(v['b'][0])}</span><b><bdi>{e(v['b'][1])}</bdi></b></div></div><p class="v">{e(v['verdict'])}</p><dl>{facts}</dl>{chart}
<a class="go" href="/?tab=tab-claim&amp;claim={row['id']}&amp;lang={lang}">{T("Ayrıntılar ve güncel hesap|Details and a fresh check|Details und aktuelle Prüfung", lang)}</a><a class="go alt" href="/?tab=tab-claim&amp;lang={lang}">{T("Kendi iddianı denetle|Check your own claim|Eigene Behauptung prüfen", lang)}</a>
<p class="n">{e(T("Bu sayfa {d} tarihindeki fiyatlarla hesaplandı. Sonuç fiyatlardan çıkar, bir yapay zekâdan değil.|Computed with prices as of {d}. The verdict comes from prices, not from an AI.|Berechnet mit Kursen vom {d}. Das Urteil stammt aus Kursen, nicht von einer KI.", lang, d=day(when, lang)))}</p>"""
    return _shell(v["title"], f"{v['a'][0]}: {v['a'][1]} · {v['b'][0]}: {v['b'][1]} → {v['verdict']}", f"/c/{row['id']}", lang, origin, body, f"/c/{row['id']}.png?l={lang}")


def archive_page(lang: str, origin: str) -> str:
    e = escape
    li = lambda rows: "".join(f'<li><a href="/c/{x["id"]}?l={lang}"><b>{e(x["title"])}</b><span>{e(x["verdict"])}</span></a></li>' for x in rows)
    top, new = listing(lang, "hits", 60), listing(lang, "new", 30)
    title = T("İddia Arşivi|Claim Archive|Behauptungs-Archiv", lang)
    desc = T("Sınanan yatırım iddiaları ve gerçek fiyatlarla çıkan sonuçlar.|Investment claims people tested, and what real prices say.|Geprüfte Anlage-Behauptungen und was echte Kurse dazu sagen.", lang)
    lists = f"<h2>{T('En çok sınananlar|Most checked|Am häufigsten geprüft', lang)}</h2><ul>{li(top)}</ul>" + (f"<h2>{T('Son sınananlar|Latest|Zuletzt geprüft', lang)}</h2><ul>{li(new)}</ul>" if len(top) > 8 else "") if top else f"<p>{T('Arşiv henüz boş. İlk iddiayı sen ekle.|The archive is still empty. Add the first claim.|Das Archiv ist noch leer. Füge die erste Behauptung hinzu.', lang)}</p>"
    return _shell(title, desc, "/claims", lang, origin, f'<h1>{title}</h1><p>{desc}</p><a class="go" href="/?tab=tab-claim&amp;lang={lang}">{T("Kendi iddianı denetle|Check your own claim|Eigene Behauptung prüfen", lang)}</a>{lists}<p class="n">{T("Arşivde kişi adı ya da yazılan cümle yer almaz; yalnızca ölçülen iddia durur.|The archive holds no names and no typed sentences, only the measured claim.|Das Archiv enthält keine Namen und keine getippten Sätze, nur die gemessene Behauptung.", lang)}</p>')


def duel_page(gid: str, g: dict, lang: str, origin: str) -> str:
    title = T("Arkadaşın sana meydan okuyor|A friend challenges you|Ein Freund fordert dich heraus", lang)
    desc = duel_line(g, lang)
    squares = "".join("■" if x else "□" for x in g["right"])
    body = f'<h1>{title}</h1><p class="v" dir="ltr">{squares}</p><p>{escape(desc)}</p><p>{T("Aynı gizli grafik seni bekliyor: 12 karar, gerçek bir geçmiş. Bitirince iki sonuç yan yana görünür.|The same hidden chart is waiting: twelve decisions on real history. When you finish, both results appear side by side.|Derselbe verborgene Chart wartet: zwölf Entscheidungen auf echter Vergangenheit. Danach stehen beide Ergebnisse nebeneinander.", lang)}</p><a class="go" href="/?tab=tab-daily&amp;duel={gid}&amp;lang={lang}">{T("Oyna|Play|Spielen", lang)}</a>'
    return _shell(title, desc, f"/d/{gid}", lang, origin, body, f"/d/{gid}.png?l={lang}", index=False)


def duel_line(g: dict, lang: str) -> str:
    # The holding result would give away the direction of the chart, so it stays hidden until the end.
    return T("12 adımın {a} tanesinde doğru taraftaydı ve hiç dokunmayanı {r}.|On the right side in {a} of 12 steps, and {r} doing nothing.|In {a} von 12 Schritten auf der richtigen Seite, das Nichtstun {r}.", lang, a=sum(g["right"]), r=T("geçti|beat|geschlagen" if g["edge_pct"] > 0 else "geçemedi|did not beat|nicht geschlagen", lang))


# --------------------------------------------------------------------------- preview picture
def picture(kicker: str, title: str, pair: list[tuple[str, str]] | None, verdict: str, lang: str) -> bytes:
    from PIL import Image, ImageDraw, ImageFont, features

    ar = lang == "ar"
    shaped = features.check("raqm") and features.check("fribidi")
    W, H, M, ink = 1200, 630, 64, (9, 9, 11)
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    is_ar = lambda t: any("\u0600" <= ch <= "\u06ff" for ch in t)
    font = lambda z, bold, t: ImageFont.truetype(str(FONTS / f"{'NotoSansArabic' if is_ar(t) else 'Inter'}_{'800ExtraBold' if bold else '500Medium'}.ttf"), z)

    def put(t: str, x: float, y: float, z: int, bold=True, fill=ink, width=W, end=False):
        t = t.replace("\u200e", "")
        while z > 18 and d.textlength(t, font=font(z, bold, t)) > width:
            z -= 2
        kw = {"direction": "rtl" if ar and is_ar(t) else "ltr"} if shaped else {}
        d.text((x, y), t, font=font(z, bold, t), fill=fill, anchor="rs" if end else "ls", **kw)

    # Latin glyphs are missing from the Arabic font, so mixed lines are drawn run by run.
    def line(t: str, y: float, z: int, bold=True, fill=ink, x0=M, x1=W - M):
        if not is_ar(t):
            return put(t, x1 if ar else x0, y, z, bold, fill, x1 - x0, end=ar)
        runs = [r for r in re.findall(r"[\u0600-\u06ff\u200f،؛؟]+(?:\s+[\u0600-\u06ff،؛؟]+)*|[^\u0600-\u06ff]+", t) if r.strip()]
        size = lambda z: sum(d.textlength(r.strip(), font=font(z, bold, r)) + z * 0.28 for r in runs)
        while z > 18 and size(z) > x1 - x0:
            z -= 2
        x = x1
        for r in runs:
            put(r.strip(), x, y, z, bold, fill, W, end=True)
            x -= d.textlength(r.strip(), font=font(z, bold, r)) + z * 0.28

    put("INERTIA QUANT", M, 84, 28)
    put(kicker, W - M, 84, 26, False, (99, 99, 107), end=True)
    if pair:
        line(title, 172, 54)
        half = (W - 2 * M) // 2
        d.rectangle([M, 214, W - M, 454], outline=ink, width=3)
        left = M if ar else M + half
        d.rectangle([left, 214, left + half, 454], fill=ink)
        for i, (lb, v) in enumerate(pair):
            x = (M + half if i == 0 else M) if ar else (M if i == 0 else M + half)
            col = "white" if i else ink
            line(lb, 266, 30, False, col, x + 30, x + half - 30)
            put(v, x + half - 30 if ar else x + 30, 404, 112, True, col, half - 60, end=ar)
        line(verdict, 552, 58)
    else:
        line(title, 240, 66)
        put(verdict, W - M if ar else M, 400, 92, end=ar) if not is_ar(verdict) else line(verdict, 400, 60)
    b = io.BytesIO()
    im.save(b, "PNG")
    return b.getvalue()


def _drawable(lang: str) -> str:
    """Arabic letters need a shaping library; a server without it gets the English picture instead of broken text."""
    from PIL import features

    return "en" if lang == "ar" and not (features.check("raqm") and features.check("fribidi")) else lang


def claim_picture(row: dict, lang: str) -> bytes:
    lang = _drawable(lang)
    v = view(row, lang)
    return picture(T("İddia Denetçisi|Claim Checker|Behauptungs-Check", lang), v["title"], [v["a"], v["b"]], v["verdict"], lang)


def duel_picture(g: dict, no: int, lang: str) -> bytes:
    lang = _drawable(lang)
    return picture(f"{T('Günün Grafiği|Chart of the Day|Chart des Tages', lang)} #{no}", T("Sen ne yapardın?|What would you have done?|Was hättest du getan?", lang), None, "".join("■" if x else "□" for x in g["right"]), lang)
