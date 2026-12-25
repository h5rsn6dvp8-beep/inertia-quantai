"""INERTIA QUANT 5.2 - API server.

Run:  uvicorn server:app --host 0.0.0.0 --port 8000
Settings (all optional) are documented in .env.example.
"""
from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
import re
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

import httpx
import pandas as pd
from fastapi import FastAPI, Header, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from pydantic import BaseModel, Field

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from engine import alerts, claims, classroom, daily, data, decisions, i18n, pages, quant, reminders, telegram, track, usage
from engine.data import DataError, aligned_prices, clean_symbols
from engine.store import store
from rag_engine import compare, qa_chain, sec_fetcher
from rag_engine.parser_chunker import drop_upload, index_filing, save_upload

VERSION = "5.2.0"
ROOT = Path(__file__).resolve().parent
log = logging.getLogger("inertia")


async def alert_loop():
    while True:
        await asyncio.sleep(300)
        try:
            await asyncio.to_thread(alerts.check)
        except Exception:
            log.exception("alert check failed")
        try:
            await asyncio.to_thread(reminders.check)
        except Exception:
            log.exception("reminder check failed")
        try:
            await asyncio.to_thread(usage.flush)
        except Exception:
            log.exception("usage not saved")


async def track_loop():
    await asyncio.sleep(90)  # visitors first
    while True:
        try:
            await asyncio.to_thread(track.log_today)
        except Exception:
            log.exception("signal log failed")
        await asyncio.sleep(3600)


@asynccontextmanager
async def lifespan(_: FastAPI):
    tasks = [asyncio.create_task(alert_loop()), asyncio.create_task(track_loop()), asyncio.create_task(asyncio.to_thread(telegram.register))]
    yield
    for t in tasks:
        t.cancel()
    try:
        await asyncio.to_thread(usage.flush)
    except Exception:
        log.exception("usage not saved")


app = FastAPI(title="INERTIA QUANT", version=VERSION, lifespan=lifespan)
app.add_middleware(GZipMiddleware, minimum_size=1200)
app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",")], allow_credentials=False, allow_methods=["*"], allow_headers=["*"])

# --------------------------------------------------------------------------- limits & errors
_HITS: dict[str, deque] = defaultdict(deque)
LIMITS = {"/api/sec-ai": 12, "/api/report": 12, "/api/claim": 30, "/api/plan": 15, "/api/vault": 20, "/api/alerts": 30, "/api/reminders": 30, "/api/class": 90, "/api/telegram": 600, "/api/usage": 60, "/c/": 90, "/d/": 60}


# Railway reports the visitor in X-Real-IP. Other hosts: the last X-Forwarded-For hop, unless CLIENT_IP_HEADER names one.
IP_HEADER = os.getenv("CLIENT_IP_HEADER") or ("x-real-ip" if os.getenv("RAILWAY_PROJECT_ID") else "")


def client_ip(req: Request) -> str:
    if IP_HEADER and req.headers.get(IP_HEADER):
        return req.headers[IP_HEADER].strip()
    # Behind a proxy the last hop it appended is the address it saw; earlier ones can be forged.
    fwd = req.headers.get("x-forwarded-for", "")
    return fwd.split(",")[-1].strip() if fwd and os.getenv("TRUST_PROXY", "1") == "1" else (req.client.host if req.client else "?")


@app.middleware("http")
async def guard(req: Request, call_next):
    path = req.url.path
    if path.startswith("/api/") and req.method != "OPTIONS":
        if int(req.headers.get("content-length") or 0) > (4_000_000 if path == "/api/report" else 1_500_000):
            return JSONResponse({"code": "too_large", "detail": "Request too large."}, 413)
        group = next((g for g in LIMITS if path.startswith(g)), "/api")
        cap, now, q = LIMITS.get(group, 120), time.time(), _HITS[f"{client_ip(req)}|{group}"]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= cap:
            return JSONResponse({"code": "slow_down", "detail": "Too many requests; try again in a minute."}, 429, headers={"Retry-After": "60"})
        q.append(now)
        if len(_HITS) > 5000:
            for k in [k for k, v in _HITS.items() if not v or now - v[-1] > 60]:
                _HITS.pop(k, None)
    res = await call_next(req)
    res.headers["X-Content-Type-Options"] = "nosniff"
    res.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return res


@app.exception_handler(DataError)
async def on_data_error(_, e: DataError):
    return JSONResponse({"code": e.code, "detail": e.message, "info": e.info}, e.status)


@app.exception_handler(sec_fetcher.FilingError)
async def on_filing_error(_, e):
    return JSONResponse({"code": e.code, "detail": e.message}, 502 if e.code.startswith("sec_") else 404)


@app.exception_handler(RequestValidationError)
async def on_invalid(_, e: RequestValidationError):
    x = e.errors()[0]
    return JSONResponse({"code": "invalid", "detail": f"{'.'.join(map(str, x['loc'][1:]))}: {x['msg']}"}, 422)


@app.exception_handler(Exception)
async def on_crash(_, e: Exception):
    log.exception("unhandled", exc_info=e)
    return JSONResponse({"code": "server_error", "detail": "Unexpected server error."}, 500)


run = asyncio.to_thread
Period = Literal["1mo", "3mo", "6mo", "1y", "2y", "3y", "5y", "10y", "max"]


def base_ccy(c: Optional[str]) -> Optional[str]:
    if not c:
        return None
    c = c.upper()
    if c not in data.BASES:
        raise DataError("bad_currency", f"Unsupported currency {c}.", 400)
    return c


# --------------------------------------------------------------------------- frontend
STATIC = {"manifest.webmanifest": "application/manifest+json", "sw.js": "text/javascript", "icon.svg": "image/svg+xml", "inertia_client.py": "text/x-python; charset=utf-8", "icon-192.png": "image/png", "icon-512.png": "image/png"}


@app.head("/", include_in_schema=False)
@app.get("/", include_in_schema=False)
async def home():
    return FileResponse(ROOT / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/lang/{code}.json", include_in_schema=False)
async def language(code: str):
    f = ROOT / "lang" / f"{code}.json"
    if not re.fullmatch(r"[a-z]{2}", code) or not f.exists():
        return JSONResponse({"code": "not_found", "detail": "No such language."}, 404)
    return FileResponse(f, media_type="application/json", headers={"Cache-Control": "public, max-age=3600"})


def origin(req: Request) -> str:
    """Address used in links and previews: PUBLIC_URL, or the host the visitor asked for."""
    fixed = os.getenv("PUBLIC_URL", "").rstrip("/")
    if fixed:
        return fixed
    host = req.headers.get("host", "")
    if not re.fullmatch(r"[A-Za-z0-9.-]{1,200}(:\d{1,5})?", host):
        return ""
    proto = req.headers.get("x-forwarded-proto", req.url.scheme).split(",")[0].strip()
    return f"{'https' if proto == 'https' else 'http'}://{host}"


def page_lang(req: Request, l: Optional[str]) -> str:
    want = l or req.headers.get("accept-language", "en")[:2].lower()
    return i18n.pick(want)


def missing_page(lang: str) -> HTMLResponse:
    t = i18n.T("Bu sayfa artık yok.|This page is gone.|Diese Seite gibt es nicht mehr.", lang)
    return HTMLResponse(pages._shell(t, t, "/claims", lang, "", f'<h1>{t}</h1><a class="go" href="/?lang={lang}">INERTIA QUANT</a>', index=False), 404)


HTML_HEAD = {"Cache-Control": "public, max-age=300", "Vary": "Accept-Language", "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; img-src 'self'; base-uri 'none'; form-action 'none'"}
PIC_HEAD = {"Cache-Control": "public, max-age=86400"}


@app.get("/c/{cid}.png", include_in_schema=False)
async def claim_png(cid: str, l: str = "en"):
    lang = i18n.pick(l)
    return Response(await run(lambda: pages.claim_picture(pages.load(cid), lang)), media_type="image/png", headers=PIC_HEAD)


@app.head("/c/{cid}", include_in_schema=False)
@app.get("/c/{cid}", include_in_schema=False)
async def claim_html(cid: str, req: Request, l: Optional[str] = None):
    lang = page_lang(req, l)
    try:
        row = await run(pages.load, cid)
    except DataError:
        return missing_page(lang)
    return HTMLResponse(pages.claim_page(row, lang, origin(req)), headers=HTML_HEAD)


@app.get("/d/{gid}.png", include_in_schema=False)
async def duel_png(gid: str, l: str = "en"):
    lang = i18n.pick(l)

    def work():
        d = daily.duel(gid)
        return pages.duel_picture(d, d["no"], lang)

    return Response(await run(work), media_type="image/png", headers=PIC_HEAD)


@app.head("/d/{gid}", include_in_schema=False)
@app.get("/d/{gid}", include_in_schema=False)
async def duel_html(gid: str, req: Request, l: Optional[str] = None):
    lang = page_lang(req, l)
    try:
        d = await run(daily.duel, gid)
    except DataError:
        return missing_page(lang)
    return HTMLResponse(pages.duel_page(gid, {"right": d["right"], "edge_pct": 1 if d["beat"] else -1}, lang, origin(req)), headers=HTML_HEAD)


@app.get("/claims", include_in_schema=False)
async def archive_html(req: Request, l: Optional[str] = None):
    return HTMLResponse(await run(pages.archive_page, page_lang(req, l), origin(req)), headers=HTML_HEAD)


@app.get("/stats", include_in_schema=False)
async def stats_page():
    return FileResponse(ROOT / "stats.html", headers={"Cache-Control": "no-store", "X-Robots-Tag": "noindex"})


@app.get("/robots.txt", include_in_schema=False)
async def robots(req: Request):
    return Response(f"User-agent: *\nDisallow: /api/\nDisallow: /d/\nSitemap: {origin(req)}/sitemap.xml\n", media_type="text/plain")


@app.get("/sitemap.xml", include_in_schema=False)
async def sitemap(req: Request):
    o = origin(req).replace("&", "&amp;")
    rows, _ = await run(lambda: store().run("SELECT id, checked FROM claims ORDER BY hits DESC LIMIT 5000"))
    urls = f"<url><loc>{o}/</loc></url><url><loc>{o}/claims</loc></url>" + "".join(f"<url><loc>{o}/c/{i}</loc><lastmod>{time.strftime('%Y-%m-%d', time.gmtime(t))}</lastmod></url>" for i, t in rows)
    return Response(f'<?xml version="1.0" encoding="UTF-8"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{urls}</urlset>', media_type="application/xml")


@app.post("/share", include_in_schema=False)
async def share_target():
    """Reached only when the service worker is not running yet; it normally handles shared pictures."""
    return RedirectResponse("/?tab=tab-claim", 303)


@app.get("/{name}", include_in_schema=False)
async def static_file(name: str):
    if name not in STATIC:
        return JSONResponse({"code": "not_found", "detail": "Not found."}, 404)
    return FileResponse(ROOT / ("clients/" + name if name.endswith(".py") else name), media_type=STATIC[name], headers={"Cache-Control": "no-cache" if name == "sw.js" else "public, max-age=86400"})


@app.head("/api/health", include_in_schema=False)
@app.get("/api/health")
async def health():
    # Must answer 200 even without a database: hosts use this address to decide whether the app started.
    try:
        storage = (await asyncio.wait_for(run(store), 4)).kind
    except Exception as e:
        log.error("storage unavailable: %s", type(e).__name__)
        storage = "unavailable"
    return {"ok": True, "version": VERSION, "storage": storage, "language_model": qa_chain.model_ready(), "sec_contact": bool(os.getenv("SEC_CONTACT_EMAIL")), "cron": bool(os.getenv("CRON_KEY")), "telegram": telegram._me["name"] if telegram.token() else ""}


# --------------------------------------------------------------------------- markets
@app.get("/api/regions")
async def regions():
    return {k: {"currency": v[0], "index": v[2], "watchlist": v[3]} for k, v in data.REGIONS.items()}


@app.get("/api/markets/live")
async def live(region: str = "TR", refresh: bool = False):
    return await run(data.live_markets, region.upper(), refresh)


@app.get("/api/search")
async def search(q: str = ""):
    return {"results": await run(data.search_symbols, q)}


@app.websocket("/ws/live")
async def ws_live(ws: WebSocket, region: str = "TR"):
    await ws.accept()
    try:
        while True:
            try:
                await ws.send_json(await run(data.live_markets, region.upper(), False))
            except DataError:
                pass  # keep the socket; the next round may succeed
            await asyncio.sleep(30)
    except (WebSocketDisconnect, RuntimeError):
        pass


@app.get("/api/chart/{symbol}")
async def chart(symbol: str, period: Period = "6mo", base: Optional[str] = None):
    def work():
        sym = clean_symbols([symbol])[0]
        px, info = aligned_prices([sym], period, base_ccy(base), 5)
        s = px[sym]
        return {"symbol": sym, "currency": info["converted_to"] or data.MINOR.get(info["currencies"][sym], (info["currencies"][sym],))[0], "dates": [d.strftime("%Y-%m-%d") for d in s.index], "close": [float(f"{v:.8g}") for v in s]}

    return await run(work)


# --------------------------------------------------------------------------- portfolio construction
class OptimiseIn(BaseModel):
    tickers: list[str] = Field(max_length=60)
    period: Period = "2y"
    risk_free_rate: float = Field(4.25, ge=-5, le=200)
    simulations: int = 1200
    method: Literal["sample", "ledoit_wolf", "hrp"] = "sample"
    min_weight: float = Field(0, ge=0, le=1)
    max_weight: float = Field(1, gt=0, le=1)
    base: Optional[str] = None


@app.post("/api/optimize")
async def optimise(q: OptimiseIn):
    def work():
        px, info = aligned_prices(clean_symbols(q.tickers, 25), q.period, base_ccy(q.base))
        return {**quant.optimise(px, q.risk_free_rate, q.method, q.simulations, q.min_weight, q.max_weight), "info": info}

    return await run(work)


class BacktestIn(BaseModel):
    weights: dict[str, float]
    benchmark: str = "SPY"
    period: Period = "3y"
    initial_capital: float = Field(10000, gt=0, le=1e12)
    rebalance: Literal["none", "monthly", "quarterly", "yearly"] = "monthly"
    cost_bps: float = Field(0, ge=0, le=500)
    risk_free_rate: float = Field(4.25, ge=-5, le=200)
    base: Optional[str] = None


def tidy_weights(w: dict[str, float]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in w.items():
        k = clean_symbols([k])[0]
        out[k] = out.get(k, 0) + v
    return out


@app.post("/api/backtest")
async def do_backtest(q: BacktestIn):
    def work():
        w = tidy_weights(q.weights)
        bench = clean_symbols([q.benchmark])[0] if q.benchmark else None
        px, info = aligned_prices(clean_symbols([*w, *([bench] if bench else [])], 26), q.period, base_ccy(q.base))
        lost = [t for t in w if t in info["missing"]]
        if lost:  # silently re-weighting would answer a different question
            raise DataError("missing_symbols", "No price data for: " + ", ".join(lost), 404, symbols=lost)
        return {**quant.backtest(px, w, bench, q.initial_capital, q.rebalance, q.cost_bps, q.risk_free_rate), "info": info}

    return await run(work)


class LensIn(BaseModel):
    weights: dict[str, float]
    region: str = "TR"
    currency: Optional[str] = None
    period: Period = "5y"
    first: float = Field(10000, ge=0, le=1e13)
    monthly: float = Field(0, ge=0, le=1e13)
    current_inflation: Optional[float] = Field(None, ge=-20, le=2000)


@app.post("/api/lens")
async def reality_lens(q: LensIn):
    def work():
        reg = q.region.upper() if q.region.upper() in data.REGIONS else "US"
        ccy, _, index, _ = data.REGIONS[reg]
        base = base_ccy(q.currency) or ccy
        w = tidy_weights(q.weights)
        alts = {"gold": "GC=F", "sp500": "^GSPC", "home_index": index}
        if index == "^GSPC":
            alts.pop("home_index")
        alts = {k: s for k, s in alts.items() if s not in w}
        px, info = aligned_prices(clean_symbols([*w, *alts.values()], 20), q.period, base)
        lost = [t for t in w if t in info["missing"]]
        if lost:
            raise DataError("missing_symbols", "No price data for: " + ", ".join(lost), 404, symbols=lost)
        if base != "USD":
            fx = data.raw_closes([data.fx_symbol(base)], q.period).iloc[:, 0]
            px["USD_CASH"] = fx.reindex(px.index.union(fx.index)).ffill().bfill().reindex(px.index)
            alts["dollar"] = "USD_CASH"
        cost = data.home_prices(px.index, reg, q.current_inflation)
        out = quant.lens(px, w, alts, cost["level"], q.first, q.monthly)
        return {**out, "currency": base, "region": reg, "home_index": index, "info": info, "inflation_by_year": cost["by_year"], "inflation_estimated_years": cost["estimated"], "inflation_source": cost["source"], "inflation_until": cost["until"]}

    return await run(work)


class ScreenerIn(BaseModel):
    tickers: list[str] = Field(max_length=80)


@app.post("/api/screener")
async def screener(q: ScreenerIn):
    def work():
        syms = clean_symbols(q.tickers, 40)
        px = data.raw_closes(syms, "1y")
        rows = [r for s in syms if s in px.columns and (r := quant.screen_row(s, px[s]))]
        return {"signals": rows, "missing": [s for s in syms if s not in {r["ticker"] for r in rows}]}

    return await run(work)


class BotIn(BaseModel):
    ticker: str
    period: Period = "1y"
    initial_cash: float = Field(10000, gt=0, le=1e12)
    rsi_buy: float = Field(38, ge=1, le=99)
    rsi_sell: float = Field(72, ge=1, le=99)
    cost_bps: float = Field(10, ge=0, le=500)


@app.post("/api/bot/simulate")
async def bot(q: BotIn):
    def work():
        sym = clean_symbols([q.ticker])[0]
        px, info = aligned_prices([sym], q.period)
        return {"ticker": sym, "currency": info["currencies"][sym], **quant.rule_bot(px[sym], q.initial_cash, q.rsi_buy, q.rsi_sell, q.cost_bps)}

    return await run(work)


class Holding(BaseModel):
    ticker: str
    qty: float = Field(gt=0, le=1e12)
    avg_cost: float = Field(ge=0, le=1e12)
    currency: str = "USD"


class PortfolioIn(BaseModel):
    items: list[Holding] = Field(max_length=100)
    base: str = "USD"


@app.post("/api/portfolio/evaluate")
async def evaluate(q: PortfolioIn):
    def work():
        base = base_ccy(q.base)
        if not q.items:
            return {"base": base, "rows": [], "total": 0, "missing": []}
        items = [(clean_symbols([i.ticker])[0], i) for i in q.items]
        native = {s: data.symbol_currency(s) for s, _ in items}
        ccys = {base} | {data.MINOR.get(c, (c,))[0] for c in native.values()} | {base_ccy(i.currency) for _, i in items}
        px = data.raw_closes(list(dict.fromkeys([s for s, _ in items] + [data.fx_symbol(c) for c in sorted(ccys) if c != "USD"])), "5d").ffill().iloc[-1]
        prev = data.raw_closes(list(dict.fromkeys([s for s, _ in items] + [data.fx_symbol(c) for c in sorted(ccys) if c != "USD"])), "5d")

        def rate(c):  # base units per 1 unit of c
            per = lambda x: 1.0 if x == "USD" else float(px[data.fx_symbol(x)]) if data.fx_symbol(x) in px.index and pd.notna(px[data.fx_symbol(x)]) else None
            a, b = per(base), per(c)
            if a is None or b is None:
                raise DataError("no_fx", f"No exchange rate for {c if b is None else base}.", 404, currency=c if b is None else base)
            return a / b

        rows, missing = [], []
        for sym, it in items:
            if sym not in px.index or pd.isna(px[sym]):
                missing.append(sym)
                continue
            major, div = data.MINOR.get(native[sym], (native[sym], 1.0))
            spot, held = float(px[sym]) / div, it.currency.upper()
            value, cost = spot * it.qty * rate(major), it.avg_cost * it.qty * rate(held)
            s = prev[sym].dropna()
            rows.append({"ticker": sym, "qty": it.qty, "avg_cost": it.avg_cost, "currency": held, "quote_currency": major, "spot": float(f"{spot:.8g}"), "value": round(value, 2), "cost": round(cost, 2),
                         "pnl_pct": round((value / cost - 1) * 100, 2) if cost > 0 else None, "day_pct": round(float(s.iloc[-1] / s.iloc[-2] - 1) * 100, 2) if len(s) > 1 else None})
        tot, cost = sum(r["value"] for r in rows), sum(r["cost"] for r in rows)
        return {"base": base, "rows": rows, "missing": missing, "total": round(tot, 2), "cost": round(cost, 2), "pnl": round(tot - cost, 2), "pnl_pct": round((tot / cost - 1) * 100, 2) if cost > 0 else None,
                "usd_rate": round(rate("USD"), 6), "rates": {c: round(rate(c), 8) for c in sorted(ccys)}}

    return await run(work)


# --------------------------------------------------------------------------- claim checker
class ClaimText(BaseModel):
    text: str = Field(min_length=4, max_length=500)
    region: str = "US"


@app.post("/api/claim/read")
async def claim_read(q: ClaimText):
    """Turns a sentence into a form the reader can correct. No verdict here."""
    region = q.region.upper() if q.region.upper() in data.REGIONS else "US"

    def work():
        base = claims.read_claim(q.text, region)
        if base["kind"] == "salary":
            return {**base, "reader": "rules"}  # what somebody earns is not sent to a language model
        clear = base["kind"] == "promise" and base["rate"] or base["symbols"] and (base["kind"] == "strategy" or base["kind"] == "compare" and len(base["symbols"]) > 1 or base["claimed"] and (base["months"] or base["since"]))
        reader = "rules"
        if not clear and qa_chain.model_ready():
            try:
                text, _ = qa_chain.gemini(claims.READ_SYSTEM.format(region=region), q.text, claims.READ_SCHEMA)
                base, reader = claims.from_model(json.loads(text), base), "model"
            except (qa_chain.ModelError, json.JSONDecodeError, AttributeError):
                pass
        if base["kind"] == "strategy" and not base["symbols"]:
            base["symbols"] = [data.REGIONS[region][2]]
        return {**base, "reader": reader}

    return await run(work)


class ClaimIn(BaseModel):
    kind: Literal["return", "compare", "promise", "strategy", "salary"]
    symbols: list[str] = Field(default_factory=list, max_length=2)
    claimed: Optional[float] = Field(None, gt=0, le=1e7)
    months: Optional[float] = Field(None, gt=0, le=480)
    since: Optional[int] = Field(None, ge=1980, le=2100)
    rate: Optional[float] = Field(None, gt=0, le=1000)
    freq: Literal["day", "week", "month", "year"] = "month"
    sure: bool = False
    rule: Literal["rsi", "ma", "dip"] = "rsi"
    params: dict[str, float] = Field(default_factory=dict)
    region: str = "US"
    base: Optional[str] = None


def _check_claim(q: ClaimIn, region: str, base: str) -> dict:
    if q.kind == "promise":
        if not q.rate:
            raise DataError("claim_open", "The promised rate is missing.", 400)
        return claims.check_promise(q.rate, q.freq, q.sure, region, base)
    if q.kind == "salary":
        if not q.claimed:
            raise DataError("claim_open", "The raise is missing.", 400)
        return claims.check_salary(q.claimed, q.months, q.since, region)
    syms = clean_symbols(q.symbols, 2)
    if q.kind == "strategy":
        p = {"rsi": {"buy": 30, "sell": 70}, "ma": {"fast": 50, "slow": 200}, "dip": {"drop": 10}}[q.rule]
        p.update({k: v for k, v in q.params.items() if k in p})
        if q.rule == "dip" and not 1 <= p["drop"] <= 80:
            raise DataError("bad_rule", "Choose a fall between 1% and 80%.", 400)
        return claims.check_strategy(syms[0], q.rule, p, q.claimed, q.months, q.since)
    if q.kind == "compare":
        if len(syms) < 2:
            raise DataError("need_two", "Two different assets are needed.", 400)
        return claims.check_compare(syms[0], syms[1], q.months, q.since, region, base)
    if not q.claimed:
        raise DataError("claim_open", "The claimed gain is missing.", 400)
    return claims.check_return(syms[0], q.claimed, q.months, q.since, region, base)


@app.post("/api/claim/check")
async def claim_check(q: ClaimIn):
    region = q.region.upper() if q.region.upper() in data.REGIONS else "US"
    base = base_ccy(q.base) or data.REGIONS[region][0]

    usage.add(f"claim:{q.kind}")
    return await run(_check_claim, q, region, base)


def _claim_form(q: ClaimIn, region: str, base: str, result: dict) -> dict:
    """The claim without anything the visitor typed, always in the same order, so equal claims share a page."""
    f = {"kind": q.kind, "region": region, "base": base, "symbols": [] if q.kind in ("promise", "salary") else result.get("symbols") or [result["symbol"]]}
    if q.kind == "promise":
        return {**f, "rate": round(q.rate, 3), "freq": q.freq, "sure": q.sure}
    f.update({"since": q.since, "months": None if q.since else round(q.months or {"compare": 60, "salary": 12}.get(q.kind, 120), 1)})
    if q.kind in ("return", "salary"):
        f["claimed"] = round(q.claimed, 3)
    if q.kind == "strategy":
        f.update(rule=q.rule, params=result["params"], claimed=round(q.claimed, 3) if q.claimed else None)
    return f


@app.post("/api/claim/link")
async def claim_link(q: ClaimIn):
    """Publishes a checked claim at its own address and in the archive. The verdict is computed here, never taken from the browser."""
    region = q.region.upper() if q.region.upper() in data.REGIONS else "US"
    base = base_ccy(q.base) or data.REGIONS[region][0]

    def work():
        r = _check_claim(q, region, base)
        cid = pages.save(_claim_form(q, region, base, r), r)
        usage.add("link")
        return {"id": cid, "path": f"/c/{cid}"}

    return await run(work)


@app.get("/api/claim/saved/{cid}")
async def claim_saved(cid: str, lang: str = "en"):
    def work():
        row = pages.load(cid)
        return {"form": row["form"], "title": pages.sentence(row["form"], i18n.pick(lang)), "hits": row["hits"]}

    return await run(work)


@app.get("/api/claims")
async def claims_list(lang: str = "en", order: Literal["hits", "new"] = "hits", limit: int = Query(10, ge=1, le=100)):
    return {"claims": await run(pages.listing, i18n.pick(lang), order, limit)}


class ClaimImage(BaseModel):
    mime: Literal["image/jpeg", "image/png", "image/webp"]
    data: str = Field(min_length=100, max_length=1_400_000, pattern=r"^[A-Za-z0-9+/=]+$")


MAGIC = {"image/jpeg": b"\xff\xd8\xff", "image/png": b"\x89PNG", "image/webp": b"RIFF"}


@app.post("/api/claim/image")
async def claim_image(q: ClaimImage):
    """Sentences found in a screenshot. The picture goes to the language model and is not stored here."""
    import base64
    import binascii

    try:
        ok = base64.b64decode(q.data[:64], validate=True).startswith(MAGIC[q.mime])
    except binascii.Error:
        ok = False
    if not ok:
        raise DataError("bad_image", "This file is not a readable picture.", 400)
    if not qa_chain.model_ready():
        raise DataError("no_model", "Reading pictures needs a language model, and none is set up.", 503)

    def work():
        try:
            text, _ = qa_chain.gemini(claims.IMAGE_SYSTEM, "Copy out the claims.", claims.IMAGE_SCHEMA, image=(q.mime, q.data))
            usage.add("image")
            return {"claims": claims.from_image(text)}
        except (qa_chain.ModelError, json.JSONDecodeError, AttributeError, TypeError) as e:
            raise DataError("model_busy", "The language model did not answer. Try again shortly.", 502) from e

    return await run(work)


# --------------------------------------------------------------------------- chart of the day, decisions, own inflation, track record
@app.get("/api/daily")
async def daily_get(d: Optional[str] = None):
    return await run(daily.puzzle, d)


class GameIn(BaseModel):
    d: str
    holds: list[int] = Field(max_length=40)
    duel: Optional[str] = Field(None, max_length=20)


@app.post("/api/daily/finish")
async def daily_finish(q: GameIn):
    return await run(daily.finish, q.d, q.holds, q.duel)


@app.get("/api/daily/duel/{gid}")
async def duel_get(gid: str):
    return await run(daily.duel, gid)


@app.get("/api/daily/duel/{gid}/replies")
async def duel_replies(gid: str):
    return await run(daily.replies, gid)


# --------------------------------------------------------------------------- teacher mode
Who = Field(pattern="^[a-f0-9]{32}$")
Code = Field(min_length=6, max_length=12)


class ClassNew(BaseModel):
    charts: int = Field(3, ge=1, le=5)


class ClassJoin(BaseModel):
    code: str = Code
    nick: str = Field(min_length=2, max_length=40)
    who: str = Who


class ClassGame(ClassJoin):
    n: int = Field(ge=1, le=5)
    holds: list[int] = Field(max_length=40)


@app.post("/api/class")
async def class_new(q: ClassNew):
    return await run(classroom.create, q.charts)


@app.post("/api/class/join")
async def class_join(q: ClassJoin):
    return await run(classroom.join, q.code, q.nick, q.who)


@app.post("/api/class/finish")
async def class_finish(q: ClassGame):
    return await run(classroom.finish, q.code, q.nick, q.who, q.n, q.holds)


@app.get("/api/class/{code}/play/{n}")
async def class_play(code: str, n: int):
    return await run(classroom.play, code, n)


@app.get("/api/class/{code}")
async def class_board(code: str, x_class_key: str = Header("")):
    return await run(classroom.board, code, x_class_key)


@app.delete("/api/class/{code}")
async def class_remove(code: str, x_class_key: str = Header("")):
    return {"deleted": await run(classroom.remove, code, x_class_key)}


class DecisionIn(BaseModel):
    id: str = Field(max_length=40)
    symbol: str = Field(max_length=20)
    date: str = Field(pattern=r"^\d{4}-\d\d-\d\d$")
    kind: Literal["buy", "sell", "pass", "watch"]
    months: int = Field(6, ge=1, le=60)


class DecisionsIn(BaseModel):
    items: list[DecisionIn] = Field(min_length=1, max_length=200)
    region: str = "US"
    base: Optional[str] = None


@app.post("/api/decisions/evaluate")
async def decisions_evaluate(q: DecisionsIn):
    region = q.region.upper() if q.region.upper() in data.REGIONS else "US"

    def work():
        items = []
        for i in q.items:
            try:
                if pd.Timestamp(i.date) < pd.Timestamp("1990-01-01"):
                    raise ValueError
            except ValueError as e:
                raise DataError("bad_day", "Unknown day.", 400) from e
            items.append({"id": i.id, "symbol": clean_symbols([i.symbol])[0], "date": i.date, "kind": i.kind, "months": i.months})
        if len({i["symbol"] for i in items}) > 40:
            raise DataError("too_many_symbols", "At most 40 symbols per request.", 400, limit=40)
        return decisions.evaluate(items, region, base_ccy(q.base) or data.REGIONS[region][0])

    return await run(work)


@app.get("/api/inflation")
async def inflation(region: str = "US"):
    return await run(data.category_inflation, region.upper() if region.upper() in data.REGIONS else "US")


@app.get("/api/track")
async def track_record():
    return await run(track.report)


# --------------------------------------------------------------------------- filings
class AskIn(BaseModel):
    ticker: str = Field(max_length=12)
    question: str = Field(min_length=3, max_length=600)
    top_k: int = Field(6, ge=1, le=12)
    lang: str = Field("en", pattern="^[a-z]{2}$")


@app.get("/api/sec-ai/companies")
async def sec_companies(q: str = ""):
    return {"results": await run(sec_fetcher.search_companies, q)}


@app.post("/api/sec-ai/ingest/{ticker}")
async def ingest(ticker: str):
    def work():
        ix = index_filing(sec_fetcher.fetch_latest_annual_report(ticker))
        return {**ix.meta, "chunks_indexed": len(ix.chunks), "sections": list(dict.fromkeys(c["section"] for c in ix.chunks))}

    return await run(work)


@app.post("/api/sec-ai/ask")
async def ask(q: AskIn):
    return await run(qa_chain.ask_sec_filing, q.question, q.ticker, q.top_k, q.lang)


@app.get("/api/sec-ai/compare/{ticker}")
async def filing_compare(ticker: str, lang: str = Query("en", pattern="^[a-z]{2}$")):
    return await run(compare.compare_reports, ticker[:12], lang)


class ReportIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=3_500_000)


class ReportAsk(BaseModel):
    id: str = Field(pattern="^[a-f0-9]{32}$")
    question: str = Field(min_length=3, max_length=600)
    top_k: int = Field(6, ge=1, le=12)
    lang: str = Field("en", pattern="^[a-z]{2}$")


@app.post("/api/report")
async def report_add(q: ReportIn):
    """Text of a report the reader opened in the browser. Deleted after a day."""
    try:
        return await run(save_upload, q.name, q.text)
    except ValueError as e:
        raise DataError("empty_report", "No readable text was found in this file.", 422) from e


@app.post("/api/report/ask")
async def report_ask(q: ReportAsk):
    r = await run(qa_chain.ask_upload, q.id, q.question, q.top_k, q.lang)
    if r is None:
        raise DataError("report_gone", "This report is no longer stored; open the file again.", 404)
    return r


@app.delete("/api/report/{rid}")
async def report_delete(rid: str):
    return {"deleted": await run(drop_upload, rid)}


# --------------------------------------------------------------------------- plain-language questions -> tool settings
class PlanIn(BaseModel):
    question: str = Field(min_length=3, max_length=400)
    region: str = "US"


PLAN_SCHEMA = {"type": "OBJECT", "properties": {
    "tool": {"type": "STRING", "enum": ["lens", "backtest", "optimise", "chart", "screener", "montecarlo", "filing", "deposit", "position", "none"]},
    "symbols": {"type": "ARRAY", "items": {"type": "STRING"}}, "weights": {"type": "ARRAY", "items": {"type": "NUMBER"}}, "amount": {"type": "NUMBER"}, "monthly": {"type": "NUMBER"}, "years": {"type": "NUMBER"}, "question": {"type": "STRING"}}, "required": ["tool", "symbols"]}
PLAN_SYSTEM = """Translate the user's question about money into settings for one tool. You never answer the question and never state facts or figures of your own.
Tools: lens = what a past investment became, after inflation, against gold and the dollar; backtest = past performance and risk of a basket; optimise = best weights for several assets; chart = price chart of one symbol;
screener = scan several symbols; montecarlo = possible future of savings; filing = question about a company's annual report (put the question in "question"); deposit = bank deposit against foreign currency; position = how many units to buy; none = anything else.
Use Yahoo Finance symbols (THYAO.IS, SAP.DE, BTC-USD, GC=F for gold). The user's home market is {region}. Fill amount, monthly and years only if the user stated them."""


@app.post("/api/plan")
async def plan(q: PlanIn):
    if not qa_chain.model_ready():
        raise DataError("no_model", "No language model is configured.", 503)

    def work():
        try:
            text, _ = qa_chain.gemini(PLAN_SYSTEM.format(region=q.region[:2]), q.question, PLAN_SCHEMA)
            p = json.loads(text)
        except (qa_chain.ModelError, json.JSONDecodeError) as e:
            raise DataError("no_model", "The language model did not answer.", 503) from e
        syms = [s.strip().upper() for s in p.get("symbols") or [] if data.SYMBOL_RE.match(str(s).strip().upper())][:12]
        num = lambda k, hi: min(max(float(p[k]), 0), hi) if isinstance(p.get(k), (int, float)) else None
        ws = p.get("weights") or []
        return {"tool": p["tool"], "symbols": syms, "weights": [max(0.0, float(x)) for x in ws] if len(ws) == len(syms) else [], "amount": num("amount", 1e13), "monthly": num("monthly", 1e13), "years": num("years", 40), "question": str(p.get("question") or "")[:400]}

    return await run(work)


# --------------------------------------------------------------------------- encrypted sync
class VaultIn(BaseModel):
    blob: str = Field(min_length=20, max_length=1_000_000, pattern=r"^[A-Za-z0-9+/=_.-]+$")
    base_rev: int = Field(0, ge=0)


VAULT_ID = re.compile(r"^[a-f0-9]{32}$")


@app.put("/api/vault/{vid}")
async def vault_put(vid: str, q: VaultIn, x_vault_token: str = Header(pattern="^[a-f0-9]{32,64}$")):
    """Stores data the browser has already encrypted. The server never sees the key."""
    if not VAULT_ID.match(vid):
        raise DataError("bad_vault", "Invalid sync code.", 400)

    def work():
        db = store()
        rows, _ = db.run("SELECT token, rev FROM vault WHERE id = ?", (vid,))
        if not rows:
            _, n = db.run("INSERT INTO vault (id, token, blob, rev, updated) VALUES (?, ?, ?, 1, ?) ON CONFLICT (id) DO NOTHING", (vid, x_vault_token, q.blob, time.time()))
            if n == 1:
                return {"rev": 1}
            rows, _ = db.run("SELECT token, rev FROM vault WHERE id = ?", (vid,))
        token, rev = rows[0]
        if not hmac.compare_digest(token, x_vault_token):
            raise DataError("bad_vault", "Invalid sync code.", 403)
        _, n = db.run("UPDATE vault SET blob = ?, rev = rev + 1, updated = ? WHERE id = ? AND rev = ?", (q.blob, time.time(), vid, q.base_rev))
        if n != 1:
            raise DataError("vault_conflict", "Another device saved newer data.", 409, rev=rev)
        return {"rev": q.base_rev + 1}

    return await run(work)


async def _vault(vid: str, token: str, sql: str):
    def work():
        rows, _ = store().run("SELECT token, blob, rev, updated FROM vault WHERE id = ?", (vid,))
        if not rows or not hmac.compare_digest(rows[0][0], token):
            raise DataError("no_vault", "Nothing is saved under this code.", 404)
        if sql:
            store().run(sql, (vid,))
        return {"blob": rows[0][1], "rev": rows[0][2], "updated": rows[0][3]}

    return await run(work)


@app.get("/api/vault/{vid}")
async def vault_get(vid: str, x_vault_token: str = Header()):
    return await _vault(vid, x_vault_token, "")


@app.delete("/api/vault/{vid}")
async def vault_delete(vid: str, x_vault_token: str = Header()):
    await _vault(vid, x_vault_token, "DELETE FROM vault WHERE id = ?")
    return {"deleted": True}


# --------------------------------------------------------------------------- alerts
class AlertIn(BaseModel):
    symbol: str = Field(max_length=20)
    kind: Literal["above", "below", "move"]
    level: float = Field(gt=0, lt=1e12)
    lang: str = "en"
    push: Optional[dict] = None


Owner = Header(pattern="^[a-f0-9]{32}$")


@app.get("/api/push/key")
async def push_key():
    return {"key": await run(alerts.vapid_public)}


@app.get("/api/alerts")
async def alerts_get(x_owner: str = Owner):
    return {"alerts": await run(alerts.listing, x_owner), "cron": bool(os.getenv("CRON_KEY"))}


@app.post("/api/alerts")
async def alerts_add(q: AlertIn, x_owner: str = Owner):
    return await run(alerts.add, x_owner, q.symbol, q.kind, q.level, q.lang, q.push)


@app.delete("/api/alerts/{aid}")
async def alerts_delete(aid: str, x_owner: str = Owner):
    return {"deleted": await run(alerts.remove, x_owner, aid)}


# --------------------------------------------------------------------------- telegram, usage counter
def _bot_check(form: dict, region: str) -> tuple[dict, dict]:
    base = data.REGIONS[region][0]
    q = ClaimIn(**{k: v for k, v in form.items() if k in ClaimIn.model_fields and v is not None}, region=region)
    r = _check_claim(q, region, base)
    return _claim_form(q, region, base, r), r


def _bot_model(text: str, region: str) -> Optional[dict]:
    out, _ = qa_chain.gemini(claims.READ_SYSTEM.format(region=region), text, claims.READ_SCHEMA)
    p = json.loads(out)
    return None if p.get("kind") == "none" else claims.from_model(p, claims.read_claim(text, region))


def _bot_image(raw: bytes) -> list[str]:
    import base64

    try:
        out, _ = qa_chain.gemini(claims.IMAGE_SYSTEM, "Copy out the claims.", claims.IMAGE_SCHEMA, image=("image/jpeg", base64.b64encode(raw).decode()))
        return claims.from_image(out)
    except (qa_chain.ModelError, json.JSONDecodeError, AttributeError, TypeError) as e:
        raise DataError("model_busy", "The language model did not answer.", 502) from e


_bot_jobs: set = set()


@app.post("/api/telegram", include_in_schema=False)
async def telegram_hook(req: Request, x_telegram_bot_api_secret_token: str = Header("")):
    """Messages delivered by Telegram. Answered at once and worked on afterwards, otherwise Telegram sends them again."""
    if not telegram.allowed(x_telegram_bot_api_secret_token):
        return JSONResponse({"code": "forbidden", "detail": "Forbidden."}, 403)
    try:
        update = await req.json()
    except ValueError:
        return {"ok": True}

    def work():
        try:
            ready = qa_chain.model_ready()
            telegram.handle(update, _bot_check, _bot_model if ready else None, _bot_image if ready else None)
        except Exception as e:
            log.error("telegram update failed: %s", type(e).__name__)

    t = asyncio.create_task(asyncio.to_thread(work))
    _bot_jobs.add(t)
    t.add_done_callback(_bot_jobs.discard)
    return {"ok": True}


class UsageIn(BaseModel):
    e: list[str] = Field(max_length=30)


@app.post("/api/usage", include_in_schema=False)
async def usage_add(q: UsageIn):
    usage.add(*q.e)
    return {"ok": True}


@app.get("/api/usage", include_in_schema=False)
async def usage_get(days: int = Query(30, ge=1, le=366), x_stats_key: str = Header("")):
    key = os.getenv("STATS_KEY", "")
    if not key:
        raise DataError("no_stats_key", "Set STATS_KEY on the server to read the counter.", 503)
    if not hmac.compare_digest(key, x_stats_key):
        raise DataError("forbidden", "Wrong key.", 403)
    return await run(usage.report, days)


class ReminderIn(BaseModel):
    kind: Literal["decision", "daily", "filing"]
    ref: str = Field("", max_length=20)
    due: Optional[str] = Field(None, pattern=r"^\d{4}-\d\d-\d\d$")
    hour: Optional[int] = Field(None, ge=0, le=23)
    offset: int = Field(0, ge=-900, le=900)
    lang: str = "en"
    push: Optional[dict] = None


@app.get("/api/reminders")
async def reminders_get(x_owner: str = Owner):
    return {"reminders": await run(reminders.listing, x_owner)}


@app.post("/api/reminders")
async def reminders_add(q: ReminderIn, x_owner: str = Owner):
    return await run(reminders.add, x_owner, q.kind, q.ref, q.due, q.hour, q.offset, q.lang, q.push)


@app.delete("/api/reminders/{rid}")
async def reminders_delete(rid: str, x_owner: str = Owner):
    return {"deleted": await run(reminders.remove, x_owner, rid)}


@app.get("/api/cron/alerts")
async def cron(x_cron_key: str = Header("")):
    key = os.getenv("CRON_KEY", "")
    if not key or not hmac.compare_digest(key.encode(), x_cron_key.encode()):
        raise DataError("forbidden", "Wrong or missing cron key.", 403)
    return {**await run(alerts.check), "reminders": await run(reminders.check)}
