"""Market data layer: prices, currencies, inflation, regions.

Rules this module enforces everywhere:
  * One bad symbol never takes the others down; it is reported as missing.
  * Prices quoted in different currencies are converted before they are compared.
  * Weekend-only rows (crypto) do not dilute the statistics of exchange-traded assets.
  * Nothing is invented: when a value is unavailable the caller gets None.
"""
from __future__ import annotations

import logging
import re
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Iterable, Optional

import httpx
import numpy as np
import pandas as pd
import yfinance as yf

log = logging.getLogger("inertia.data")


class DataError(Exception):
    """Raised with a stable code (translated by the frontend) and an English message."""

    def __init__(self, code: str, message: str, status: int = 404, **info):
        super().__init__(message)
        self.code, self.message, self.status, self.info = code, message, status, info


# --------------------------------------------------------------------------- cache
class TTLCache:
    """Bounded cache. Expired entries stay available as a fallback when a source is down."""

    def __init__(self, maxsize: int = 160):
        self.maxsize, self._d, self._lock = maxsize, OrderedDict(), threading.Lock()

    def get(self, key, ttl: float):
        with self._lock:
            hit = self._d.get(key)
            if hit and time.time() - hit[0] < ttl:
                self._d.move_to_end(key)
                return hit[1]
        return None

    def stale(self, key):
        with self._lock:
            hit = self._d.get(key)
            return hit[1] if hit else None

    def drop(self, key):
        with self._lock:
            self._d.pop(key, None)

    def set(self, key, value):
        with self._lock:
            self._d[key] = (time.time(), value)
            self._d.move_to_end(key)
            while len(self._d) > self.maxsize:
                self._d.popitem(last=False)
        return value

    def clear(self):
        with self._lock:
            self._d.clear()


CACHE = TTLCache()
_YF_SLOTS = threading.Semaphore(3)  # keeps Yahoo from rate-limiting a small server

PERIODS = {"5d", "1mo", "3mo", "6mo", "1y", "2y", "3y", "5y", "10y", "max"}
SYMBOL_RE = re.compile(r"^[A-Z0-9^][A-Z0-9.^=&_-]{0,19}$")


def clean_symbols(items: Iterable[str], limit: int = 30) -> list[str]:
    out = []
    for raw in items:
        s = str(raw).strip().upper()
        if s and SYMBOL_RE.match(s) and s not in out:
            out.append(s)
    if not out:
        raise DataError("no_symbols", "No valid symbols provided.", 400)
    if len(out) > limit:
        raise DataError("too_many_symbols", f"At most {limit} symbols per request.", 400, limit=limit)
    return out


# --------------------------------------------------------------------------- currency
SUFFIX_CCY = {
    "IS": "TRY", "DE": "EUR", "F": "EUR", "PA": "EUR", "AS": "EUR", "BR": "EUR", "MI": "EUR", "MC": "EUR", "LS": "EUR",
    "VI": "EUR", "HE": "EUR", "IR": "EUR", "AT": "EUR", "L": "GBp", "SW": "CHF", "ST": "SEK", "OL": "NOK", "CO": "DKK",
    "WA": "PLN", "PR": "CZK", "BD": "HUF", "T": "JPY", "KS": "KRW", "KQ": "KRW", "SS": "CNY", "SZ": "CNY", "HK": "HKD",
    "TW": "TWD", "TWO": "TWD", "SI": "SGD", "KL": "MYR", "JK": "IDR", "BK": "THB", "NS": "INR", "BO": "INR", "AX": "AUD",
    "NZ": "NZD", "TO": "CAD", "V": "CAD", "SA": "BRL", "MX": "MXN", "BA": "ARS", "SN": "CLP", "JO": "ZAc", "SR": "SAR",
    "QA": "QAR", "AE": "AED", "CA": "EGP", "TA": "ILA",
}
INDEX_CCY = {
    "^GDAXI": "EUR", "^FCHI": "EUR", "^IBEX": "EUR", "^STOXX50E": "EUR", "^STOXX": "EUR", "^AEX": "EUR", "^FTSE": "GBP",
    "^N225": "JPY", "^KS11": "KRW", "^HSI": "HKD", "^NSEI": "INR", "^BSESN": "INR", "^BVSP": "BRL", "^MXX": "MXN",
    "^AXJO": "AUD", "^GSPTSE": "CAD", "^SSMI": "CHF", "^JKSE": "IDR", "^TWII": "TWD", "^TASI.SR": "SAR",
}
MINOR = {"GBp": ("GBP", 100.0), "ZAc": ("ZAR", 100.0), "ILA": ("ILS", 100.0)}
AMBIGUOUS = {"L", "JO", "TA"}  # these venues also list lines in USD, EUR or major units
BASES = {
    "USD", "EUR", "GBP", "TRY", "JPY", "CNY", "INR", "BRL", "MXN", "KRW", "IDR", "CAD", "AUD", "CHF", "SEK", "NOK", "DKK",
    "PLN", "CZK", "HUF", "ZAR", "SAR", "AED", "QAR", "EGP", "HKD", "SGD", "TWD", "THB", "MYR", "ILS", "NZD", "ARS", "CLP",
}


def symbol_currency(sym: str) -> str:
    if sym.endswith("=X"):
        pair = sym[:-2]
        return pair[-3:] if len(pair) >= 3 else "USD"
    if sym.endswith("=F"):
        return "USD"
    if sym in INDEX_CCY:
        return INDEX_CCY[sym]
    if sym.startswith("^"):
        return "USD"
    m = re.match(r"^[A-Z0-9]+-([A-Z]{3})$", sym)
    if m and m.group(1) in BASES:
        return m.group(1)
    if "." in sym:
        suffix = sym.rsplit(".", 1)[1]
        if suffix in AMBIGUOUS:
            key = ("ccy", sym)
            hit = CACHE.get(key, 7 * 86400)
            if hit:
                return hit
            try:
                with _YF_SLOTS:
                    ccy = yf.Ticker(sym).fast_info["currency"]
                if ccy:
                    return CACHE.set(key, ccy)
            except Exception:
                pass
        return SUFFIX_CCY.get(suffix, "USD")
    return "USD"


def is_continuous(sym: str) -> bool:
    """Trades around the clock, so its calendar must not define the portfolio calendar."""
    return bool(re.match(r"^[A-Z0-9]+-[A-Z]{3,4}$", sym)) or sym.endswith("=X")


# --------------------------------------------------------------------------- prices
def raw_closes(symbols: list[str], period: str) -> pd.DataFrame:
    """Closing prices exactly as traded: no forward fill, one column per available symbol."""
    if period not in PERIODS:
        raise DataError("bad_period", f"Unknown period '{period}'.", 400)
    key = ("px", tuple(sorted(symbols)), period)
    hit = CACHE.get(key, 60 if period == "5d" else 900)
    if hit is not None:
        return hit
    try:
        with _YF_SLOTS:
            raw = yf.download(symbols, period=period, auto_adjust=True, progress=False, threads=True)
    except Exception:
        raw = None
    if raw is None or raw.empty:
        old = CACHE.stale(key)
        if old is not None:
            return old
        raise DataError("no_data", "The price source returned nothing for these symbols.", 404, symbols=symbols)
    if isinstance(raw.columns, pd.MultiIndex):
        close = raw["Close"] if "Close" in raw.columns.get_level_values(0) else raw.xs("Close", axis=1, level=-1)
    else:
        close = raw[["Close"]].set_axis([symbols[0]], axis=1)
    if isinstance(close, pd.Series):
        close = close.to_frame(symbols[0])
    close = close.copy()
    if getattr(close.index, "tz", None) is not None:
        close.index = close.index.tz_localize(None)
    close.index = close.index.normalize()
    close = close[~close.index.duplicated(keep="last")].sort_index()
    close = close.where(close > 0).dropna(axis=1, how="all").dropna(how="all")
    if close.empty:
        raise DataError("no_data", "The price source returned nothing for these symbols.", 404, symbols=symbols)
    return CACHE.set(key, close.astype(float))


def fx_symbol(ccy: str) -> str:
    return f"{ccy}=X"  # Yahoo quotes "TRY=X" as TRY per 1 USD


def aligned_prices(symbols: list[str], period: str, base: Optional[str] = None, min_rows: int = 30):
    """Prices on one shared calendar, optionally converted to `base`.

    Returns (frame, info). info = {missing, currencies, start, limited_by, converted_to}.
    """
    ccy = {s: symbol_currency(s) for s in symbols}
    need_fx = set()
    if base:
        for c in {MINOR.get(c, (c, 1))[0] for c in ccy.values()} | {base}:
            if c != "USD":
                need_fx.add(c)
        if {MINOR.get(c, (c, 1))[0] for c in ccy.values()} == {base}:
            need_fx = set()
    fx_syms = [fx_symbol(c) for c in sorted(need_fx)]
    raw = raw_closes(list(dict.fromkeys(symbols + fx_syms)), period)
    missing = [s for s in symbols if s not in raw.columns]
    have = [s for s in symbols if s in raw.columns]
    if not have:
        raise DataError("no_data", "No price data for: " + ", ".join(missing), 404, symbols=missing)
    exch = [s for s in have if not is_continuous(s)]
    calendar = raw[exch or have].notna().any(axis=1)
    filled = raw.ffill()
    px = filled.loc[calendar, have].copy()
    if base:
        def per_usd(c):
            if c == "USD":
                return 1.0
            col = fx_symbol(c)
            if col not in filled.columns:
                raise DataError("no_fx", f"No exchange rate for {c}.", 404, currency=c)
            return filled.loc[calendar, col]

        for s in have:
            major, div = MINOR.get(ccy[s], (ccy[s], 1.0))
            if major != base:
                px[s] = px[s] / div / per_usd(major) * per_usd(base)
            else:
                px[s] = px[s] / div
    first = {s: px[s].first_valid_index() for s in have}
    px = px.dropna()
    if len(px) < min_rows:
        raise DataError("short_history", "Too little shared price history for these symbols.", 404, rows=len(px))
    latest = max(first, key=lambda s: first[s])
    limited = latest if len(have) > 1 and (first[latest] - min(first.values())).days > 20 else None
    return px, {"missing": missing, "currencies": ccy, "start": px.index[0].strftime("%Y-%m-%d"), "limited_by": limited, "converted_to": base}


def years_between(index: pd.DatetimeIndex) -> float:
    return max((index[-1] - index[0]).days / 365.25, 1 / 365.25)


def periods_per_year(index: pd.DatetimeIndex) -> float:
    return (len(index) - 1) / years_between(index)


# --------------------------------------------------------------------------- regions
# code: (currency, ISO3, home index, watchlist)
REGIONS = {
    "TR": ("TRY", "TUR", "XU100.IS", ["THYAO.IS", "TUPRS.IS", "KCHOL.IS", "ASELS.IS", "GARAN.IS", "BIMAS.IS", "EREGL.IS", "SISE.IS"]),
    "US": ("USD", "USA", "^GSPC", ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "JPM", "LLY"]),
    "DE": ("EUR", "DEU", "^GDAXI", ["SAP.DE", "SIE.DE", "ALV.DE", "DTE.DE", "MBG.DE", "BAS.DE", "BMW.DE", "ADS.DE"]),
    "FR": ("EUR", "FRA", "^FCHI", ["MC.PA", "OR.PA", "TTE.PA", "SAN.PA", "AIR.PA", "SU.PA", "BNP.PA", "AI.PA"]),
    "ES": ("EUR", "ESP", "^IBEX", ["SAN.MC", "BBVA.MC", "ITX.MC", "IBE.MC", "TEF.MC", "REP.MC", "CABK.MC", "FER.MC"]),
    "IT": ("EUR", "ITA", "FTSEMIB.MI", ["ENEL.MI", "ENI.MI", "ISP.MI", "UCG.MI", "RACE.MI", "G.MI", "STLAM.MI", "PRY.MI"]),
    "NL": ("EUR", "NLD", "^AEX", ["ASML.AS", "INGA.AS", "PRX.AS", "ADYEN.AS", "HEIA.AS", "PHIA.AS", "AD.AS", "WKL.AS"]),
    "PT": ("EUR", "PRT", "^STOXX50E", ["EDP.LS", "GALP.LS", "BCP.LS", "JMT.LS", "EDPR.LS", "SON.LS"]),
    "GB": ("GBP", "GBR", "^FTSE", ["AZN.L", "SHEL.L", "HSBA.L", "ULVR.L", "BP.L", "GSK.L", "RIO.L", "VOD.L"]),
    "CH": ("CHF", "CHE", "^SSMI", ["NESN.SW", "NOVN.SW", "ROG.SW", "UBSG.SW", "ZURN.SW", "ABBN.SW"]),
    "PL": ("PLN", "POL", "^STOXX50E", ["PKO.WA", "PKN.WA", "PZU.WA", "KGH.WA", "CDR.WA", "ALE.WA"]),
    "SE": ("SEK", "SWE", "^STOXX50E", ["VOLV-B.ST", "ERIC-B.ST", "ATCO-A.ST", "INVE-B.ST", "HM-B.ST", "SAND.ST"]),
    "CA": ("CAD", "CAN", "^GSPTSE", ["RY.TO", "TD.TO", "SHOP.TO", "ENB.TO", "CNR.TO", "BNS.TO"]),
    "MX": ("MXN", "MEX", "^MXX", ["WALMEX.MX", "AMXB.MX", "GFNORTEO.MX", "FEMSAUBD.MX", "GMEXICOB.MX", "CEMEXCPO.MX"]),
    "BR": ("BRL", "BRA", "^BVSP", ["PETR4.SA", "VALE3.SA", "ITUB4.SA", "BBDC4.SA", "ABEV3.SA", "WEGE3.SA"]),
    "JP": ("JPY", "JPN", "^N225", ["7203.T", "6758.T", "9984.T", "8306.T", "6861.T", "7974.T"]),
    "KR": ("KRW", "KOR", "^KS11", ["005930.KS", "000660.KS", "035420.KS", "005380.KS", "051910.KS", "035720.KS"]),
    "CN": ("CNY", "CHN", "000001.SS", ["600519.SS", "601318.SS", "600036.SS", "000858.SZ", "300750.SZ", "601899.SS"]),
    "HK": ("HKD", "HKG", "^HSI", ["0700.HK", "9988.HK", "3690.HK", "1299.HK", "0005.HK", "1810.HK"]),
    "TW": ("TWD", "TWN", "^TWII", ["2330.TW", "2317.TW", "2454.TW", "2412.TW", "2882.TW", "2308.TW"]),
    "IN": ("INR", "IND", "^NSEI", ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS", "ITC.NS"]),
    "ID": ("IDR", "IDN", "^JKSE", ["BBCA.JK", "BBRI.JK", "TLKM.JK", "BMRI.JK", "ASII.JK", "UNVR.JK"]),
    "AU": ("AUD", "AUS", "^AXJO", ["CBA.AX", "BHP.AX", "CSL.AX", "NAB.AX", "WBC.AX", "WES.AX"]),
    "SA": ("SAR", "SAU", "^TASI.SR", ["2222.SR", "1120.SR", "2010.SR", "7010.SR", "1180.SR", "2280.SR"]),
    "AE": ("AED", "ARE", "^GSPC", ["EMAAR.AE", "DIB.AE", "FAB.AE", "ETISALAT.AE"]),
    "EG": ("EGP", "EGY", "^GSPC", ["COMI.CA", "HRHO.CA", "TMGH.CA", "ETEL.CA"]),
    "ZA": ("ZAR", "ZAF", "^GSPC", ["NPN.JO", "FSR.JO", "SBK.JO", "MTN.JO", "SOL.JO", "AGL.JO"]),
    "AR": ("ARS", "ARG", "^GSPC", ["GGAL.BA", "YPFD.BA", "PAMP.BA", "BMA.BA", "TXAR.BA", "ALUA.BA"]),
}
OUNCE = 31.1034768


def quote(sym: str) -> Optional[dict]:
    """The latest traded price with its own time. Yahoo leaves the newest daily close empty for hours or days
    (currencies at weekends and holidays), while the same reply already carries the last price."""
    hit = CACHE.get(("quote", sym), 45)
    if hit is not None:
        return hit or None
    out: dict = {}
    try:
        with _YF_SLOTS:
            m = yf.Ticker(sym).get_history_metadata()
        price, at, move = m["regularMarketPrice"], m["regularMarketTime"], m.get("regularMarketChangePercent")
        at = pd.Timestamp(at, unit="s", tz="UTC") if isinstance(at, (int, float)) else pd.Timestamp(at)
        if price and float(price) > 0:
            out = {"price": float(price), "at": at, "change": float(move) if move is not None and np.isfinite(float(move)) else None}
    except Exception as e:
        log.info("no quote for %s: %s", sym, type(e).__name__)
    return CACHE.set(("quote", sym), out) or None


def trading_day(at: pd.Timestamp, category: str) -> str:
    """Currencies and commodities do not trade from Friday night to Sunday night (UTC): such a price is Friday's."""
    if category in ("fx", "metal", "energy"):
        u = at.tz_convert("UTC")
        if u.weekday() == 5 or (u.weekday() == 6 and u.hour < 21):
            return (u - pd.Timedelta(days=u.weekday() - 4)).strftime("%Y-%m-%d")
    return at.strftime("%Y-%m-%d")


def live_markets(region: str = "TR", force: bool = False) -> dict:
    region = region if region in REGIONS else "US"
    ccy, _, index, _ = REGIONS[region]
    key = ("live", region)
    if not force:
        hit = CACHE.get(key, 45)
        if hit:
            return hit
    specs = []  # (symbol, key, category)
    if ccy != "USD":
        specs.append((f"{ccy}=X", f"USD/{ccy}", "fx"))
    if ccy == "USD":
        specs += [("EURUSD=X", "EUR/USD", "fx"), ("GBPUSD=X", "GBP/USD", "fx")]
    elif ccy != "EUR":
        specs.append((f"EUR{ccy}=X", f"EUR/{ccy}", "fx"))
    if index != "^GSPC":
        specs.append((index, "HOME_INDEX", "index"))
    specs += [("^GSPC", "SP500", "index"), ("GC=F", "GOLD_OZ", "metal"), ("CL=F", "OIL", "energy"), ("BTC-USD", "BITCOIN", "crypto"), ("^VIX", "VIX", "vol")]
    last, chg, day = {}, {}, {}
    with ThreadPoolExecutor(3) as pool:
        quotes = dict(zip([s[0] for s in specs], pool.map(quote, [s[0] for s in specs])))
    try:
        raw = raw_closes([s[0] for s in specs], "5d") if any(not q or q["change"] is None for q in quotes.values()) else pd.DataFrame()
    except DataError:
        if not any(quotes.values()):
            raise
        raw = pd.DataFrame()
    for sym, _, _ in specs:
        if sym in raw.columns:
            s = raw[sym].dropna()  # each market is compared with its own previous session
            last[sym] = float(s.iloc[-1])
            chg[sym] = float((s.iloc[-1] / s.iloc[-2] - 1) * 100) if len(s) > 1 else None
            day[sym] = s.index[-1].strftime("%Y-%m-%d")
    for sym, _, cat in specs:
        q = quotes[sym]
        if q and trading_day(q["at"], cat) >= day.get(sym, "") or q and cat in ("fx", "metal", "energy"):
            last[sym], day[sym] = q["price"], trading_day(q["at"], cat)
            chg[sym] = q["change"] if q["change"] is not None else chg.get(sym)
    rnd = lambda v: round(v, 4 if v < 20 else 2)
    out = [
        {"symbol": s, "key": k, "category": c, "currency": symbol_currency(s) if c != "index" else "", "price": rnd(last[s]), "change_pct": None if chg[s] is None else round(chg[s], 2), "date": day[s]}
        for s, k, c in specs if s in last and s != "^VIX"
    ]
    if "GC=F" in last:
        rate = 1.0 if ccy == "USD" else last.get(f"{ccy}=X")
        if rate:
            move = None if chg["GC=F"] is None or (ccy != "USD" and chg[f"{ccy}=X"] is None) else ((1 + chg["GC=F"] / 100) * (1 + (0 if ccy == "USD" else chg[f"{ccy}=X"]) / 100) - 1) * 100
            at = next((i for i, m in enumerate(out) if m["category"] == "metal"), len(out))
            out.insert(at, {"symbol": "GRAM_GOLD", "key": "GOLD_G", "category": "metal", "currency": ccy, "price": rnd(last["GC=F"] * rate / OUNCE), "change_pct": None if move is None else round(move, 2), "date": day["GC=F"]})
    vix = last.get("^VIX")
    regime = None if vix is None else "calm" if vix < 16 else "elevated" if vix < 24 else "stress"
    return CACHE.set(key, {
        "region": region, "currency": ccy, "vix": None if vix is None else round(vix, 2), "regime": regime, "fred_10y2y": fred_10y2y(),
        "updated": time.time(), "weekend": any(m["category"] == "fx" for m in out) and trading_day(pd.Timestamp.now(tz="UTC"), "fx") != time.strftime("%Y-%m-%d", time.gmtime()), "timestamp": time.strftime("%H:%M:%S UTC", time.gmtime()), "missing": [s[0] for s in specs if s[0] not in last], "markets": out,
    })


# --------------------------------------------------------------------------- macro
def fred_10y2y() -> Optional[float]:
    hit = CACHE.get("t10y2y", 21600)
    if hit is not None:
        return hit or None if hit != 0 else 0.0
    try:
        r = httpx.get("https://fred.stlouisfed.org/graph/fredgraph.csv?id=T10Y2Y", timeout=5.0)
        r.raise_for_status()
        vals = [ln.split(",")[1] for ln in r.text.splitlines()[1:] if "," in ln]
        nums = [float(v) for v in vals if re.match(r"^-?\d+(\.\d+)?$", v)]
        if nums:
            return CACHE.set("t10y2y", round(nums[-1], 2))
    except Exception:
        pass
    CACHE.set("t10y2y", CACHE.stale("t10y2y") or False)
    return CACHE.stale("t10y2y") or None


def annual_inflation(region: str) -> dict[int, float]:
    """Consumer price inflation by calendar year (%), World Bank series FP.CPI.TOTL.ZG."""
    iso3 = REGIONS[region][1]
    key = ("cpi", iso3)
    hit = CACHE.get(key, 86400)
    if hit is not None:
        return hit
    try:
        r = httpx.get(f"https://api.worldbank.org/v2/country/{iso3}/indicator/FP.CPI.TOTL.ZG", params={"format": "json", "per_page": 80}, timeout=12.0)
        r.raise_for_status()
        rows = r.json()[1]
        return CACHE.set(key, {int(x["date"]): float(x["value"]) for x in rows if x.get("value") is not None})
    except Exception:
        return CACHE.stale(key) or {}


# Eurostat publishes monthly consumer prices by category for these countries (dataset prc_hicp_minr, 2025 = 100).
EUROSTAT = {"TR", "DE", "FR", "ES", "IT", "NL", "PT", "CH", "PL", "SE"}
EUROSTAT_URL = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/prc_hicp_minr"
BASKET = ["CP01", "CP041", "CP045", "CP0722", "CP073", "CP11", "CP03", "CP05", "CP06", "CP08", "CP09", "CP10", "CP02", "CP12", "CP13"]


def _eurostat(geo: str, unit: str, codes: list[str], extra: dict) -> dict[str, dict[str, float]]:
    """{category: {month: value}} from a JSON-stat reply."""
    r = httpx.get(EUROSTAT_URL, params=[("format", "JSON"), ("lang", "EN"), ("geo", geo), ("unit", unit), *extra.items(), *[("coicop18", c) for c in codes]], timeout=20.0)
    r.raise_for_status()
    j = r.json()
    cat, months = j["dimension"]["coicop18"]["category"]["index"], j["dimension"]["time"]["category"]["index"]
    out: dict[str, dict[str, float]] = {}
    for c, i in cat.items():
        for m, k in months.items():
            v = j["value"].get(str(i * len(months) + k))
            if v is not None:
                out.setdefault(c, {})[m] = float(v)
    return out


def monthly_prices(region: str) -> Optional[pd.Series]:
    """Official consumer price index by month (month-end dates), or None where Eurostat has no data."""
    if region not in EUROSTAT:
        return None
    key = ("hicp", region)
    hit = CACHE.get(key, 43200)
    if hit is not None:
        return hit if len(hit) else None
    try:
        m = _eurostat(region, "I25", ["TOTAL"], {"sinceTimePeriod": "2000-01"})["TOTAL"]
        s = pd.Series({pd.Period(k, "M").end_time.normalize(): v for k, v in m.items()}).sort_index()
        return CACHE.set(key, s[s > 0])
    except Exception:
        old = CACHE.stale(key)
        CACHE.set(key, old if old is not None else pd.Series(dtype=float))
        return old if old is not None and len(old) else None


def category_inflation(region: str) -> dict:
    """Latest yearly price change by spending category (%), with the month it refers to."""
    key = ("basket", region)
    hit = CACHE.get(key, 43200)
    if hit is not None:
        return hit
    if region in EUROSTAT:
        try:
            d = _eurostat(region, "RCH_A", ["TOTAL", *BASKET], {"lastTimePeriod": "3"})
            month = max(d["TOTAL"])
            rates = {c: d[c][month] for c in ["TOTAL", *BASKET] if month in d.get(c, {})}
            if len(rates) > 8:
                return CACHE.set(key, {"region": region, "source": "eurostat", "month": month, "total": rates.pop("TOTAL"), "rates": rates})
        except Exception:
            if CACHE.stale(key):
                return CACHE.stale(key)
    cpi = annual_inflation(region)
    return {"region": region, "source": "worldbank" if cpi else None, "month": str(max(cpi)) if cpi else None, "total": round(cpi[max(cpi)], 1) if cpi else None, "rates": {}}


def price_level(index: pd.DatetimeIndex, cpi: dict[int, float], current: Optional[float] = None, monthly: Optional[pd.Series] = None):
    """Cumulative price level on each date. Returns (levels, estimated_years).

    With a monthly index the level follows it; only the weeks after its last month are extended,
    at `current` or at the last published yearly rate. Otherwise annual rates are spread evenly."""
    if monthly is not None and len(monthly) > 13 and monthly.index[0] <= index[0]:
        last, year = monthly.index[-1], monthly.iloc[-1] / monthly.iloc[-13] - 1
        rate = year if current is None else current / 100
        log = np.log(monthly.to_numpy())
        days = monthly.index.to_numpy().astype("datetime64[D]").astype(float)
        x = index.to_numpy().astype("datetime64[D]").astype(float)
        y = np.interp(x, days, log) + np.maximum(x - days[-1], 0) / 365.25 * np.log1p(rate)
        return pd.Series(np.exp(y - y[0]), index=index), ([index[-1].year] if (index[-1] - last).days > 75 else [])
    years = sorted(set(index.year))
    last = max(cpi) if cpi else None
    rate, est = {}, []
    for y in years:
        if y in cpi:
            rate[y] = cpi[y]
        elif current is not None:
            rate[y] = current
            est.append(y)
        elif last is not None:
            rate[y] = cpi[last] if y > last else cpi[min(cpi)]
            est.append(y)
        else:
            return None, years
    level, out, prev = 0.0, [], None
    for d in index:
        if prev is not None:
            level += np.log1p(rate[d.year] / 100) * (d - prev).days / 365.25
        out.append(level)
        prev = d
    return pd.Series(np.exp(out), index=index), est


def home_prices(index: pd.DatetimeIndex, region: str, current: Optional[float] = None) -> dict:
    """Price level for a set of dates plus what the reader needs to judge it."""
    m = monthly_prices(region)
    cpi = annual_inflation(region) if m is None else {}
    level, est = price_level(index, cpi, current, m)
    if level is None:
        return {"level": None, "by_year": {}, "estimated": [], "source": None, "until": None}
    by = {}
    for y in sorted(set(index.year)):
        if m is not None:
            now = m[m.index.year == y]
            before = m[m.index.year == y - 1]
            if len(now) and len(before):
                by[str(y)] = round(float(now.iloc[-1] / before.iloc[-1] - 1) * 100, 1)
        else:
            by[str(y)] = round(cpi.get(y, current if current is not None else cpi[max(cpi)] if cpi else 0), 1)
    return {"level": level, "by_year": by, "estimated": est, "source": "eurostat" if m is not None else "worldbank", "until": m.index[-1].strftime("%Y-%m") if m is not None else str(max(cpi)) if cpi else None}


def search_symbols(q: str) -> list[dict]:
    q = q.strip()[:40]
    if len(q) < 1:
        return []
    key = ("search", q.lower())
    hit = CACHE.get(key, 86400)
    if hit is not None:
        return hit
    try:
        with _YF_SLOTS:
            quotes = yf.Search(q, max_results=10, news_count=0).quotes
    except Exception:
        return []
    out = [{"symbol": x["symbol"], "name": x.get("shortname") or x.get("longname") or "", "exchange": x.get("exchDisp") or x.get("exchange") or "", "type": x.get("quoteType") or ""} for x in quotes if x.get("symbol") and SYMBOL_RE.match(x["symbol"].upper())]
    return CACHE.set(key, out)
