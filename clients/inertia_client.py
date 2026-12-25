"""Inertia Quant from Python.

    curl -O https://YOUR-SITE/inertia_client.py      # or save it from the browser
    pip install httpx pandas

    from inertia_client import Inertia
    iq = Inertia("https://YOUR-SITE", region="TR")
    iq.lens({"THYAO.IS": 1}, period="5y")["real_gain_pct"]
    iq.prices("NVDA", period="2y").pct_change().std()

Every method returns the server's answer as a dict; `prices`, `curve` and `signals` return pandas
objects. The full list of addresses is at https://YOUR-SITE/docs.
"""
from __future__ import annotations

import httpx
import pandas as pd


class InertiaError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(f"{message} ({code})")
        self.code = code


class Inertia:
    def __init__(self, url: str, region: str = "US", currency: str | None = None, timeout: float = 120):
        self.region, self.currency = region, currency
        self._http = httpx.Client(base_url=url.rstrip("/"), timeout=timeout)

    def call(self, path: str, body: dict | None = None, **params) -> dict:
        r = self._http.get(path, params={k: v for k, v in params.items() if v is not None}) if body is None else self._http.post(path, json=body)
        try:
            d = r.json()
        except ValueError:
            raise InertiaError("http", f"status {r.status_code}") from None
        if r.status_code >= 400:
            raise InertiaError(d.get("code", "http"), d.get("detail", f"status {r.status_code}"))
        return d

    # ---- prices
    def prices(self, symbol: str, period: str = "1y", base: str | None = None) -> pd.Series:
        d = self.call(f"/api/chart/{symbol}", period=period, base=base)
        return pd.Series(d["close"], pd.to_datetime(d["dates"]), name=f"{d['symbol']} ({d['currency']})")

    def signals(self, symbols: list[str]) -> pd.DataFrame:
        return pd.DataFrame(self.call("/api/screener", {"tickers": symbols})["signals"]).set_index("ticker")

    # ---- questions about money
    def lens(self, weights: dict[str, float], period: str = "5y", first: float = 10000, monthly: float = 0, inflation: float | None = None) -> dict:
        return self.call("/api/lens", {"weights": weights, "region": self.region, "currency": self.currency, "period": period, "first": first, "monthly": monthly, "current_inflation": inflation})

    def read_claim(self, text: str) -> dict:
        return self.call("/api/claim/read", {"text": text, "region": self.region})

    def check_claim(self, text: str | None = None, **form) -> dict:
        """check_claim("NVDA made 10x in 5 years") or check_claim(kind="return", symbols=["NVDA"], claimed=10, months=60)"""
        if text:
            form = {**{k: v for k, v in self.read_claim(text).items() if v is not None and k not in ("reader", "loss")}, **form}
        return self.call("/api/claim/check", {**form, "region": self.region, "base": self.currency})

    def inflation(self, region: str | None = None) -> dict:
        return self.call("/api/inflation", region=region or self.region)

    # ---- portfolios
    def optimise(self, symbols: list[str], period: str = "2y", risk_free: float = 4.25, method: str = "ledoit_wolf", min_weight: float = 0, max_weight: float = 1) -> dict:
        return self.call("/api/optimize", {"tickers": symbols, "period": period, "risk_free_rate": risk_free, "method": method, "min_weight": min_weight, "max_weight": max_weight, "base": self.currency})

    def backtest(self, weights: dict[str, float], benchmark: str = "SPY", period: str = "3y", rebalance: str = "monthly", cost_bps: float = 10, risk_free: float = 4.25) -> dict:
        return self.call("/api/backtest", {"weights": weights, "benchmark": benchmark, "period": period, "rebalance": rebalance, "cost_bps": cost_bps, "risk_free_rate": risk_free, "base": self.currency})

    @staticmethod
    def curve(result: dict) -> pd.DataFrame:
        """The time series inside a lens, backtest or claim result."""
        s = result["series"]
        return pd.DataFrame({k: v for k, v in s.items() if k != "dates" and v is not None}, index=pd.to_datetime(s["dates"]))

    # ---- filings and the site's own record
    def ask_filing(self, ticker: str, question: str, lang: str = "en") -> dict:
        return self.call("/api/sec-ai/ask", {"ticker": ticker, "question": question, "lang": lang})

    def compare_filings(self, ticker: str, lang: str = "en") -> dict:
        return self.call(f"/api/sec-ai/compare/{ticker}", lang=lang)

    def track_record(self) -> dict:
        return self.call("/api/track")
