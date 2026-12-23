import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import fake_yfinance

sys.modules["yfinance"] = fake_yfinance  # tests never touch the network

import httpx
import pytest

PARA = "Our data center platform serves many customers across industries. " * 45
REPORT = f"""<html><head><title>x</title><style>p{{}}</style></head><body><ix:header><ix:hidden>SECRET 999999 hidden</ix:hidden></ix:header>
<div>Table of Contents</div><table><tr><td>Item 1.</td><td>Business</td><td>4</td></tr><tr><td>Item 1A.</td><td>Risk Factors</td><td>13</td></tr><tr><td>Item 7.</td><td>Management&#8217;s Discussion</td><td>36</td></tr><tr><td>Item 8.</td><td>Financial Statements</td><td>50</td></tr></table>
<p>Item 1. Business</p><p>{PARA}</p><p>We compete on performance. See Item 7 for details about our results of operations.</p>
<p>Item 1A. Risk Factors</p><p>We depend on third-party foundries to manufacture our products, and supply constraints could harm our business.</p><p>Export controls may restrict our sales to China. {PARA}</p>
<p>Item 1B. Unresolved Staff Comments</p><p>Not applicable.</p>
<p>Item 7. Management&#8217;s Discussion and Analysis</p><p>Gross margin decreased in fiscal year 2026 due to a $4.5 billion charge associated with H20 excess inventory and purchase obligations in the first quarter.</p>
<table><tr><td>Revenue</td><td>$</td><td>215,938</td><td>$</td><td>130,497</td></tr><tr><td>Networking growth</td><td>142</td><td>%</td></tr></table><p>{PARA}</p>
<p>Item 8. Financial Statements</p><p>Cash and cash equivalents were $10,605 million. {PARA}</p></body></html>"""


def fake_get(url, **kw):
    u, body = str(url), None
    if "company_tickers" in u:
        body = {"0": {"cik_str": 1045810, "ticker": "NVDA", "title": "NVIDIA CORP"}, "1": {"cik_str": 1071321, "ticker": "TKC", "title": "TURKCELL ILETISIM HIZMETLERI A S"}}
    elif "submissions/CIK0001045810" in u:
        body = {"filings": {"recent": {"form": ["8-K", "10-K"], "accessionNumber": ["0-0-1", "0001045810-26-000021"], "primaryDocument": ["a.htm", "nvda.htm"], "filingDate": ["2026-05-01", "2026-02-25"]}}}
    elif "submissions/CIK0001071321" in u:
        body = {"filings": {"recent": {"form": ["6-K", "20-F"], "accessionNumber": ["0-0-1", "0001-26-3"], "primaryDocument": ["a.htm", "tkc.htm"], "filingDate": ["2026-05-01", "2026-03-20"]}}}
    elif "Archives" in u:
        return httpx.Response(200, text=REPORT, request=httpx.Request("GET", u))
    elif "worldbank" in u:
        body = [{}, [{"date": "2026", "value": None}, {"date": "2025", "value": 34.9}, {"date": "2024", "value": 58.5}, {"date": "2023", "value": 53.9}, {"date": "2022", "value": 72.3}, {"date": "2021", "value": 19.6}]] if "TUR" in u else [{}, [{"date": "2025", "value": 2.7}, {"date": "2024", "value": 2.9}, {"date": "2023", "value": 4.1}, {"date": "2022", "value": 8.0}, {"date": "2021", "value": 4.7}]]
    elif "fred" in u:
        return httpx.Response(200, text="DATE,T10Y2Y\n2026-12-18,0.61\n2026-12-19,.\n", request=httpx.Request("GET", u))
    return httpx.Response(200 if body is not None else 404, json=body or {}, request=httpx.Request("GET", u))


@pytest.fixture(autouse=True)
def world(monkeypatch):
    from engine import data, store
    from rag_engine import parser_chunker, sec_fetcher
    import server

    monkeypatch.setattr(httpx, "get", fake_get)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    data.CACHE.clear(); parser_chunker._INDEXES.clear(); sec_fetcher._MAP.update(at=0, by_ticker={}); server._HITS.clear()
    store._store = store.Store("sqlite:///:memory:")
    fake_yfinance.FAIL = False
    yield


@pytest.fixture
def api():
    from fastapi.testclient import TestClient
    import server

    return TestClient(server.app, raise_server_exceptions=False)


def gemini_client(*replies):
    """Fake Gemini endpoint that returns the given texts in order."""
    q = list(replies)

    def h(req):
        r = q.pop(0)
        if isinstance(r, int):
            return httpx.Response(r)
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": r if isinstance(r, str) else json.dumps(r)}]}}], "usageMetadata": {"totalTokenCount": 10}})

    return httpx.Client(transport=httpx.MockTransport(h))
