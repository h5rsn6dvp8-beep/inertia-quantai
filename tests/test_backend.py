import json, time

import fake_yfinance as yf
import numpy as np
import pandas as pd
import pytest
from conftest import gemini_client

from engine import alerts, data, quant
from engine.store import store
from rag_engine import evaluator, qa_chain
from rag_engine.parser_chunker import expand_query, index_filing, load_index
from rag_engine.sec_fetcher import fetch_latest_annual_report

OWNER = {"X-Owner": "a" * 32}


# ---- market data
def test_one_bad_symbol_does_not_break_the_rest(api):
    r = api.post("/api/screener", json={"tickers": ["NVDA", "AAPL", "WRONG"]}).json()
    assert {x["ticker"] for x in r["signals"]} == {"NVDA", "AAPL"} and r["missing"] == ["WRONG"]


def test_live_markets_without_vix_shows_nothing_invented(api, monkeypatch):
    monkeypatch.delitem(yf.SPEC, "^VIX")
    r = api.get("/api/markets/live?region=TR").json()
    assert r["vix"] is None and r["regime"] is None and len(r["markets"]) >= 6
    gram = next(m for m in r["markets"] if m["key"] == "GOLD_G")
    assert gram["price"] == pytest.approx(4300 * 44.1 / 31.1034768, rel=1e-4)


def test_unknown_region_and_fred(api):
    r = api.get("/api/markets/live?region=XX").json()
    assert r["region"] == "US" and r["fred_10y2y"] == 0.61


def test_stale_prices_survive_an_outage(api):
    data.raw_closes(["SPY"], "1y")
    k = next(iter(data.CACHE._d)); t, v = data.CACHE._d[k]; data.CACHE._d[k] = (0, v)
    yf.FAIL = True
    assert api.get("/api/chart/SPY?period=1y").status_code == 200
    assert api.get("/api/chart/AAPL").json()["code"] == "no_data"


def test_pence_and_currency_conversion():
    px, _ = data.aligned_prices(["VOD.L", "SAP.DE", "THYAO.IS"], "1y", "TRY")
    assert px["VOD.L"].iloc[-1] == pytest.approx(0.95 / 0.75 * 44.1, rel=1e-3)
    assert px["SAP.DE"].iloc[-1] == pytest.approx(210 / 0.86 * 44.1, rel=1e-3)
    assert px["THYAO.IS"].iloc[-1] == pytest.approx(310, rel=1e-3)


@pytest.mark.parametrize("sym,ccy", [("TRY=X", "TRY"), ("EURTRY=X", "TRY"), ("GC=F", "USD"), ("^GDAXI", "EUR"), ("BTC-EUR", "EUR"), ("BRK-B", "USD"), ("7203.T", "JPY"), ("RELIANCE.NS", "INR")])
def test_symbol_currency(sym, ccy):
    assert data.symbol_currency(sym) == ccy


def test_young_asset_is_reported():
    _, info = data.aligned_prices(["YOUNG", "SPY"], "3y", "USD")
    assert info["limited_by"] == "YOUNG"


# ---- portfolio maths
def test_crypto_does_not_distort_annual_return(api):
    r = api.post("/api/backtest", json={"weights": {"NVDA": 0.35, "SPY": 0.35, "GLD": 0.2, "BTC-USD": 0.1}, "period": "3y"}).json()
    m, d = r["metrics"], r["series"]["dates"]
    yrs = (pd.Timestamp(d[-1]) - pd.Timestamp(d[0])).days / 365.25
    assert m["cagr"] == pytest.approx(((m["final_value"] / 10000) ** (1 / yrs) - 1) * 100, abs=0.02)
    assert 700 < len(d) < 800


def test_portfolio_equal_to_benchmark_matches_it(api):
    m = api.post("/api/backtest", json={"weights": {"SPY": 1}, "benchmark": "SPY"}).json()["metrics"]
    assert m["final_value"] == m["bench_final_value"] and m["cagr"] == m["bench_cagr"]


def test_costs_and_rebalancing_against_a_slow_reference():
    px, _ = data.aligned_prices(["NVDA", "GLD"], "2y", "USD")
    got = quant.backtest(px, {"NVDA": 0.6, "GLD": 0.4}, None, 1000, "monthly", 20, 0)["metrics"]["final_value"]
    cash, units, paid = 1000 * (1 - 0.002), None, 0
    for i, (d, p) in enumerate(px.iterrows()):
        if units is None:
            units = np.array([0.6, 0.4]) * cash / p.values
        val = float(units @ p.values)
        if i and i + 1 < len(px) and px.index[i + 1].month != d.month:
            val -= np.abs(units * p.values / val - [0.6, 0.4]).sum() * val * 0.002
            units = np.array([0.6, 0.4]) * val / p.values
    assert got == pytest.approx(val, abs=0.006)


def test_missing_asset_is_an_error_not_a_silent_reweight(api):
    r = api.post("/api/backtest", json={"weights": {"NVDA": 0.5, "WRONG": 0.5}})
    assert r.status_code == 404 and r.json()["info"]["symbols"] == ["WRONG"]


def test_optimiser_beats_random_search_and_respects_limits(api):
    q = {"tickers": ["NVDA", "SPY", "GLD", "AAPL", "MSFT", "THYAO.IS"], "base": "USD"}
    r = api.post("/api/optimize", json=q).json()
    px, _ = data.aligned_prices(q["tickers"], "2y", "USD")
    x = px.pct_change().dropna().to_numpy(); ppy = data.periods_per_year(px.index); mu, c = x.mean(0) * ppy, np.cov(x, rowvar=False) * ppy
    W = np.random.default_rng(0).dirichlet(np.ones(6), 100000); v = np.sqrt(np.einsum("ij,jk,ik->i", W, c, W))
    assert r["max_sharpe"]["sharpe"] >= ((W @ mu - 0.0425) / v).max() - 2e-3 and r["min_vol"]["vol_pct"] <= v.min() * 100 + 0.02
    r = api.post("/api/optimize", json={**q, "min_weight": 0.05, "max_weight": 0.3}).json()
    for p in ("max_sharpe", "min_vol"):
        w = r[p]["weights"].values(); assert min(w) >= 4.99 and max(w) <= 30.01 and sum(w) == pytest.approx(100, abs=0.05)
    assert api.post("/api/optimize", json={**q, "max_weight": 0.1}).json()["code"] == "bad_limits"


def test_rsi_extremes():
    assert quant.rsi(pd.Series(range(1, 60), dtype=float)).iloc[-1] == 100
    assert quant.rsi(pd.Series([5.0] * 40)).iloc[-1] == 50 and np.isnan(quant.rsi(pd.Series(range(1, 60), dtype=float)).iloc[5])


def test_bot_never_trades_on_the_signal_bar():
    s = data.aligned_prices(["NVDA"], "2y")[0]["NVDA"]; r = quant.rsi(s)
    out = quant.rule_bot(s, 1000, 45, 60, 0)
    assert out["trades"]
    for t in out["trades"]:
        i = s.index.get_loc(pd.Timestamp(t["date"]))
        if t["side"] == "BUY":
            assert r.iloc[i - 1] < 45


# ---- reality lens
def test_lens_known_answer():
    idx = pd.bdate_range("2024-01-01", "2026-01-01"); px = pd.DataFrame({"A": np.linspace(100, 200, len(idx)), "GC=F": 50.0}, idx)
    level = pd.Series(np.linspace(1, 1.5, len(idx)), idx)
    r = quant.lens(px, {"A": 1}, {"gold": "GC=F"}, level, 1000, 0)
    assert r["value"] == 2000 and r["break_even"] == 1500 and r["paid_today_money"] == 1500 and r["real_gain_pct"] == pytest.approx(33.33, abs=0.01) and r["alternatives"]["gold"] == 1000
    m = quant.lens(px, {"A": 1}, {}, level, 0, 100)
    assert m["paid"] == 2500  # 25 month starts between Jan 2024 and Jan 2026


def test_lens_endpoint_marks_estimated_inflation(api):
    r = api.post("/api/lens", json={"weights": {"THYAO.IS": 1}, "region": "TR", "period": "3y", "first": 1000}).json()
    assert r["currency"] == "TRY" and r["inflation_estimated_years"] == [2026] and r["inflation_last_official"] == 2025 and set(r["alternatives"]) == {"gold", "sp500", "home_index", "dollar"}
    assert api.post("/api/lens", json={"weights": {"THYAO.IS": 1}, "region": "TR", "period": "3y", "current_inflation": 10}).json()["inflation_by_year"]["2026"] == 10


# ---- portfolio
def test_portfolio_in_any_currency(api):
    items = [{"ticker": "THYAO.IS", "qty": 10, "avg_cost": 155, "currency": "TRY"}, {"ticker": "VOD.L", "qty": 100, "avg_cost": 0.95, "currency": "GBP"}, {"ticker": "GONE", "qty": 1, "avg_cost": 1, "currency": "USD"}]
    r = api.post("/api/portfolio/evaluate", json={"items": items, "base": "EUR"}).json()
    a, b = r["rows"]
    assert a["value"] == pytest.approx(3100 / 44.1 * 0.86, rel=1e-3) and a["pnl_pct"] == pytest.approx(100, abs=0.1)
    assert b["spot"] == pytest.approx(0.95) and b["pnl_pct"] == pytest.approx(0, abs=0.01) and r["missing"] == ["GONE"]


# ---- filings
def test_sections_ignore_table_of_contents_and_hidden_data():
    ix = index_filing(fetch_latest_annual_report("nvda"))
    text = "".join(c["text"] for c in ix.chunks)
    assert "999999" not in text and "$215,938" in text and "142%" in text
    where = {c["section"] for c in ix.chunks if "4.5 billion" in c["text"]}
    assert where == {"Item 7 - MD&A"} and {c["section"] for c in ix.chunks if "foundries" in c["text"]} == {"Item 1A - Risk Factors"}


def test_reindexing_replaces_instead_of_duplicating():
    n = len(index_filing(fetch_latest_annual_report("NVDA")).chunks); index_filing(fetch_latest_annual_report("NVDA"))
    from rag_engine import parser_chunker
    parser_chunker._INDEXES.clear()
    assert len(load_index("NVDA").chunks) == n and store().run("SELECT COUNT(*) FROM filings")[0][0][0] == 1


@pytest.mark.parametrize("q", ["Brüt kâr marjı neden düştü?", "Warum ist die Bruttomarge gesunken?", "¿Por qué bajó el margen bruto?", "Почему снизилась валовая маржа?", "لماذا انخفض هامش الربح؟", "毛利率为什么下降？"])
def test_questions_in_other_languages_find_the_right_passage(q):
    ix = index_filing(fetch_latest_annual_report("NVDA"))
    assert any("Gross margin decreased" in h["text"] for h in ix.search(expand_query(q), 2))


def test_foreign_company_20f_and_not_filer(api):
    assert api.post("/api/sec-ai/ingest/TKC").json()["form_type"] == "20-F"
    assert api.post("/api/sec-ai/ask", json={"ticker": "THYAO", "question": "risk?"}).json()["code"] == "not_sec_filer"


GOOD = {"found": True, "answer": "Stok karşılığı 4,5 milyar dolar oldu [1].", "quotes": [{"passage": 1, "text": "Gross margin decreased in fiscal year 2026 due to a $4.5 billion charge associated with H20 excess inventory"}]}


@pytest.mark.parametrize("change,status,stray", [({}, "verified", []), ({"answer": "Karşılık 45 milyar dolar oldu [1]."}, "partial", ["45"]), ({"answer": "Marj 71,3 puan düştü [1]."}, "partial", ["71,3"]),
                                                 ({"quotes": [{"passage": 1, "text": "Gross margin increased strongly in fiscal year 2026 for everyone"}]}, "partial", []), ({"quotes": []}, "partial", []), ({"found": False, "answer": ""}, "not_found", [])])
def test_model_answers_are_checked(monkeypatch, change, status, stray):
    monkeypatch.setenv("GOOGLE_API_KEY", "x")
    r = qa_chain.ask_sec_filing("Brüt kâr marjı neden düştü?", "NVDA", lang="tr", client=gemini_client("gross margin decrease", {**GOOD, **change}))
    assert r["status"] == status and r["unsupported_numbers"] == stray


def test_second_model_takes_over_and_total_failure_still_shows_passages(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "x"); monkeypatch.setattr(time, "sleep", lambda s: None)
    r = qa_chain.ask_sec_filing("Why did gross margin fall?", "NVDA", client=gemini_client(503, GOOD))
    assert r["telemetry"]["model"] == qa_chain.MODELS[1]
    r = qa_chain.ask_sec_filing("Why did gross margin fall?", "NVDA", client=gemini_client(503, 503))
    assert r["mode"] == "passages" and r["sources"]


def test_numbers_across_locales():
    n = qa_chain.numbers
    known = set().union(*n("$215,938 and 4.5 and 130,497").values())
    assert all(v & known for v in n("215.938 / 4,5 / 130 497 / ٤٫٥").values()) and not (n("45")["45"] & known)


def test_benchmark_catches_a_model_that_makes_things_up(tmp_path):
    def liar(q, **k):
        return {"mode": "model", "status": "partial", "answer": "NVDA 10-K says 77 [1]", "quotes": [], "unsupported_numbers": ["77"], "telemetry": {"latency_ms": 5}}

    s = evaluator.run_benchmark(pause=0, out=str(tmp_path / "r.json"), ask=liar)["summary"]
    assert s["accuracy_percent"] == 0 and s["hallucination_rate_percent"] == 100
    assert evaluator.wilson(0, 10) == (0.0, 27.8)


# ---- sync, alerts, safety
def test_vault(api):
    vid, tok = "b" * 32, {"X-Vault-Token": "c" * 64}
    put = lambda rev, t=tok, blob="A" * 40: api.put(f"/api/vault/{vid}", json={"blob": blob, "base_rev": rev}, headers=t)
    assert put(0).json()["rev"] == 1 and put(1, blob="B" * 40).json()["rev"] == 2
    assert put(1).json()["code"] == "vault_conflict" and put(2, {"X-Vault-Token": "d" * 64}).status_code == 403
    assert api.get(f"/api/vault/{vid}", headers=tok).json()["blob"] == "B" * 40
    assert api.get(f"/api/vault/{vid}", headers={"X-Vault-Token": "d" * 64}).status_code == 404
    assert api.delete(f"/api/vault/{vid}", headers=tok).json()["deleted"] and api.get(f"/api/vault/{vid}", headers=tok).status_code == 404


PUSH = {"endpoint": "https://fcm.googleapis.com/fcm/send/abc", "keys": {"p256dh": "k", "auth": "a"}}


def test_alert_fires_once_and_dead_subscriptions_are_dropped(api):
    for lvl in (100, 1000):
        assert api.post("/api/alerts", json={"symbol": "NVDA", "kind": "above", "level": lvl, "lang": "tr", "push": PUSH}, headers=OWNER).status_code == 200
    sent = []
    assert alerts.check(lambda *a: sent.append(a) or "gone") == {"checked": 2, "fired": 1} and alerts.check(lambda *a: sent.append(a))["fired"] == 0
    assert len(sent) == 1 and "alarmın" in sent[0][2]
    rows = api.get("/api/alerts", headers=OWNER).json()["alerts"]
    assert sorted((r["level"], bool(r["fired"]), r["push"]) for r in rows) == [(100, True, False), (1000, False, True)]
    assert api.get("/api/alerts", headers={"X-Owner": "f" * 32}).json()["alerts"] == []
    assert not api.delete(f"/api/alerts/{rows[0]['id']}", headers={"X-Owner": "f" * 32}).json()["deleted"]


@pytest.mark.parametrize("url", ["http://fcm.googleapis.com/x", "https://169.254.169.254/latest", "https://evil.com/fcm.googleapis.com", "https://fcm.googleapis.com.evil.com/x"])
def test_push_cannot_be_pointed_elsewhere(api, url):
    assert api.post("/api/alerts", json={"symbol": "NVDA", "kind": "above", "level": 1, "push": {**PUSH, "endpoint": url}}, headers=OWNER).json()["code"] == "bad_push"


def test_vapid_keys_are_stable_and_valid():
    from py_vapid import Vapid
    k = alerts.vapid_public(); assert k == alerts.vapid_public() and len(k) == 87 and Vapid.from_string(alerts.vapid_private())


def test_cron_needs_key(api, monkeypatch):
    assert api.get("/api/cron/alerts").status_code == 403
    monkeypatch.setenv("CRON_KEY", "s3"); assert api.get("/api/cron/alerts", headers={"X-Cron-Key": "s3"}).json() == {"checked": 0, "fired": 0}


def test_rate_limit_and_validation(api):
    assert api.post("/api/optimize", json={"tickers": ["A"], "method": "magic"}).status_code == 422
    assert api.get("/lang/..%2f..%2fserver.json").status_code == 404 and api.get("/server.py").status_code == 404
    codes = [api.post("/api/plan", json={"question": "hello there"}).status_code for _ in range(17)]
    assert codes[0] == 503 and codes[-1] == 429


def test_plan_is_sanitised(api, monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "x")
    monkeypatch.setattr(qa_chain, "gemini", lambda *a, **k: (json.dumps({"tool": "lens", "symbols": ["thyao.is", "<script>"], "weights": [1, 2], "amount": -5, "years": 900}), {}))
    r = api.post("/api/plan", json={"question": "what if I bought THY"}).json()
    assert r["symbols"] == ["THYAO.IS"] and r["weights"] == [] and r["amount"] == 0 and r["years"] == 40


def test_health_survives_a_dead_database(monkeypatch):
    from fastapi.testclient import TestClient

    import server

    def dead():
        raise OSError("no database")

    monkeypatch.setattr(server, "store", dead)
    c = TestClient(server.app)
    r = c.get("/api/health")
    assert r.status_code == 200 and r.json()["storage"] == "unavailable"
    assert c.head("/api/health").status_code == 200 and c.head("/").status_code == 200


def test_idle_alert_checks_leave_the_database_asleep(api, monkeypatch):
    db, seen = alerts.store(), []
    real = db.run
    monkeypatch.setattr(db, "run", lambda *a: seen.append(a[0]) or real(*a))
    alerts.changed()
    for _ in range(5):
        alerts.check(lambda *a: "sent")
    assert len(seen) == 1
    aid = api.post("/api/alerts", json={"symbol": "NVDA", "kind": "above", "level": 1e9}, headers=OWNER).json()["id"]
    seen.clear()
    assert alerts.check(lambda *a: "sent")["checked"] == 1 and alerts.check(lambda *a: "sent")["checked"] == 1 and len(seen) == 1
    api.delete(f"/api/alerts/{aid}", headers=OWNER)
    assert alerts.check(lambda *a: "sent")["checked"] == 0


def test_rate_limit_uses_the_configured_client_header(api, monkeypatch):
    import server

    monkeypatch.setattr(server, "IP_HEADER", "x-real-ip")
    monkeypatch.setitem(server.LIMITS, "/api/alerts", 1)
    ask = lambda ip: api.get("/api/alerts", headers={**OWNER, "x-real-ip": ip, "x-forwarded-for": "9.9.9.9"}).status_code
    assert ask("1.1.1.1") == 200 and ask("1.1.1.1") == 429 and ask("2.2.2.2") == 200
