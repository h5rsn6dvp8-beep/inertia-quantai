import json, re, sys, time

import fake_yfinance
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
    assert r["currency"] == "TRY" and r["inflation_estimated_years"] == [2026] and r["inflation_until"] == "2025" and r["inflation_source"] == "worldbank" and set(r["alternatives"]) == {"gold", "sp500", "home_index", "dollar"}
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
    monkeypatch.setenv("CRON_KEY", "s3"); assert api.get("/api/cron/alerts", headers={"X-Cron-Key": "s3"}).json() == {"checked": 0, "fired": 0, "reminders": {"due": 0, "sent": 0}}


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


# --------------------------------------------------------------------------- version 5
def series(values, start="2015-01-01", freq="B"):
    return pd.Series(np.asarray(values, dtype=float), pd.date_range(start, periods=len(values), freq=freq))


@pytest.mark.parametrize("text,region,want", [
    ("THYAO 3 yılda 5 kat kazandırdı", "TR", dict(kind="return", symbols=["THYAO.IS"], claimed=5.0, months=36)),
    ("NVDA made 10x in 5 years", "US", dict(kind="return", symbols=["NVDA"], claimed=10.0, months=60)),
    ("SAP hat sich in 3 Jahren verdoppelt", "DE", dict(kind="return", symbols=["SAP.DE"], claimed=2.0, months=36)),
    ("NVDA subió un 400% en 2 años", "ES", dict(kind="return", symbols=["NVDA"], claimed=5.0, months=24)),
    ("Bitcoin a multiplié par 8 en 3 ans", "FR", dict(kind="return", symbols=["BTC-USD"], claimed=8.0, months=36)),
    ("Bitcoin 2020'den beri %900 arttı", "TR", dict(kind="return", symbols=["BTC-USD"], claimed=10.0, since=2020)),
    ("Altın son 10 yılda borsayı yendi", "TR", dict(kind="compare", symbols=["GC=F", "XU100.IS"], months=120)),
    ("Gold always beats stocks", "US", dict(kind="compare", symbols=["GC=F", "^GSPC"])),
    ("Ayda %10 garanti kazanç", "TR", dict(kind="promise", rate=10.0, freq="month", sure=True)),
    ("günde %2 kazandıran robot", "TR", dict(kind="promise", rate=2.0, freq="day")),
    ("RSI 30 altında al 70 üstünde sat, NVDA 5 yılda %300 kazandırır", "TR", dict(kind="strategy", rule="rsi", symbols=["NVDA"], claimed=4.0, params={"buy": 30, "sell": 70})),
    ("Golden cross 50/200 on AAPL works", "US", dict(kind="strategy", rule="ma", symbols=["AAPL"], params={"fast": 50, "slow": 200})),
    ("الذهب ارتفع 80% في 3 سنوات", "SA", dict(kind="return", symbols=["GC=F"], claimed=1.8, months=36)),
])
def test_claims_are_read_in_many_languages(text, region, want):
    from engine.claims import read_claim

    got = read_claim(text, region)
    assert {k: got[k] for k in want} == want


def test_judge_uses_a_fair_scale():
    from engine.claims import judge

    assert judge(4.6, 5) == "true" and judge(2.0, 5) == "exaggerated" and judge(0.8, 5) == "false" and judge(9, 5) == "understated" and judge(1.09, 1.10) == "true" and judge(0.5, 0.52) == "true"


def test_windows_match_a_slow_loop():
    from engine.claims import _windows

    s = series(np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.01, 700))))
    w = _windows(s, 200)
    for d in w.index[::37]:
        assert w[d] == pytest.approx(s[: d + pd.Timedelta(days=200)].iloc[-1] / s[d])
    assert (w.index[-1] + pd.Timedelta(days=200)) <= s.index[-1]


def test_claim_check_return_agrees_with_prices(api):
    r = api.post("/api/claim/check", json={"kind": "return", "symbols": ["THYAO.IS"], "claimed": 5, "months": 36, "region": "TR"}).json()
    s = fake_yfinance._series("THYAO.IS", "max")
    want = s.iloc[-1] / s[s.index >= pd.Timestamp(r["start"])].iloc[0]
    assert r["actual"] == pytest.approx(want, rel=1e-3) and r["home"]["currency"] == "TRY" and r["windows"]["share"] <= 100 and r["series"]["claimed"][-1] == pytest.approx(5, rel=1e-3)
    assert api.post("/api/claim/check", json={"kind": "return", "symbols": ["YOUNG"], "claimed": 5, "months": 60}).json()["code"] == "too_young"
    assert api.post("/api/claim/check", json={"kind": "return", "symbols": ["NVDA"], "months": 60}).json()["code"] == "claim_open"


def test_promise_arithmetic(api):
    r = api.post("/api/claim/check", json={"kind": "promise", "rate": 10, "freq": "month", "sure": True, "region": "TR"}).json()
    assert r["yearly_pct"] == pytest.approx((1.1**12 - 1) * 100, abs=0.1) and r["growth"]["5"] == pytest.approx(1.1**60, rel=1e-3) and r["verdict"] == "red_flag" and r["double_months"] == pytest.approx(7.3, abs=0.05)
    assert api.post("/api/claim/check", json={"kind": "promise", "rate": 3, "freq": "year", "region": "US"}).json()["verdict"] == "plausible"
    assert api.post("/api/claim/check", json={"kind": "promise", "rate": 900, "freq": "day", "region": "US"}).status_code == 200


def test_strategy_positions_never_see_tomorrow():
    from engine.claims import positions

    s = series(np.exp(np.cumsum(np.random.default_rng(5).normal(0, 0.02, 600))))
    for rule, p in (("rsi", {"buy": 35, "sell": 65}), ("ma", {"fast": 10, "slow": 40}), ("dip", {"drop": 8})):
        full = positions(s, rule, p)
        for cut in (150, 333, 512):
            assert (positions(s.iloc[:cut], rule, p) == full[:cut]).all(), rule


def test_luck_test_is_calibrated_and_finds_a_real_edge(monkeypatch):
    """On noise about 5% of rules should look lucky at 5%; with a planted cycle the rule must win."""
    from engine import claims

    lucky = 0
    for k in range(120):
        s = series(np.exp(np.cumsum(np.random.default_rng(k).normal(0.0002, 0.015, 1500))))
        monkeypatch.setattr(claims, "_history", lambda *a, s=s, **q: (s.to_frame("X"), {}))
        lucky += claims.check_strategy("X", "ma", {"fast": 10, "slow": 30}, None, None, None, cost_bps=0)["luck_pct"] <= 5
    assert lucky / 120 < 0.13
    rng = np.random.default_rng(1)  # rising and falling spells of random length: a trend rule has a true edge here
    drift = np.concatenate([np.full(rng.integers(30, 140), 0.004 * (1 if i % 2 else -1)) for i in range(40)])[:2500]
    s = series(np.exp(np.cumsum(drift + rng.normal(0, 0.006, len(drift)))))
    monkeypatch.setattr(claims, "_history", lambda *a, **q: (s.to_frame("X"), {}))
    r = claims.check_strategy("X", "ma", {"fast": 5, "slow": 25}, None, None, None)
    assert r["verdict"] == "edge" and r["luck_pct"] < 1


def test_daily_chart_is_the_same_for_everyone_and_scored_on_the_server(api, monkeypatch):
    from engine import daily

    monkeypatch.setattr(daily, "POOL", ["NVDA", "THYAO.IS", "^GSPC"])
    monkeypatch.setattr(daily, "parse_day", lambda d: __import__("datetime").date(2026, 12, 25))
    monkeypatch.setattr(daily.dt, "date", daily.dt.date)
    monkeypatch.setattr(daily, "_make", lambda k, d: {"symbol": "NVDA", "start": "2020-01-01", "end": "2020-07-01", "prices": [100.0] * 90 + [100 * 1.01 ** (i / 10) if i <= 60 else 100 * 1.01**6 * 0.98 ** ((i - 60) / 10) for i in range(121)]})
    a, b = api.get("/api/daily").json(), api.get("/api/daily").json()
    assert a == b and "symbol" not in a and len(a["prices"]) == a["shown"] + a["steps"] * a["step"] + 1
    r = api.post("/api/daily/finish", json={"d": a["day"], "holds": [1] * 6 + [0] * 6}).json()
    assert r["symbol"] == "NVDA" and r["right"] == [1] * 12 and r["mine_pct"] == pytest.approx((1.01**6 * 0.999**2 - 1) * 100, abs=0.06) and r["hold_pct"] == pytest.approx((1.01**6 * 0.98**6 - 1) * 100, abs=0.06) and r["better_than_pct"] is None
    for _ in range(25):
        api.post("/api/daily/finish", json={"d": a["day"], "holds": [1] * 12})
    assert api.post("/api/daily/finish", json={"d": a["day"], "holds": [1] * 6 + [0] * 6}).json()["better_than_pct"] > 90
    assert api.post("/api/daily/finish", json={"d": a["day"], "holds": [1] * 3}).json()["code"] == "bad_game"


def test_daily_pick_is_deterministic():
    import datetime as dt
    from engine import daily

    old = daily.POOL
    try:
        daily.POOL = ["NVDA", "THYAO.IS", "^GSPC", "GLD"]
        d = next(dt.date(2027, 1, 1) + dt.timedelta(days=i) for i in range(60) if _ok(daily, dt.date(2027, 1, 1) + dt.timedelta(days=i)))
        a = daily._make(d.isoformat(), d)
        assert a == daily._make(d.isoformat(), d) and a["prices"][daily.SHOWN] == 100 and len(a["prices"]) == 211
    finally:
        daily.POOL = old


def _ok(daily, d):
    from engine.data import DataError

    try:
        return bool(daily._make(d.isoformat(), d))
    except DataError:
        return False


def test_signal_series_equals_the_screener_every_day():
    from engine import quant, track

    s = fake_yfinance._series("THYAO.IS", "2y")
    whole = track.signal_series(s)
    for i in range(60, len(s), 23):
        assert whole.iloc[i] == quant.screen_row("X", s.iloc[: i + 1])["signal"]


def test_track_record_logs_once_and_never_edits(monkeypatch):
    from engine import store, track

    monkeypatch.setattr(track, "UNIVERSE", {"THYAO.IS": "XU100.IS", "NVDA": "^GSPC"})
    monkeypatch.setattr(pd.Timestamp, "now", classmethod(lambda c, tz=None: pd.Timestamp("2026-12-22", tz=tz)))
    assert track.log_today() == 2 and track.log_today() == 0
    store._store.put("track_run", "0")
    before = store._store.run("SELECT * FROM track ORDER BY symbol")[0]
    assert track.log_today() == 0 and store._store.run("SELECT * FROM track ORDER BY symbol")[0] == before
    r = track.report()
    assert r["live"]["logged"] == 2 and "any_day" in r["history"]["groups"] and r["history"]["symbols"] == 2


def test_track_history_finds_no_edge_in_noise(monkeypatch):
    from engine import track

    monkeypatch.setattr(track, "UNIVERSE", {"THYAO.IS": "XU100.IS", "NVDA": "^GSPC", "AAPL": "^GSPC", "MSFT": "^GSPC", "SAP.DE": "^GDAXI"})
    g = track.history()["groups"]
    for k in track.SIGNALS:
        assert g[k]["low"] < g[k]["mean"] < g[k]["high"]


def test_decisions_are_measured_against_doing_nothing(api):
    s = fake_yfinance._series("NVDA", "5y")
    a = s.index[-400]
    items = [{"id": "1", "symbol": "NVDA", "date": a.strftime("%Y-%m-%d"), "kind": k, "months": 6} for k in ("buy",)] + [{"id": "2", "symbol": "NVDA", "date": a.strftime("%Y-%m-%d"), "kind": "sell", "months": 6}, {"id": "3", "symbol": "NOPE", "date": "2026-01-05", "kind": "buy", "months": 3}, {"id": "4", "symbol": "NVDA", "date": s.index[-5].strftime("%Y-%m-%d"), "kind": "buy", "months": 6}]
    r = api.post("/api/decisions/evaluate", json={"items": items, "region": "US"}).json()
    rows = {x["id"]: x for x in r["rows"]}
    end = s[: a + pd.DateOffset(months=6)].iloc[-1]
    assert rows["1"]["effect_pct"] == pytest.approx((end / s[a] - 1) * 100, abs=0.02) and rows["2"]["effect_pct"] == -rows["1"]["effect_pct"] and rows["1"]["ripe"] and not rows["4"]["ripe"] and r["missing"] == ["3"]


def test_inflation_by_category_and_monthly_index(api):
    r = api.get("/api/inflation?region=DE").json()
    assert r["source"] == "eurostat" and r["month"] == "2026-11" and r["rates"]["CP01"] == 31.0 and "TOTAL" not in r["rates"]
    assert api.get("/api/inflation?region=TR").json()["source"] == "worldbank"
    d = data.home_prices(pd.date_range("2021-06-30", "2026-11-30", freq="B"), "DE")
    assert d["source"] == "eurostat" and d["estimated"] == [] and d["level"].iloc[-1] == pytest.approx(1.03 ** (65 / 12), rel=2e-3) and d["by_year"]["2024"] == pytest.approx(3.0, abs=0.05)


def test_filing_comparison_finds_the_planted_change(api):
    r = api.get("/api/sec-ai/compare/NVDA").json()
    assert any("Export controls" in x["text"] for x in r["added"]) and any("pandemic" in x["text"] for x in r["removed"]) and not any("foundries" in x["text"] for x in r["added"] + r["removed"])
    assert r["now"]["filing_date"] == "2026-02-25" and r["before"]["filing_date"] == "2025-02-26"
    assert api.get("/api/sec-ai/compare/TKC").json()["code"] == "no_previous_report"


def test_explanations_with_invented_figures_are_dropped():
    import os
    from rag_engine import compare

    os.environ["GOOGLE_API_KEY"] = "x"
    try:
        items = [{"text": "We lost 12 suppliers in Asia during the year and may lose more."}, {"text": "Export rules may limit sales."}]
        compare.explain(items, "tr", gemini_client({"notes": [{"n": 1, "note": "Şirket 40 tedarikçi kaybetti."}, {"n": 2, "note": "İhracat kuralları satışları sınırlayabilir."}, {"n": 9, "note": "x"}]}))
        assert "note" not in items[0] and items[1]["note"].startswith("İhracat")
    finally:
        os.environ.pop("GOOGLE_API_KEY")


TURKISH = "\n".join(f"\u00a7\u00a7{p}\nFAALİYET RAPORU 2025\n" + t for p, t in enumerate(["Şirketimiz yolcu taşımacılığı alanında hizmet\nvermektedir ve filosunu genişletmeyi planlamaktadır. " * 9, "Yolcu gelirleri 2025 yılında yüzde 18 artarak 612,4 milyar TL\nolarak gerçekleşmiştir. " + "Kargo tarafında talep güçlü seyretmiştir. " * 14, "Kur riski, döviz cinsi borçlar nedeniyle\nyakından izlenmektedir. " * 9], 1))


def test_reader_supplied_report_in_turkish(api):
    r = api.post("/api/report", json={"name": "rapor.pdf", "text": TURKISH}).json()
    assert r["passages"] >= 1 and re.fullmatch("[a-f0-9]{32}", r["id"])
    a = api.post("/api/report/ask", json={"id": r["id"], "question": "Yolcu geliri ne kadar oldu?", "lang": "tr"}).json()
    assert a["mode"] == "passages" and any("612,4 milyar TL olarak" in s["snippet"] for s in a["sources"]) and next(s for s in a["sources"] if "612,4" in s["snippet"])["section"] == "p. 2" and a["source_url"] == ""
    assert api.delete(f"/api/report/{r['id']}").json()["deleted"] and api.post("/api/report/ask", json={"id": r["id"], "question": "Yolcu geliri?"}).json()["code"] == "report_gone"
    assert api.post("/api/report", json={"name": "scan.pdf", "text": "x"}).json()["code"] == "empty_report"


def test_uploaded_report_answers_are_verified():
    import os
    from rag_engine import parser_chunker, qa_chain

    uid = parser_chunker.save_upload("r", TURKISH)["id"]
    os.environ["GOOGLE_API_KEY"] = "x"
    try:
        good = {"found": True, "answer": "Yolcu gelirleri 612,4 milyar TL oldu [1].", "quotes": [{"passage": 1, "text": "Yolcu gelirleri 2025 yılında yüzde 18 artarak 612,4 milyar TL olarak gerçekleşmiştir."}]}
        bad = {**good, "answer": "Yolcu gelirleri 712,4 milyar TL oldu [1]."}
        assert qa_chain.ask_upload(uid, "Yolcu geliri?", 6, "tr", gemini_client("yolcu geliri", good))["status"] == "verified"
        assert qa_chain.ask_upload(uid, "Yolcu geliri?", 6, "tr", gemini_client("yolcu geliri", bad))["unsupported_numbers"] == ["712,4"]
    finally:
        os.environ.pop("GOOGLE_API_KEY")


def test_python_client_against_the_real_app(api, monkeypatch):
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent / "clients"))
    from inertia_client import Inertia, InertiaError

    iq = Inertia("http://x", region="TR")
    iq._http = api
    assert iq.prices("THYAO.IS", "1y").iloc[-1] > 0 and "rsi" in iq.signals(["NVDA"]) and iq.check_claim("THYAO 3 yılda 5 kat kazandırdı")["kind"] == "return" and len(iq.curve(iq.lens({"NVDA": 1}))) > 10
    with pytest.raises(InertiaError):
        iq.prices("NOPE")
    assert api.get("/inertia_client.py").status_code == 200


def test_first_signals_show_up_without_waiting_for_the_cache(api):
    from engine import track
    from engine.store import store
    store().run("DELETE FROM track")
    store().put("track_run", "0")
    data.CACHE.drop("track_live")
    assert track.live()["days"] == 0
    assert track.log_today() > 0
    assert track.live()["days"] >= 1


def test_comparison_without_model_sentences_is_not_kept(api, monkeypatch):
    from rag_engine import compare
    calls = []
    monkeypatch.setenv("GOOGLE_API_KEY", "x")
    data.CACHE.drop(("diff", "NVDA", "fr"))

    def broken(*a, **k):
        calls.append(1)
        raise compare.ModelError("busy")
    monkeypatch.setattr(compare, "gemini", broken)
    assert compare.compare_reports("NVDA", "fr")["explained"] is False
    n = len(calls)
    monkeypatch.setattr(compare, "gemini", lambda *a, **k: ('{"notes":[{"n":1,"note":"Une phrase."}]}', {}))
    assert n and compare.compare_reports("NVDA", "fr")["explained"] is True
    data.CACHE.drop(("diff", "NVDA", "fr"))


# --------------------------------------------------------------------------- 5.1: claim pages, challenges, classes, reminders
CLAIM = {"kind": "return", "symbols": ["NVDA"], "claimed": 5, "months": 36, "region": "TR"}
SUB = {"endpoint": "https://fcm.googleapis.com/fcm/send/abc", "keys": {"p256dh": "x", "auth": "y"}}
OWN = {"X-Owner": "a" * 32}


def test_claim_link_is_stable_counts_and_shows_server_figures(api):
    a = api.post("/api/claim/link", json={**CLAIM, "verdict": "true", "actual": 99}).json()
    b = api.post("/api/claim/link", json=CLAIM).json()
    assert a == b and a["path"] == f"/c/{a['id']}"
    truth = api.post("/api/claim/check", json=CLAIM).json()
    from engine import pages

    row = pages.load(a["id"])
    assert row["hits"] >= 2 and row["result"]["actual"] == truth["actual"] and len(row["result"]["series"]["value"]) <= 140
    for lang in ("tr", "en", "de", "es", "fr", "pt", "ar"):
        r = api.get(f"{a['path']}?l={lang}")
        assert r.status_code == 200 and 'property="og:image"' in r.text and __import__("html").escape(pages.view(row, lang)["verdict"]) in r.text and "{" not in r.text.split("<body>")[1]
        png = api.get(f"{a['path']}.png?l={lang}")
        assert png.headers["content-type"] == "image/png" and png.content[:4] == b"\x89PNG"
    assert 'dir="rtl"' in api.get(f"{a['path']}?l=ar").text
    s = api.get(f"/api/claim/saved/{a['id']}?lang=tr").json()
    assert s["form"]["symbols"] == ["NVDA"] and api.post("/api/claim/check", json={k: v for k, v in s["form"].items() if v is not None}).json()["actual"] == truth["actual"]


@pytest.mark.parametrize("body", [{"kind": "compare", "symbols": ["GC=F", "^GSPC"], "months": 60}, {"kind": "promise", "rate": 10, "freq": "month", "sure": True}, {"kind": "promise", "rate": 900, "freq": "day"}, {"kind": "strategy", "symbols": ["BTC-USD"], "rule": "rsi", "params": {"buy": 30, "sell": 70}}, {"kind": "strategy", "symbols": ["NVDA"], "rule": "dip", "params": {"drop": 15}, "since": 2020}])
def test_every_kind_of_claim_has_a_page_and_a_picture(api, body):
    r = api.post("/api/claim/link", json={**body, "region": "TR"}).json()
    for lang in ("tr", "de", "ar"):
        assert api.get(f"{r['path']}?l={lang}").status_code == 200 and len(api.get(f"{r['path']}.png?l={lang}").content) > 5000


def test_archive_sitemap_and_missing_pages(api):
    cid = api.post("/api/claim/link", json=CLAIM).json()["id"]
    assert f"/c/{cid}" in api.get("/claims?l=de").text and f"/c/{cid}" in api.get("/sitemap.xml").text and "Sitemap: http" in api.get("/robots.txt").text
    assert any(x["id"] == cid for x in api.get("/api/claims?lang=tr").json()["claims"])
    assert api.get("/c/nothere123").status_code == 404 and api.get("/c/..%2f..%2fx").status_code == 404 and api.get("/d/zzzz").status_code == 404 and api.get("/c/nothere123.png").status_code == 404
    evil = api.get("/claims?l=en", headers={"host": 'x"><script>alert(1)</script>'}).text
    assert "<script>" not in evil


def test_page_shows_no_typed_text(api):
    # the link endpoint has no field for the sentence, and symbols are checked against prices
    r = api.post("/api/claim/link", json={**CLAIM, "symbols": ["<b>x</b>"], "text": "Ahmet is a crook"})
    assert r.status_code == 400
    assert "crook" not in api.get(api.post("/api/claim/link", json={**CLAIM, "text": "Ahmet is a crook"}).json()["path"]).text


def test_challenge_hides_the_move_until_played(api, monkeypatch):
    from engine import daily

    monkeypatch.setattr(daily, "parse_day", lambda d: __import__("datetime").date(2026, 12, 26))
    monkeypatch.setattr(daily, "_make", lambda k, d: {"symbol": "NVDA", "start": "2020-01-01", "end": "2020-07-01", "prices": [100.0 + i / 10 for i in range(211)]})
    me = api.post("/api/daily/finish", json={"d": "2026-12-26", "holds": [1] * 12}).json()
    pre = api.get(f"/api/daily/duel/{me['game']}").json()
    assert set(pre) == {"day", "no", "right", "beat"} and pre["beat"] is False
    page = api.get(f"/d/{me['game']}?l=tr").text
    assert "NVDA" not in page and "noindex" in page and str(me["hold_pct"]).replace(".", ",") not in page.split("<body>")[1]
    assert api.get(f"/d/{me['game']}.png?l=tr").content[:4] == b"\x89PNG"
    friend = api.post("/api/daily/finish", json={"d": "2026-12-26", "holds": [0] * 12, "duel": me["game"]}).json()
    assert friend["rival"]["mine_pct"] == me["mine_pct"]
    got = api.get(f"/api/daily/duel/{me['game']}/replies").json()["replies"]
    assert len(got) == 1 and got[0]["mine_pct"] == 0
    assert api.post("/api/daily/finish", json={"d": "2026-12-26", "holds": [0] * 12, "duel": "nope"}).json()["rival"] is None


def test_class_same_charts_first_result_counts_and_privacy(api, monkeypatch):
    from engine import daily

    monkeypatch.setattr(daily, "_make", lambda k, d: {"symbol": "NVDA", "start": "2020-01-01", "end": "2020-07-01", "prices": [100.0 + i * int(k[-1]) / 10 for i in range(211)]})
    c = api.post("/api/class", json={"charts": 2}).json()
    A, B = {"code": c["code"].lower(), "nick": "Ayşe 1", "who": "a" * 32}, {"code": c["code"], "nick": "Ayşe 1", "who": "b" * 32}
    assert api.post("/api/class/join", json=A).json()["done"] == []
    assert api.post("/api/class/join", json=B).json()["code"] == "nick_taken"
    assert api.post("/api/class/join", json={**B, "nick": "<script>"}).json()["code"] == "bad_nick"
    p = api.get(f"/api/class/{c['code']}/play/1").json()
    assert "symbol" not in p and p["of"] == 2 and api.get(f"/api/class/{c['code']}/play/3").status_code == 400
    r = api.post("/api/class/finish", json={**A, "n": 1, "holds": [1] * 12}).json()
    assert r["symbol"] == "NVDA" and r["edge_pct"] < 0
    api.post("/api/class/finish", json={**A, "n": 1, "holds": [0, 1] * 6})
    assert api.post("/api/class/finish", json={**B, "n": 1, "holds": [1] * 12}).status_code == 409
    seen = api.get(f"/api/class/{c['code']}").json()
    assert "table" not in seen and "answers" not in seen and "Ayşe" not in str(seen)
    full = api.get(f"/api/class/{c['code']}", headers={"X-Class-Key": c["key"]}).json()
    assert full["table"][0]["nick"] == "Ayşe 1" and full["table"][0]["edges"]["1"] == r["edge_pct"] and full["summary"]["games"] == 1 and len(full["answers"]) == 2
    assert api.get(f"/api/class/{c['code']}", headers={"X-Class-Key": "wrong"}).status_code == 403 and api.delete(f"/api/class/{c['code']}").status_code == 403
    assert api.delete(f"/api/class/{c['code']}", headers={"X-Class-Key": c["key"]}).json() == {"deleted": True} and api.get(f"/api/class/{c['code']}").status_code == 404


def test_class_is_deleted_after_thirty_days(api):
    import time as _t
    from engine.store import store

    c = api.post("/api/class", json={"charts": 1}).json()
    store().run("UPDATE classes SET created = ? WHERE code = ?", (_t.time() - 31 * 86400, c["code"]))
    assert api.get(f"/api/class/{c['code']}").status_code == 404
    api.post("/api/class", json={"charts": 1})
    assert not store().run("SELECT 1 FROM classes WHERE code = ?", (c["code"],))[0]


def _fresh_reminders():
    from engine import reminders
    from engine.store import store

    store().run("DELETE FROM reminders")
    reminders._touch()
    return reminders, store()


def test_decision_reminder_is_sent_once_and_disappears(api):
    import datetime as dt
    rem, db = _fresh_reminders()
    due = (dt.date.today() + dt.timedelta(days=90)).isoformat()
    assert api.post("/api/reminders", json={"kind": "decision", "ref": "NVDA", "due": due, "lang": "tr"}, headers=OWN).json()["code"] == "no_push"
    assert api.post("/api/reminders", json={"kind": "decision", "ref": "NVDA", "due": "2020-01-01", "push": SUB}, headers=OWN).json()["code"] == "bad_day"
    api.post("/api/reminders", json={"kind": "decision", "ref": "NVDA", "due": due, "lang": "tr", "push": SUB}, headers=OWN)
    sent = []
    send = lambda *a: sent.append(a) or "sent"
    assert rem.check(send)["due"] == 0 and len(api.get("/api/reminders", headers=OWN).json()["reminders"]) == 1
    db.run("UPDATE reminders SET due = 1"); rem._touch()
    rem.check(send); rem.check(send)
    assert len(sent) == 1 and sent[0][1] == "NVDA" and "süresi doldu" in sent[0][2] and sent[0][3] == "/?tab=tab-decisions" and api.get("/api/reminders", headers=OWN).json()["reminders"] == []


def test_failed_reminder_is_retried_and_dead_address_removed(api):
    rem, db = _fresh_reminders()
    row = lambda i, k: db.run("INSERT INTO reminders (id, owner, kind, ref, due, lang, push, state, created) VALUES (?, ?, ?, 'NVDA', 1, 'en', 'p', NULL, 1)", (i, "a" * 32, k))
    row("r1", "decision"); rem._touch(); rem.check(lambda *a: "failed")
    assert db.run("SELECT owner, state FROM reminders WHERE id = 'r1'")[0] == [("a" * 32, "1")]
    row("r2", "daily"); rem._touch(); rem.check(lambda *a: "gone")
    left = [r[0] for r in db.run("SELECT id FROM reminders")[0]]
    assert "r2" not in left or db.run("SELECT due FROM reminders WHERE id='r2'")[0][0][0] > 1


def test_daily_reminder_comes_at_the_local_hour_and_moves_on(api):
    import time as _t
    rem, db = _fresh_reminders()
    for off in (-180, 0, 300):
        r = api.post("/api/reminders", json={"kind": "daily", "hour": 9, "offset": off, "push": SUB}, headers=OWN).json()
        assert 0 < r["due"] - _t.time() <= 86400 and _t.gmtime(r["due"] - off * 60).tm_hour == 9
    assert len(rem.listing("a" * 32)) == 1
    sent = []
    db.run("UPDATE reminders SET due = ?", (_t.time() - 60,)); rem._touch(); rem.check(lambda *a: sent.append(a) or "sent")
    assert len(sent) == 1 and 86400 - 120 < rem.listing("a" * 32)[0]["due"] - _t.time() < 86400
    db.run("UPDATE reminders SET due = ?", (_t.time() - 12 * 3600,)); rem._touch(); rem.check(lambda *a: sent.append(a) or "sent")
    assert len(sent) == 1  # too late in the day


def test_new_annual_report_is_announced_with_the_change(api):
    rem, db = _fresh_reminders()
    assert "id" in api.post("/api/reminders", json={"kind": "filing", "ref": "NVDA", "lang": "tr", "push": SUB}, headers=OWN).json()
    sent = []
    send = lambda *a: sent.append(a) or "sent"
    db.run("UPDATE reminders SET due = 1"); rem._touch(); rem.check(send)
    assert not sent  # same report as before
    db.run("UPDATE reminders SET due = 1, state = 'older'"); rem._touch(); rem.check(send)
    assert len(sent) == 1 and "NVDA" in sent[0][1] and "1 yeni paragraf" in sent[0][2] and sent[0][3].endswith("compare=NVDA")
    db.run("UPDATE reminders SET due = 1"); rem._touch(); rem.check(send)
    assert len(sent) == 1
    assert api.post("/api/reminders", json={"kind": "filing", "ref": "THYAO.IS", "push": SUB}, headers=OWN).status_code == 404


def test_waiting_reminders_do_not_touch_the_database(api):
    rem, db = _fresh_reminders()
    api.post("/api/reminders", json={"kind": "daily", "hour": 9, "push": SUB}, headers=OWN)
    rem.check()
    calls, real = [], db.run
    db.run = lambda *a: calls.append(a) or real(*a)
    try:
        for _ in range(20):
            rem.check()
    finally:
        del db.run
    assert not calls


def test_claims_from_a_screenshot(api, monkeypatch):
    import base64
    from rag_engine import qa_chain

    pic = {"mime": "image/jpeg", "data": base64.b64encode(b"\xff\xd8\xff" + b"0" * 200).decode()}
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    assert api.post("/api/claim/image", json=pic).json()["code"] == "no_model"
    monkeypatch.setenv("GOOGLE_API_KEY", "x")
    seen = {}
    def fake(system, user, schema=None, client=None, image=None):
        seen["image"] = image
        return json.dumps({"claims": ["THYAO 3 yılda 5 kat kazandırdı @borsaguru https://t.me/x +90 532 111 22 33", "THYAO 3 yılda 5 kat kazandırdı", "x", "a" * 900, "100 000 000 TL oldu"]}), {}
    monkeypatch.setattr(qa_chain, "gemini", fake)
    r = api.post("/api/claim/image", json=pic).json()["claims"]
    assert r[0] == "THYAO 3 yılda 5 kat kazandırdı" and r.count(r[0]) == 1 and all(len(x) <= 300 for x in r) and seen["image"][0] == "image/jpeg"
    assert api.post("/api/claim/image", json={**pic, "mime": "image/png"}).json()["code"] == "bad_image"


def test_server_texts_exist_in_every_language():
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    keys = set()
    for f in ("pages", "reminders", "telegram"):
        keys |= {m.split("|")[1] for m in re.findall(r"""["']([^"'|\n]*\|[^"'|\n]*\|[^"'|\n]*)["']""", (root / "engine" / f"{f}.py").read_text(encoding="utf-8"))}
    keys = {k for k in keys if re.search(r"[a-z]{3}", k)}
    assert len(keys) > 50
    for lang in ("es", "fr", "pt", "ar"):
        pack = json.loads((root / "lang" / f"{lang}.json").read_text(encoding="utf-8"))
        missing = [k for k in keys if k not in pack and k not in ("RSI", "Bitcoin", "Ethereum", "Nasdaq")]
        assert not missing, (lang, missing)


# --------------------------------------------------------------------------- 5.2: pay, telegram, counter
@pytest.mark.parametrize("text,ratio,months", [
    ("Maaşım 2 yılda 30.000'den 55.000'e çıktı", 55 / 30, 24), ("Maaşıma %40 zam geldi", 1.4, 12), ("maaşım şu an 45.000 geçen yıl 30.000 idi", 1.5, 12), ("My salary went from $60,000 to $66,000 in 2 years", 1.1, 24), ("I earn 70k now, my salary was 60k 3 years ago", 70 / 60, 36),
    ("My wages were cut 10% last year", 0.9, 12), ("Mein Gehalt ist in 3 Jahren von 3.000 € auf 3.400 € gestiegen", 34 / 30, 36), ("Mi sueldo pasó de 1.500 a 1.700 en 3 años", 17 / 15, 36), ("Mon salaire est passé de 2 000 € à 2 200 € en 2 ans", 1.1, 24), ("Meu salário subiu 8% em 2 anos", 1.08, 24), ("راتبي ارتفع من 5000 إلى 6000 خلال 3 سنوات", 1.2, 36)])
def test_pay_sentences_in_seven_languages(text, ratio, months):
    from engine.claims import read_claim

    r = read_claim(text, "TR")
    assert r["kind"] == "salary" and abs(r["claimed"] - ratio) < 0.002 and r["months"] == months


def test_pay_is_compared_with_official_prices_and_no_amount_is_kept(api):
    r = api.post("/api/claim/check", json={"kind": "salary", "claimed": 1.5, "months": 24, "region": "DE"}).json()
    assert abs(r["real_pct"] - (1.5 / r["prices"] - 1) * 100) < 0.1 and r["verdict"] == "ahead" and r["source"] == "eurostat"
    assert api.post("/api/claim/check", json={"kind": "salary", "claimed": 1.0, "months": 60, "region": "DE"}).json()["verdict"] == "behind"
    assert api.post("/api/claim/check", json={"kind": "salary", "claimed": round(r["prices"], 4), "months": 24, "region": "DE"}).json()["verdict"] == "even"
    assert api.post("/api/claim/check", json={"kind": "salary", "months": 24, "region": "DE"}).json()["code"] == "claim_open"
    p = api.post("/api/claim/link", json={"kind": "salary", "claimed": 1.5, "months": 24, "region": "DE"}).json()["path"]
    for lang in ("tr", "ar", "fr"):
        assert api.get(f"{p}?l={lang}").status_code == 200 and api.get(f"{p}.png?l={lang}").content[:4] == b"\x89PNG"


def test_pay_text_never_reaches_the_language_model(api, monkeypatch):
    from rag_engine import qa_chain

    monkeypatch.setenv("GOOGLE_API_KEY", "x")
    monkeypatch.setattr(qa_chain, "gemini", lambda *a, **k: (_ for _ in ()).throw(AssertionError("sent")))
    assert api.post("/api/claim/read", json={"text": "Maaşım çok düşük kaldı bu yıl", "region": "TR"}).json()["kind"] == "salary"


def _tg(text=None, chat="private", n=[0], **kw):
    n[0] += 1
    m = {"message_id": n[0], "chat": {"id": 1000 + n[0], "type": chat}, "from": {"id": 5, "language_code": "tr"}, **({"text": text} if text is not None else {}), **kw}
    return {"update_id": 9000 + n[0], "message": m}


@pytest.fixture
def bot(api, monkeypatch):
    import server
    from engine import telegram

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:abc")
    monkeypatch.setenv("PUBLIC_URL", "https://example.org")
    monkeypatch.setitem(telegram._me, "name", "InertiaBot")
    sent = []
    send = lambda method, data, files=None: sent.append((method, data, files)) or {"message_id": 1}
    run = lambda u, **k: telegram.handle(u, server._bot_check, send=send, **k)
    return run, sent


def test_bot_answers_a_claim_with_picture_and_link(bot, api):
    run, sent = bot
    assert run(_tg("Arkadaşlar günaydın!\nNVDA 3 yılda 5 kat kazandırdı\nKaçırmayın")) == "answer"
    method, d, files = sent[-1]
    assert method == "sendPhoto" and files["photo"][1][:4] == b"\x89PNG" and "NVDA 3 yılda 5× kazandırdı" in d["caption"] and len(d["caption"]) <= 1024
    url = json.loads(d["reply_markup"])["inline_keyboard"][0][0]["url"]
    assert url.startswith("https://example.org/?tab=tab-claim&f=") and "region=TR" in url
    before = len(api.get("/api/claims?limit=100").json()["claims"])
    run(_tg("Ayda %10 garanti kazanç"))
    assert "Tehlike işareti" in sent[-1][1]["caption"] and "lisansı" in sent[-1][1]["caption"]
    run(_tg("Maaşım 2 yılda 30.000'den 45.000'e çıktı"))
    assert "Maaş" in sent[-1][1]["caption"] and "45.000" not in sent[-1][1]["caption"]
    assert len(api.get("/api/claims?limit=100").json()["claims"]) == before  # nothing is published by asking the bot


def test_bot_in_groups_speaks_only_when_called(bot):
    run, sent = bot
    claim = "NVDA 3 yılda 5 kat kazandırdı"
    assert run(_tg(claim, "supergroup")) == "skip" and not sent
    assert run(_tg("/denetle", "supergroup", reply_to_message={"message_id": 1, "text": claim})) == "answer"
    assert run(_tg("/check@OtherBot", "group", reply_to_message={"message_id": 1, "text": claim})) == "skip"
    assert run(_tg("@InertiaBot doğru mu?", "group", reply_to_message={"message_id": 1, "text": claim})) == "answer"
    assert run(_tg("/başka", "group")) == "skip"


def test_bot_commands_pictures_repeats_and_flood(bot):
    run, sent = bot
    assert run(_tg("/start")) == "start" and "Merhaba" in sent[-1][1]["text"] and "\\n" not in sent[-1][1]["text"]
    u = _tg("/ulke DE")
    assert run(u) == "set" and run(u) == "skip"  # Telegram may deliver twice
    assert run(_tg("Nasılsın bugün?")) == "none"
    u = _tg(photo=[{"file_id": "a", "file_size": 900}])
    assert run(u, read_image=lambda raw: ["selam", "NVDA 3 yılda 5 kat kazandırdı"], fetch=lambda i: b"x") == "answer"
    assert run(_tg("YOKBOYLE.XX 3 yılda 5 kat kazandırdı")) == "nodata"
    got = [run({**_tg("Nasılsın bugün?"), "message": {**_tg("Nasılsın bugün?")["message"], "chat": {"id": 77, "type": "private"}}}) for _ in range(12)]
    assert got[0] == "none" and got[-1] == "skip"
    from engine.i18n import LANGS, T
    from engine import telegram
    assert all("{" not in T(telegram.HELLO, l, a="", b="", c="", r="") for l in LANGS)


def test_webhook_needs_the_secret_and_never_shows_the_token(api, monkeypatch, caplog):
    from engine import telegram

    assert api.post("/api/telegram", json={}).status_code == 403
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:abc")
    assert api.post("/api/telegram", json={}, headers={"X-Telegram-Bot-Api-Secret-Token": "x"}).status_code == 403
    assert api.post("/api/telegram", json={"update_id": 1}, headers={"X-Telegram-Bot-Api-Secret-Token": telegram.secret()}).json() == {"ok": True}
    monkeypatch.setattr(telegram.httpx, "post", lambda *a, **k: (_ for _ in ()).throw(telegram.httpx.ConnectError("https://api.telegram.org/bot123:abc")))
    assert telegram.call("getMe", {}) == {} and "123:abc" not in caplog.text and "123:abc" not in telegram.secret()


def test_counter_keeps_only_known_totals(api, monkeypatch):
    from engine import usage
    from engine.store import store

    store().run("DELETE FROM usage")
    usage._buf.clear()
    api.post("/api/usage", json={"e": ["visit", "open:tab-claim", "open:tab-claim", "ahmet@example.com", "open:<script>"]})
    assert not store().run("SELECT 1 FROM usage")[0]  # waits in memory
    monkeypatch.delenv("STATS_KEY", raising=False)
    assert api.get("/api/usage").json()["code"] == "no_stats_key"
    monkeypatch.setenv("STATS_KEY", "k1")
    assert api.get("/api/usage", headers={"X-Stats-Key": "k2"}).status_code == 403
    r = api.get("/api/usage", headers={"X-Stats-Key": "k1"}).json()["total"]
    assert r == {"open:tab-claim": 2, "visit": 1}
    api.post("/api/usage", json={"e": ["visit"]})
    assert api.get("/api/usage", headers={"X-Stats-Key": "k1"}).json()["total"]["visit"] == 2 and api.get("/stats").status_code == 200


def test_tracked_tip_counts_like_a_purchase(api):
    q = lambda k: api.post("/api/decisions/evaluate", json={"items": [{"id": "a", "symbol": "NVDA", "date": "2025-06-02", "kind": k, "months": 6}], "region": "US"}).json()["rows"][0]["effect_pct"]
    assert q("watch") == q("buy") == -q("pass")


@pytest.mark.parametrize("text,ratio", [
    ("Maaşım geçen yıl 40 bindi şimdi 60 bin", 1.5), ("Maaşım 40 binden 60 bine çıktı 2 yılda", 1.5), ("Maaşım 40'tan 60 bine çıktı", 1.5),
    ("Geçen yıl 40 bin alıyordum, şimdi 60 bin", 1.5), ("2 zam aldım, maaşım 40 binden 60 bine çıktı", 1.5), ("My salary went from 2000 to 2200 in 2 years", 1.1),
    ("I used to earn 50k 3 years ago, now 60k", 1.2), ("Antes ganaba 1500 euros, ahora 1800", 1.2), ("Maaşım 2023'te 20 bindi şimdi 45 bin", 2.25)])
def test_pay_amounts_are_read_as_people_write_them(text, ratio):
    from engine.claims import read_claim
    r = read_claim(text, "TR")
    assert r["kind"] == "salary" and abs(r["claimed"] - ratio) < 0.001


def test_misread_pay_amounts_leave_the_form_empty():
    from engine.claims import read_claim
    r = read_claim("Maaşım geçen yıl 40 liraydı şimdi 60000", "TR")
    assert r["claimed"] is None and r["before"] is None


def _quotes(monkeypatch, table):
    class T(yf.Ticker):
        def get_history_metadata(self):
            return table[self.s]
    monkeypatch.setattr(yf, "Ticker", T)


def test_ticker_uses_the_last_price_when_the_daily_close_is_empty(api, monkeypatch):
    # What Yahoo really sent on Saturday 26 December 2026.
    _quotes(monkeypatch, {"EURTRY=X": {"regularMarketPrice": 55.2169, "regularMarketTime": 1798237544, "regularMarketChangePercent": -0.0682},
                          "TRY=X": {"regularMarketPrice": 51.6098, "regularMarketTime": 1798259478, "regularMarketChangePercent": 0.0014}})
    m = {x["symbol"]: x for x in api.get("/api/markets/live?region=TR&refresh=true").json()["markets"]}
    assert m["EURTRY=X"]["price"] == 55.22 and m["EURTRY=X"]["date"] == "2026-12-25" and m["EURTRY=X"]["change_pct"] == -0.07
    assert m["TRY=X"]["price"] == 51.61 and m["TRY=X"]["date"] == "2026-12-25"  # a Saturday tick is Friday's price
    assert "^GSPC" in m  # no quote: the daily close still fills in


def test_trading_day():
    f = lambda t, c="fx": data.trading_day(pd.Timestamp(t, tz="UTC"), c)
    assert f("2026-12-26 04:31") == f("2026-12-27 20:00") == "2026-12-25" and f("2026-12-27 22:00") == "2026-12-27" and f("2026-12-28 09:00") == "2026-12-28"
    assert f("2026-12-26 04:31", "crypto") == "2026-12-26" and f("2026-12-27 10:00", "index") == "2026-12-27"
