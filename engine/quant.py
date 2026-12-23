"""Portfolio mathematics. Pure functions on price frames; no network access."""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import minimize
from scipy.spatial.distance import squareform

from .data import DataError, periods_per_year, years_between


# --------------------------------------------------------------------------- indicators
def rsi(s: pd.Series, window: int = 14) -> pd.Series:
    """Wilder RSI. Undefined until `window` changes exist; 100 when there was no loss."""
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    total = up + dn
    return (100 * up / total.where(total > 0)).where(total.isna() | (total > 0), 50.0)


def macd_hist(s: pd.Series) -> pd.Series:
    line = s.ewm(span=12, adjust=False).mean() - s.ewm(span=26, adjust=False).mean()
    return line - line.ewm(span=9, adjust=False).mean()


# --------------------------------------------------------------------------- covariance & allocation
def ledoit_wolf(x: np.ndarray) -> tuple[np.ndarray, float]:
    """Ledoit-Wolf (2004) shrinkage towards a scaled identity. Returns (cov, intensity)."""
    t, n = x.shape
    x = x - x.mean(axis=0)
    s = x.T @ x / t
    mu = np.trace(s) / n
    delta = np.sum((s - mu * np.eye(n)) ** 2)
    if delta <= 1e-18:
        return s, 0.0
    beta = (np.sum(np.sum(x**2, axis=1) ** 2) / t - np.sum(s**2)) / t
    k = float(np.clip(beta / delta, 0, 1))
    return (1 - k) * s + k * mu * np.eye(n), k


def hrp_weights(cov: np.ndarray, corr: np.ndarray) -> np.ndarray:
    """Hierarchical Risk Parity (López de Prado 2016) with Ward linkage."""
    n = len(cov)
    dist = np.sqrt(np.maximum(0, 0.5 * (1 - np.clip(corr, -1, 1))))
    np.fill_diagonal(dist, 0)
    order = list(leaves_list(linkage(squareform(dist, checks=False), "ward")))

    def cvar(idx):
        sub = cov[np.ix_(idx, idx)]
        iv = 1 / np.maximum(np.diag(sub), 1e-14)
        iv /= iv.sum()
        return iv @ sub @ iv

    w, stack = np.ones(n), [order]
    while stack:
        c = stack.pop()
        if len(c) < 2:
            continue
        a, b = c[: len(c) // 2], c[len(c) // 2 :]
        va, vb = cvar(a), cvar(b)
        alpha = 1 - va / max(va + vb, 1e-14)
        w[a] *= alpha
        w[b] *= 1 - alpha
        stack += [a, b]
    return w / w.sum()


def _solve(fun, jac, n, lo, hi, x0, extra=()):
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(n)}, *extra]
    r = minimize(fun, x0, jac=jac, method="SLSQP", bounds=[(lo, hi)] * n, constraints=cons, options={"maxiter": 200, "ftol": 1e-10})
    w = np.clip(r.x, lo, hi)
    return w / w.sum(), r.success


def min_variance(cov, lo=0.0, hi=1.0, target=None, mu=None, x0=None):
    n = len(cov)
    scale = 1 / max(np.trace(cov) / n, 1e-12)
    extra = () if target is None else ({"type": "ineq", "fun": lambda w: w @ mu - target, "jac": lambda w: mu},)
    return _solve(lambda w: scale * (w @ cov @ w), lambda w: 2 * scale * cov @ w, n, lo, hi, np.full(n, 1 / n) if x0 is None else x0, extra)


def max_sharpe(mu, cov, rf, lo=0.0, hi=1.0):
    n = len(mu)
    ex = mu - rf

    def neg(w):
        return -(w @ ex) / math.sqrt(w @ cov @ w)

    def grad(w):
        v = math.sqrt(w @ cov @ w)
        return -(ex / v - (w @ ex) * (cov @ w) / v**3)

    starts = [np.full(n, 1 / n)]
    best = np.full(n, lo)
    room = 1 - lo * n
    for i in np.argsort(-ex / np.sqrt(np.diag(cov))):  # greedy corner that respects the limits
        add = min(hi - lo, room)
        best[i] += add
        room -= add
        if room <= 1e-12:
            break
    starts.append(best)
    sols = [_solve(neg, grad, n, lo, hi, s)[0] for s in starts]
    return min(sols, key=neg)


def optimise(px: pd.DataFrame, rf_pct: float, method: str, sims: int, lo: float, hi: float, resamples: int = 60) -> dict:
    names = list(px.columns)
    n = len(names)
    if n < 2:
        raise DataError("need_two", "At least two symbols with data are required.", 400)
    if lo * n > 1 + 1e-9 or hi * n < 1 - 1e-9:
        raise DataError("bad_limits", "The weight limits cannot add up to 100%.", 400)
    # Simple returns: a portfolio's return is the weighted sum of simple (not log) returns.
    r = px.pct_change().dropna()
    x, ppy, rf = r.to_numpy(), periods_per_year(px.index), rf_pct / 100
    mu = x.mean(axis=0) * ppy
    shrink = None
    if method == "ledoit_wolf":
        c, shrink = ledoit_wolf(x)
        cov = c * ppy
    else:
        cov = np.cov(x, rowvar=False) * ppy
    corr = np.nan_to_num(np.corrcoef(x, rowvar=False))

    def pack(w):
        ret, vol = float(w @ mu), float(math.sqrt(max(w @ cov @ w, 1e-14)))
        return {"return_pct": round(ret * 100, 2), "vol_pct": round(vol * 100, 2), "sharpe": round((ret - rf) / vol, 3), "weights": {t: round(float(v) * 100, 2) for t, v in zip(names, w)}}

    ws, (wv, _) = max_sharpe(mu, cov, rf, lo, hi), min_variance(cov, lo, hi)
    frontier, prev = [], wv
    top = min_variance(cov, lo, hi, target=None)[0] @ mu
    order, cap, room = np.argsort(-mu), np.full(n, lo), 1 - lo * n
    for i in order:
        add = min(hi - lo, room)
        cap[i] += add
        room -= add
        if room <= 1e-12:
            break
    for target in np.linspace(top, cap @ mu, 24):
        w, ok = min_variance(cov, lo, hi, target=target, mu=mu, x0=prev)
        if ok:
            prev = w
            frontier.append({"x": round(math.sqrt(w @ cov @ w) * 100, 2), "y": round(float(w @ mu) * 100, 2)})
    rng = np.random.default_rng(42)
    W = rng.dirichlet(np.ones(n), size=int(np.clip(sims, 200, 4000)))
    if lo > 0 or hi < 1:
        W = W[(W >= lo).all(axis=1) & (W <= hi).all(axis=1)]
    vol = np.sqrt(np.einsum("ij,jk,ik->i", W, cov, W)) if len(W) else np.array([])
    scatter = [{"x": round(float(a) * 100, 2), "y": round(float(b) * 100, 2)} for a, b in list(zip(vol, W @ mu))[:600]] if len(W) else []

    # How much would the answer move if history had unfolded slightly differently?
    stab = None
    if resamples and len(x) >= 120:
        block, T, sols = 20, len(x), []
        for _ in range(resamples):
            idx = (rng.integers(0, T, size=T // block + 1)[:, None] + np.arange(block)).ravel()[:T] % T
            z = x[idx]
            c = ledoit_wolf(z)[0] if method == "ledoit_wolf" else np.cov(z, rowvar=False)
            sols.append(max_sharpe(z.mean(axis=0) * ppy, c * ppy, rf, lo, hi))
        q = np.percentile(np.array(sols), [10, 50, 90], axis=0) * 100
        stab = {t: [round(float(q[k][i]), 1) for k in range(3)] for i, t in enumerate(names)}
    out = {"tickers": names, "method": method, "shrinkage": None if shrink is None else round(shrink, 3), "periods_per_year": round(ppy, 1), "observations": len(x),
           "max_sharpe": pack(ws), "min_vol": pack(wv), "equal": pack(np.full(n, 1 / n)), "frontier": frontier, "scatter": scatter, "stability": stab,
           "correlation": [[round(float(v), 3) for v in row] for row in np.atleast_2d(corr)]}
    if method == "hrp":
        out["hrp"] = pack(hrp_weights(cov, corr))
    return out


# --------------------------------------------------------------------------- backtest
def performance(value: pd.Series, rf_pct: float) -> dict:
    r = value.pct_change().dropna()
    ppy, rf = periods_per_year(value.index), rf_pct / 100
    ex = r.mean() * ppy - rf
    vol = r.std() * math.sqrt(ppy)
    down = math.sqrt((np.minimum(r - rf / ppy, 0) ** 2).mean() * ppy)
    dd = value / value.cummax() - 1
    return {"final_value": round(float(value.iloc[-1]), 2), "cagr": round(((value.iloc[-1] / value.iloc[0]) ** (1 / years_between(value.index)) - 1) * 100, 2),
            "vol": round(vol * 100, 2), "sharpe": round(float(ex / vol), 2) if vol > 0 else 0.0, "sortino": round(float(ex / down), 2) if down > 0 else 0.0,
            "var_95": round(float(np.percentile(r, 5)) * 100, 2), "max_dd": round(float(dd.min()) * 100, 2)}


def backtest(px: pd.DataFrame, weights: dict[str, float], bench: Optional[str], capital: float, rebalance: str, cost_bps: float, rf_pct: float) -> dict:
    names = [t for t in weights if t in px.columns]
    w = np.array([weights[t] for t in names], dtype=float)
    if not names or w.sum() <= 0 or (w < 0).any():
        raise DataError("bad_weights", "Weights must be positive and refer to symbols with data.", 400)
    w = w / w.sum()
    p = px[names].to_numpy()
    r = p[1:] / p[:-1] - 1
    idx = px.index
    key = {"monthly": lambda d: (d.year, d.month), "quarterly": lambda d: (d.year, (d.month - 1) // 3), "yearly": lambda d: d.year, "none": lambda d: 0}[rebalance]
    fee = cost_bps / 1e4
    val, cur, traded, paid = [capital * (1 - fee)], w.copy(), 0.0, capital * fee
    for i in range(len(r)):
        if i and key(idx[i + 1]) != key(idx[i]):  # trade at the first close of the new period's eve
            turn = float(np.abs(w - cur).sum())
            c = val[-1] * turn * fee
            val[-1] -= c
            paid += c
            traded += turn
            cur = w.copy()
        g = float(cur @ r[i])
        val.append(val[-1] * (1 + g))
        cur = cur * (1 + r[i])
        cur /= cur.sum()
    v = pd.Series(val, idx)
    dd = (v / v.cummax() - 1) * 100
    m = performance(v, rf_pct)
    yrs = years_between(idx)
    m.update({"annual_turnover": round(traded / yrs * 100, 1), "cost_paid": round(paid, 2)})
    out = {"metrics": m, "series": {"dates": [d.strftime("%Y-%m-%d") for d in idx], "portfolio": [round(float(x), 2) for x in v], "drawdown": [round(float(x), 3) for x in dd]}}
    if bench and bench in px.columns:
        b = px[bench] / px[bench].iloc[0] * capital
        q = performance(b, rf_pct)
        m.update({"bench_final_value": q["final_value"], "bench_cagr": q["cagr"], "bench_max_dd": q["max_dd"], "bench_sharpe": q["sharpe"]})
        out["series"]["benchmark"] = [round(float(x), 2) for x in b]
    return out


# --------------------------------------------------------------------------- reality lens
def lens(px: pd.DataFrame, weights: dict[str, float], alternatives: dict[str, str], level: Optional[pd.Series], first: float, monthly: float) -> dict:
    """What a saver really ended up with.

    px is already in the home currency. Money goes in at the first close of each month.
    Every amount is also expressed in today's purchasing power, contribution by contribution.
    """
    names = [t for t in weights if t in px.columns]
    w = np.array([weights[t] for t in names], dtype=float)
    if not names or w.sum() <= 0 or (w < 0).any():
        raise DataError("bad_weights", "Weights must be positive and refer to symbols with data.", 400)
    w /= w.sum()
    if first + monthly <= 0:
        raise DataError("bad_amount", "Enter an amount above zero.", 400)
    idx = px.index
    flows = pd.Series(0.0, idx)
    flows.iloc[0] = first
    if monthly:
        starts = pd.Series(idx, idx).groupby([idx.year, idx.month]).first()
        flows.loc[list(starts)[0 if first == 0 else 1 :]] += monthly

    def grow(series: pd.Series) -> pd.Series:
        return (flows / series).cumsum() * series

    basket = sum(share * grow(px[t]) for share, t in zip(w, names))  # buy and hold, no rebalancing
    paid = flows.cumsum()
    lv = level if level is not None else pd.Series(1.0, idx)
    to_today = lv.iloc[-1] / lv
    paid_real = (flows * to_today).cumsum()  # contributions in today's money
    real_now = basket * to_today
    keep_up = (flows / lv).cumsum() * lv  # balance that would only have matched inflation
    end, put, put_real = float(basket.iloc[-1]), float(paid.iloc[-1]), float(paid_real.iloc[-1])
    alts = {k: round(float(grow(px[s]).iloc[-1]), 2) for k, s in alternatives.items() if s in px.columns}
    step = max(1, len(idx) // 260)
    keep = list(range(0, len(idx) - 1, step)) + [len(idx) - 1]
    pick = lambda s: [round(float(s.iloc[i]), 2) for i in keep]
    return {
        "paid": round(put, 2), "value": round(end, 2), "nominal_gain_pct": round((end / put - 1) * 100, 2),
        "paid_today_money": round(put_real, 2) if level is not None else None, "real_gain_pct": round((end / put_real - 1) * 100, 2) if level is not None else None,
        "break_even": round(float(keep_up.iloc[-1]), 2) if level is not None else None, "worst_real_dd_pct": round(float((real_now / real_now.cummax() - 1).min()) * 100, 2) if not monthly else None,
        "inflation_total_pct": round((float(lv.iloc[-1]) - 1) * 100, 1) if level is not None else None, "alternatives": alts,
        "series": {"dates": [idx[i].strftime("%Y-%m-%d") for i in keep], "value": pick(basket), "paid": pick(paid), "break_even": pick(keep_up) if level is not None else None},
    }


# --------------------------------------------------------------------------- screener & rule bot
def screen_row(sym: str, s: pd.Series) -> Optional[dict]:
    s = s.dropna()
    if len(s) < 40:
        return None
    r, h = rsi(s), macd_hist(s)
    last, ret20 = float(s.iloc[-1]), float(s.iloc[-1] / s.iloc[-21] - 1) * 100
    rv, mh = float(r.iloc[-1]), float(h.iloc[-1])
    ppy = periods_per_year(s.index)
    sig = "oversold_turning" if rv < 38 and mh > 0 else "dip_in_uptrend" if rv < 48 and ret20 > 0 else "overbought" if rv > 72 else "neutral"
    return {"ticker": sym, "price": round(last, 4 if last < 20 else 2), "change_1d": round((last / float(s.iloc[-2]) - 1) * 100, 2), "ret_20d": round(ret20, 2), "rsi": round(rv, 1),
            "macd_hist": round(mh / last * 100, 3), "volatility": round(float(s.pct_change().std() * math.sqrt(ppy) * 100), 1), "from_high": round((last / float(s.max()) - 1) * 100, 1), "signal": sig}


def rule_bot(s: pd.Series, cash0: float, buy: float, sell: float, cost_bps: float) -> dict:
    """RSI entry, RSI or 6%-below-EMA20 exit. A signal at one close is executed at the next."""
    r, e, fee = rsi(s), s.ewm(span=20, adjust=False).mean(), cost_bps / 1e4
    cash, sh, pend, eq, trades = cash0, 0.0, None, [], []
    for i, (d, p) in enumerate(s.items()):
        if pend == "BUY" and not sh:
            sh, val = cash * (1 - fee) / p, cash
            cash = 0.0
            trades.append({"date": d.strftime("%Y-%m-%d"), "side": "BUY", "price": round(p, 4), "rsi": round(float(r.iloc[i - 1]), 1), "value": round(val, 2)})
        elif pend == "SELL" and sh:
            cash, sh = sh * p * (1 - fee), 0.0
            trades.append({"date": d.strftime("%Y-%m-%d"), "side": "SELL", "price": round(p, 4), "rsi": round(float(r.iloc[i - 1]), 1), "value": round(cash, 2)})
        pend = None
        if not np.isnan(r.iloc[i]):
            if not sh and r.iloc[i] < buy:
                pend = "BUY"
            elif sh and (r.iloc[i] > sell or p < e.iloc[i] * 0.94):
                pend = "SELL"
        eq.append(round(cash + sh * p, 2))
    bh = float(s.iloc[-1] / s.iloc[0] - 1) * 100
    return {"initial_cash": cash0, "final_equity": eq[-1], "bot_return_pct": round((eq[-1] / cash0 - 1) * 100, 2), "buy_hold_pct": round(bh, 2), "trade_count": len(trades),
            "dates": [d.strftime("%Y-%m-%d") for d in s.index], "equity": eq, "trades": trades[-50:][::-1]}
