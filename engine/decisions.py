"""Decision Report Card: compares each decision with having done nothing. Nothing is stored here."""
from __future__ import annotations

import pandas as pd

from .data import REGIONS, DataError, aligned_prices, clean_symbols


def evaluate(items: list[dict], region: str, base: str) -> dict:
    today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    first = min(pd.Timestamp(i["date"]) for i in items)
    age = (today - first).days
    period = next((p for p, n in (("6mo", 170), ("1y", 350), ("2y", 715), ("5y", 1810), ("10y", 3630)) if age < n), "max")
    index = REGIONS[region][2]
    rows, missing, waiting = [], [], []
    for sym in dict.fromkeys(i["symbol"] for i in items):
        try:
            px, _ = aligned_prices(list(dict.fromkeys(clean_symbols([sym, index]))), period, base, 5)
        except DataError:
            px = None
        for i in (x for x in items if x["symbol"] == sym):
            s = px[sym] if px is not None and sym in px.columns else None
            d = pd.Timestamp(i["date"])
            if s is None or s.index[0] > d + pd.Timedelta(days=10) or s.index[-1] < d:
                # Entered on a holiday or before the close: the price is on its way, not missing.
                (waiting if s is not None and s.index[-1] < d and (pd.Timestamp.now().normalize() - d).days <= 10 else missing).append(i["id"])
                continue
            a = min(s.index.searchsorted(d), len(s) - 1)
            due = s.index[a] + pd.DateOffset(months=i["months"])
            z = min(s.index.searchsorted(due, side="right") - 1, len(s) - 1)
            move = float(s.iloc[z] / s.iloc[a] - 1) * 100
            mk = px[index] if index in px.columns else None
            sign = 1 if i["kind"] in ("buy", "watch") else -1
            part = s.iloc[a : z + 1]
            rows.append({"id": i["id"], "start": s.index[a].strftime("%Y-%m-%d"), "until": s.index[z].strftime("%Y-%m-%d"), "due": due.strftime("%Y-%m-%d"), "ripe": bool(s.index[-1] >= due), "days": int((s.index[z] - s.index[a]).days),
                         "price": float(f"{s.iloc[a]:.8g}"), "price_end": float(f"{s.iloc[z]:.8g}"), "move_pct": round(move, 2), "effect_pct": round(sign * move, 2),
                         "index_pct": None if mk is None else round(float(mk.iloc[z] / mk.iloc[a] - 1) * 100, 2), "low_pct": round(float(part.min() / part.iloc[0] - 1) * 100, 2), "high_pct": round(float(part.max() / part.iloc[0] - 1) * 100, 2)})
    return {"currency": base, "index": index, "rows": rows, "missing": missing, "waiting": waiting}
