"""Deterministic stand-in for yfinance used by the tests (no network)."""
import datetime as dt, zlib
import numpy as np, pandas as pd
END = pd.Timestamp('2026-12-21')
DAYS = {'5d':7,'1mo':31,'3mo':92,'6mo':183,'1y':365,'2y':730,'3y':1096,'5y':1826,'10y':3652,'max':5000}
SPEC = {  # last price, annual drift, annual vol
 'TRY=X':(44.1,.30,.08),'EUR=X':(.86,-.02,.07),'GBP=X':(.75,-.01,.07),'JPY=X':(152.,.03,.09),'INR=X':(89.,.03,.04),'BRL=X':(5.4,.03,.14),'EURTRY=X':(51.2,.33,.09),
 'SPY':(690.,.14,.15),'^GSPC':(6900.,.14,.15),'XU100.IS':(11300.,.35,.27),'THYAO.IS':(310.,.40,.38),'NVDA':(185.,.45,.42),'GLD':(395.,.22,.15),'GC=F':(4300.,.22,.15),'CL=F':(60.,-.03,.32),'BTC-USD':(91000.,.35,.55),'^VIX':(16.4,0.,.9),
 'VOD.L':(95.,.02,.22),'SAP.DE':(210.,.18,.25),'7203.T':(3300.,.12,.24),'AAPL':(275.,.2,.27),'MSFT':(480.,.18,.24),'^GDAXI':(24300.,.13,.15),'YOUNG':(50.,.3,.4)}
CALLS = []
FAIL = False
def _series(t, period):
    if t not in SPEC: return None
    last, mu, sig = SPEC[t]; allday = t.endswith('-USD')
    full = pd.date_range(END - pd.Timedelta(days=5000), END, freq='D' if allday else 'B')
    ppy = 365 if allday else 261
    r = np.random.default_rng(zlib.crc32(t.encode())); z = r.standard_normal(len(full)); z -= z.mean()
    lp = np.cumsum((mu - sig**2/2)/ppy + sig*z/np.sqrt(ppy)); s = pd.Series(last*np.exp(lp-lp[-1]), full)
    if t == 'YOUNG': s = s[s.index > END - pd.Timedelta(days=200)]
    if t.endswith('.IS'): s = s[~((s.index.month==4)&(s.index.day==23))]
    return s[s.index > END - pd.Timedelta(days=DAYS[period])]
def download(tickers, period='1y', auto_adjust=True, progress=False, threads=True, **k):
    CALLS.append((tuple(tickers) if not isinstance(tickers,str) else (tickers,), period))
    if FAIL: return pd.DataFrame()
    ts = [tickers] if isinstance(tickers,str) else list(tickers)
    d = {t: _series(t, period) for t in ts}; ok = {k:v for k,v in d.items() if v is not None}
    if not ok: return pd.DataFrame()
    df = pd.DataFrame(ok).reindex(columns=sorted(ts)); df.columns = pd.MultiIndex.from_product([['Close'], df.columns], names=['Price','Ticker']); return df
class Ticker:
    def __init__(self, s): self.s = s; self.fast_info = {'currency': 'GBp' if s.endswith('.L') else 'USD'}
class Search:
    def __init__(self, q, **k): self.quotes = [{'symbol':'THYAO.IS','shortname':'TURK HAVA YOLLARI','exchDisp':'Istanbul','quoteType':'EQUITY'},{'symbol':'SAP.DE','longname':'SAP SE','exchDisp':'XETRA','quoteType':'EQUITY'}]
