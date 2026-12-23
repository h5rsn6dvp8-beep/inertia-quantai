import html
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from rag_engine.sec_fetcher import fetch_latest_10k
from rag_engine.parser_chunker import index_filing, load_index
from rag_engine.qa_chain import MODELS, ask_sec_filing

# ==============================================================================
# 1. PAGE CONFIG & INSTITUTIONAL DARK TERMINAL CSS / HTML INJECTION
# ==============================================================================
st.set_page_config(
    page_title="INERTIA QUANT // Institutional Research Terminal",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

CUSTOM_TERMINAL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

:root {
    --bg-primary: #06090F;
    --bg-secondary: #0D131F;
    --bg-card: rgba(17, 25, 40, 0.78);
    --border-subtle: rgba(56, 189, 248, 0.16);
    --border-glow: rgba(0, 230, 118, 0.35);
    --text-primary: #F1F5F9;
    --text-secondary: #94A3B8;
    --accent-green: #00E676;
    --accent-cyan: #00B0FF;
    --accent-red: #FF5252;
    --accent-amber: #FFB300;
}

/* Global Background & Typography */
.stApp {
    background: radial-gradient(circle at 15% 10%, #0E1726 0%, #06090F 55%, #04060A 100%);
    color: var(--text-primary);
    font-family: 'Inter', sans-serif;
}

/* Hide Default Streamlit Chrome */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {background: transparent !important;}

/* Sidebar Styling */
[data-testid="stSidebar"] {
    background-color: #080C14 !important;
    border-right: 1px solid var(--border-subtle);
}

/* Custom Terminal Header Banner */
.iq-header {
    background: linear-gradient(90deg, rgba(13, 19, 31, 0.95) 0%, rgba(16, 28, 48, 0.9) 100%);
    border: 1px solid var(--border-subtle);
    border-left: 4px solid var(--accent-green);
    border-radius: 10px;
    padding: 18px 24px;
    margin-bottom: 20px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.45);
}

.iq-brand-title {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.55rem;
    font-weight: 700;
    letter-spacing: 1.5px;
    color: #FFFFFF;
    margin: 0;
}

.iq-brand-title span {
    color: var(--accent-green);
}

.iq-brand-sub {
    font-size: 0.82rem;
    color: var(--text-secondary);
    margin-top: 4px;
    letter-spacing: 0.4px;
}

.iq-status-pill {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    background: rgba(0, 230, 118, 0.1);
    color: var(--accent-green);
    border: 1px solid rgba(0, 230, 118, 0.35);
    padding: 6px 14px;
    border-radius: 20px;
    display: inline-flex;
    align-items: center;
    gap: 8px;
}

.pulse-dot {
    width: 8px;
    height: 8px;
    background-color: var(--accent-green);
    border-radius: 50%;
    box-shadow: 0 0 8px var(--accent-green);
}

/* Glassmorphism KPI Cards */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
    margin-bottom: 18px;
}

.kpi-card {
    background: var(--bg-card);
    backdrop-filter: blur(12px);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    padding: 14px 16px;
    transition: transform 0.2s ease, border-color 0.2s ease;
}

.kpi-card:hover {
    border-color: var(--accent-cyan);
    transform: translateY(-2px);
}

.kpi-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    text-transform: uppercase;
    color: var(--text-secondary);
    letter-spacing: 0.8px;
    margin-bottom: 6px;
}

.kpi-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.35rem;
    font-weight: 700;
    color: #FFFFFF;
}

.kpi-delta-pos {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    color: var(--accent-green);
    margin-top: 4px;
}

.kpi-delta-neg {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    color: var(--accent-red);
    margin-top: 4px;
}

/* Section Headers */
.section-header {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.92rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 1px;
    color: var(--accent-cyan);
    border-bottom: 1px solid var(--border-subtle);
    padding-bottom: 8px;
    margin-bottom: 14px;
}

/* AI Output Box */
.ai-response-box {
    background: rgba(13, 19, 31, 0.9);
    border: 1px solid rgba(0, 176, 255, 0.28);
    border-radius: 10px;
    padding: 20px;
    line-height: 1.65;
    font-size: 0.94rem;
    color: #E2E8F0;
    box-shadow: 0 4px 24px rgba(0, 0, 0, 0.35);
}

/* Telemetry Strip */
.telemetry-bar {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    background: rgba(6, 9, 15, 0.95);
    border: 1px solid var(--border-subtle);
    border-radius: 8px;
    padding: 10px 14px;
    margin-top: 12px;
    color: var(--text-secondary);
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
}

.telemetry-bar b {
    color: var(--accent-green);
}

/* Citation Card */
.citation-card {
    background: rgba(15, 23, 42, 0.85);
    border-left: 3px solid var(--accent-amber);
    border-top: 1px solid rgba(255, 255, 255, 0.06);
    border-right: 1px solid rgba(255, 255, 255, 0.06);
    border-bottom: 1px solid rgba(255, 255, 255, 0.06);
    border-radius: 6px;
    padding: 12px 14px;
    margin-bottom: 10px;
    font-size: 0.83rem;
}

.citation-meta {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    color: var(--accent-amber);
    margin-bottom: 6px;
}

/* Primary Button Override */
.stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #00C853 0%, #00B0FF 100%) !important;
    color: #04060A !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.55rem 1.2rem !important;
    transition: opacity 0.2s ease !important;
}

.stButton > button[kind="primary"]:hover {
    opacity: 0.9 !important;
}
</style>
"""

st.markdown(CUSTOM_TERMINAL_CSS, unsafe_allow_html=True)

# ==============================================================================
# 2. QUANTITATIVE DATA ENGINE (YFINANCE)
# ==============================================================================
@st.cache_data(ttl=900)
def load_quant_metrics(ticker: str, period: str = "1y"):
    stock = yf.Ticker(ticker)
    hist = stock.history(period=period)
    info = stock.info
    
    if hist.empty:
        return None, None, None
        
    returns = hist["Close"].pct_change().dropna()
    last_price = float(hist["Close"].iloc[-1])
    prev_close = float(hist["Close"].iloc[-2]) if len(hist) > 1 else last_price
    daily_chg = ((last_price / prev_close) - 1) * 100
    period_return = ((last_price / float(hist["Close"].iloc[0])) - 1) * 100
    
    # Annualized Volatility & Sharpe Ratio (Assuming 4.25% Risk-Free Rate)
    ann_vol = float(returns.std() * np.sqrt(252) * 100)
    ann_ret = float(returns.mean() * 252 * 100)
    sharpe = (ann_ret - 4.25) / ann_vol if ann_vol > 0 else 0.0
    
    # Maximum Drawdown
    rolling_max = hist["Close"].cummax()
    drawdown = (hist["Close"] - rolling_max) / rolling_max
    max_dd = float(drawdown.min() * 100)
    
    metrics = {
        "name": info.get("longName", ticker),
        "sector": info.get("sector", "Technology"),
        "last_price": last_price,
        "daily_chg": daily_chg,
        "period_return": period_return,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "market_cap": info.get("marketCap", 0),
        "pe_ratio": info.get("trailingPE", None),
        "forward_pe": info.get("forwardPE", None),
        "gross_margin": info.get("grossMargins", None)
    }
    return hist, drawdown * 100, metrics

def format_large_num(num):
    if not num:
        return "N/A"
    if num >= 1e12:
        return f"${num/1e12:.2f}T"
    if num >= 1e9:
        return f"${num/1e9:.2f}B"
    return f"${num:,.0f}"

# ==============================================================================
# 3. TOP TERMINAL BANNER
# ==============================================================================
st.markdown("""
<div class="iq-header">
    <div>
        <div class="iq-brand-title">INERTIA <span>QUANT</span> // v2.0 TERMINAL</div>
        <div class="iq-brand-sub">INSTITUTIONAL MARKET ANALYTICS &amp; GROUNDED SEC 10-K INTELLIGENCE ENGINE</div>
    </div>
    <div class="iq-status-pill">
        <span class="pulse-dot"></span>
        <span>SEC EDGAR + YFINANCE LIVE // QUOTES AND FIGURES CHECKED</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ==============================================================================
# 4. SIDEBAR CONTROLS & GOVERNANCE TELEMETRY
# ==============================================================================
with st.sidebar:
    st.markdown('<div class="section-header">01 // UNIVERSE SELECTION</div>', unsafe_allow_html=True)
    ticker = st.selectbox(
        "Target Equity (US Large Cap)",
        ["NVDA", "AAPL", "MSFT", "GOOGL", "AMZN", "META", "TSLA"],
        index=0
    )
    period = st.select_slider(
        "Quantitative Lookback Horizon",
        options=["3mo", "6mo", "1y", "2y", "5y"],
        value="1y"
    )
    
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">02 // SEC EDGAR INGESTION</div>', unsafe_allow_html=True)
    
    indexed = load_index(ticker)
    if indexed:
        st.success(f"Indexed: {indexed.meta['form_type']} filed {indexed.meta['filing_date']}")
    else:
        st.warning(f"No report indexed for {ticker} yet.")

    if st.button(f"Fetch & Index Latest {ticker} Report", use_container_width=True):
        with st.spinner(f"Downloading the latest annual report of {ticker} from SEC EDGAR..."):
            index_filing(fetch_latest_10k(ticker))
        st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">03 // RISK & COST GOVERNANCE</div>', unsafe_allow_html=True)
    
    # Load benchmark report if exists
    bench_path = Path(__file__).parent / "data" / "benchmark_report.json"
    acc_display = "Not measured yet"
    if bench_path.exists():
        summ = json.loads(bench_path.read_text(encoding="utf-8"))["summary"]
        acc_display = f"{summ['accuracy_percent']}% (unsupported claims: {summ['hallucination_rate_percent']}%)"

    st.markdown(f"""
    <div style="font-family: 'JetBrains Mono', monospace; font-size: 0.76rem; color: #94A3B8; line-height: 1.6; background: rgba(15,23,42,0.7); padding: 12px; border-radius: 8px; border: 1px solid rgba(56,189,248,0.15);">
        <div><b style="color:#F1F5F9;">LLM Engine:</b> {html.escape(MODELS[0])}</div>
        <div><b style="color:#F1F5F9;">Search:</b> BM25 + query translation</div>
        <div><b style="color:#F1F5F9;">Storage:</b> data/ or DATABASE_URL</div>
        <div><b style="color:#F1F5F9;">Eval Score:</b> <span style="color:#00B0FF;">{acc_display}</span></div>
        <hr style="border-color: rgba(255,255,255,0.08); margin: 8px 0;">
        <div style="font-size: 0.7rem; color: #64748B;">
            <b>BOUNDARY NOTICE:</b> Responses are strictly grounded in official SEC 10-K filings. Unverified market rumors and sell-side price targets are excluded.
        </div>
    </div>
    """, unsafe_allow_html=True)

# ==============================================================================
# 5. MAIN WORKSPACE: QUANTITATIVE ENGINE (LEFT) vs SEC AI ANALYST (RIGHT)
# ==============================================================================
hist, drawdown, metrics = load_quant_metrics(ticker, period)

col_quant, col_ai = st.columns([1.05, 1.25], gap="large")

# --- LEFT COLUMN: QUANTITATIVE ANALYTICS ---
with col_quant:
    if metrics:
        st.markdown(f'<div class="section-header">QUANTITATIVE TELEMETRY // {metrics["name"].upper()}</div>', unsafe_allow_html=True)
        
        daily_cls = "kpi-delta-pos" if metrics["daily_chg"] >= 0 else "kpi-delta-neg"
        daily_sign = "+" if metrics["daily_chg"] >= 0 else ""
        ret_cls = "kpi-delta-pos" if metrics["period_return"] >= 0 else "kpi-delta-neg"
        ret_sign = "+" if metrics["period_return"] >= 0 else ""
        
        gm_str = f"{metrics['gross_margin']*100:.1f}%" if metrics["gross_margin"] else "N/A"
        pe_str = f"{metrics['pe_ratio']:.1f}x" if metrics["pe_ratio"] else "N/A"

        st.markdown(f"""
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label">Spot Price</div>
                <div class="kpi-value">${metrics['last_price']:.2f}</div>
                <div class="{daily_cls}">{daily_sign}{metrics['daily_chg']:.2f}% (1D)</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">{period.upper()} Return</div>
                <div class="kpi-value">{ret_sign}{metrics['period_return']:.1f}%</div>
                <div class="{ret_cls}">Sharpe: {metrics['sharpe']:.2f}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Ann. Volatility</div>
                <div class="kpi-value">{metrics['ann_vol']:.1f}%</div>
                <div class="kpi-delta-neg">Max DD: {metrics['max_dd']:.1f}%</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Market Cap</div>
                <div class="kpi-value">{format_large_num(metrics['market_cap'])}</div>
                <div style="font-family:'JetBrains Mono',monospace; font-size:0.75rem; color:#00B0FF; margin-top:4px;">P/E: {pe_str} | GM: {gm_str}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Dual-Panel Institutional Chart: Price + Moving Averages & Drawdown Underwater Plot
        fig = make_subplots(
            rows=2, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.06,
            row_heights=[0.72, 0.28]
        )

        # Price & 20D/50D SMA
        sma20 = hist["Close"].rolling(20).mean()
        sma50 = hist["Close"].rolling(50).mean()

        fig.add_trace(go.Scatter(
            x=hist.index, y=hist["Close"],
            mode="lines", name="Close Price",
            line=dict(color="#00E676", width=2),
            fill="tozeroy", fillcolor="rgba(0, 230, 118, 0.06)"
        ), row=1, col=1)

        fig.add_trace(go.Scatter(
            x=hist.index, y=sma20,
            mode="lines", name="SMA 20",
            line=dict(color="#00B0FF", width=1.2, dash="dot")
        ), row=1, col=1)

        fig.add_trace(go.Scatter(
            x=hist.index, y=sma50,
            mode="lines", name="SMA 50",
            line=dict(color="#FFB300", width=1.2)
        ), row=1, col=1)

        # Underwater Drawdown Chart
        fig.add_trace(go.Scatter(
            x=drawdown.index, y=drawdown,
            mode="lines", name="Drawdown %",
            line=dict(color="#FF5252", width=1.3),
            fill="tozeroy", fillcolor="rgba(255, 82, 82, 0.18)"
        ), row=2, col=1)

        fig.update_layout(
            height=460,
            margin=dict(l=10, r=10, t=15, b=10),
            paper_bgcolor="rgba(13, 19, 31, 0.75)",
            plot_bgcolor="rgba(6, 9, 15, 0.6)",
            font=dict(family="JetBrains Mono, monospace", size=11, color="#94A3B8"),
            legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
            xaxis2=dict(showgrid=False),
            yaxis=dict(gridcolor="rgba(255,255,255,0.05)", title="Price ($)"),
            yaxis2=dict(gridcolor="rgba(255,255,255,0.05)", title="DD (%)")
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.error("Unable to fetch market telemetry from Yahoo Finance.")

# --- RIGHT COLUMN: GROUNDED SEC 10-K AI ENGINE ---
with col_ai:
    st.markdown(f'<div class="section-header">SEC 10-K FILING INTELLIGENCE // {ticker}</div>', unsafe_allow_html=True)
    
    preset_queries = [
        "Custom Query...",
        "What were the primary drivers of Data Center revenue growth and gross margin shifts?",
        "Summarize the most critical supply chain, geopolitical, and regulatory risks in Item 1A.",
        "How much did the company allocate to R&D and capital expenditures, and what are the strategic priorities?",
        "What are the company's liquidity position, cash flows, and debt obligations?"
    ]
    
    selected_preset = st.selectbox("Institutional Prompt Templates:", preset_queries)
    
    default_q = "" if selected_preset == "Custom Query..." else selected_preset
    user_query = st.text_area(
        "Research Query (English or Turkish — Grounded Strictly in SEC 10-K):",
        value=default_q,
        height=85,
        placeholder="e.g., What caused gross margin changes in the latest fiscal year?"
    )
    
    col_btn1, col_btn2 = st.columns([2, 1])
    with col_btn1:
        run_analysis = st.button("EXECUTE GROUNDED ANALYSIS", type="primary", use_container_width=True)
    with col_btn2:
        top_k = st.selectbox("Retrieval Chunks (k)", [3, 5, 8], index=1)

    if run_analysis and user_query.strip():
        with st.spinner(f"Retrieving top-{top_k} SEC 10-K vectors & verifying citations..."):
            result = ask_sec_filing(user_query, ticker=ticker, k=top_k)
        
        st.caption(f"Check: {result['status'].replace('_', ' ')}" + (f" | figures not in the filing: {', '.join(result['unsupported_numbers'])}" if result["unsupported_numbers"] else ""))
        st.markdown(f'<div class="ai-response-box">{html.escape(result["answer"] or "See the passages below.")}</div>', unsafe_allow_html=True)
        
        tel = result.get("telemetry", {})
        if tel:
            st.markdown(f"""
            <div class="telemetry-bar">
                <span>MODEL: <b>{tel.get('model')}</b></span>
                <span>TOKENS: <b>{tel.get('total_tokens')}</b> ({tel.get('input_tokens')} in / {tel.get('output_tokens')} out)</span>
                <span>ANSWERED BY: <b>{result['mode']}</b></span>
                <span>LATENCY: <b>{tel.get('latency_ms')} ms</b></span>
            </div>
            """, unsafe_allow_html=True)
            
        st.markdown("<br>", unsafe_allow_html=True)
        with st.expander("VERIFIABLE SOURCE CHUNKS & SEC EDGAR CITATIONS", expanded=False):
            for idx, src in enumerate(result.get("sources", []), 1):
                st.markdown(f"""
                <div class="citation-card">
                    <div class="citation-meta">
                        SOURCE #{idx} // {src['section']} | CHUNK #{src['chunk_id']} | FILED: {src['filing_date']} | 
                        <a href="{src['source_url']}" target="_blank" style="color:#00B0FF; text-decoration:none;">OPEN OFFICIAL SEC FILING ↗</a>
                    </div>
                    <div style="color:#CBD5E1; font-family:'JetBrains Mono', monospace; font-size:0.78rem;">
                        {html.escape(src['snippet'])}
                    </div>
                </div>
                """, unsafe_allow_html=True)
