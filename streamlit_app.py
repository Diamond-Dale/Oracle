import os, io
from typing import List
import requests
import pandas as pd
import streamlit as st

from oracle_v2_optimized.config import Config
from oracle_v2_optimized.forecast_engine import ForecastEngine

st.set_page_config(page_title="ORACLE v2 — Top Picks", layout="wide")
st.title("ORACLE v2 “PROPHET” — Top Picks Scanner")

@st.cache_data(show_spinner=False)
def fetch_sp500() -> List[str]:
    url = "https://datahub.io/core/s-and-p-500-companies/r/constituents.csv"
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    return sorted(df["Symbol"].dropna().astype(str).str.upper().unique().tolist())

@st.cache_data(show_spinner=False)
def fetch_us_listed() -> List[str]:
    n = requests.get("https://datahub.io/core/nyse-other-listings/r/nyse-listed.csv", timeout=45)
    o = requests.get("https://datahub.io/core/nyse-other-listings/r/other-listed.csv", timeout=45)
    n.raise_for_status(); o.raise_for_status()
    df1 = pd.read_csv(io.StringIO(n.text))
    df2 = pd.read_csv(io.StringIO(o.text))
    s1 = df1.rename(columns={"ACT Symbol": "Symbol"})["Symbol"].dropna().astype(str)
    s2 = df2.rename(columns={"ACT Symbol": "Symbol", "Test Issue": "Test"})[["Symbol", "Test"]]
    s2 = s2.loc[s2["Test"].astype(str).str.upper() != "Y", "Symbol"]
    all_syms = pd.concat([s1, s2], ignore_index=True).astype(str).str.upper().str.strip().unique().tolist()
    return sorted(all_syms)

def parse_uploaded_symbols(uploaded) -> List[str]:
    content = uploaded.read().decode("utf-8", errors="ignore")
    toks = []
    for line in content.splitlines():
        line = line.replace(",", " ")
        toks.extend([t.strip().upper() for t in line.split() if t.strip()])
    return sorted(set(toks))

def chunked(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i+n]

with st.sidebar:
    st.header("Universe & Settings")
    universe = st.radio("Select universe", ["S&P 500 (free)", "US-listed (free, ~11k)", "Upload list"])
    uploaded = None
    if universe == "Upload list":
        uploaded = st.file_uploader("Upload .txt or .csv", type=["txt", "csv"])

    horizon_days = st.slider("Forecast horizon (days)", 3, 5, 3)
    buy_threshold = st.slider("Minimum % change for BUY", 0.0, 20.0, 0.5, step=0.1)
    min_conf = st.slider("Minimum confidence", 0.0, 1.0, 0.55, step=0.01)
    top_n = st.slider("Top N picks", 5, 50, 10, step=5)

    st.caption("Performance guardrails")
    default_cap = 1500
    full_scan = False
    if universe == "US-listed (free, ~11k)":
        full_scan = st.toggle("Scan full ~11k list (slower)", value=False)
    max_symbols = st.number_input("Max symbols to scan", 100, 20000, default_cap, step=100)
    batch_size = st.number_input("Batch size", 50, 2000, 250, step=50)
    run_btn = st.button("Run scan")

if run_btn:
    try:
        if universe == "S&P 500 (free)":
            symbols = fetch_sp500()
        elif universe == "US-listed (free, ~11k)":
            symbols = fetch_us_listed()
        else:
            if not uploaded:
                st.warning("Upload a ticker file first."); st.stop()
            symbols = parse_uploaded_symbols(uploaded)
        if not symbols:
            st.error("No symbols found."); st.stop()
    except Exception as e:
        st.exception(e); st.stop()

    if universe == "US-listed (free, ~11k)":
        if not full_scan and len(symbols) > max_symbols:
            symbols = symbols[:max_symbols]
    else:
        if len(symbols) > max_symbols:
            symbols = symbols[:max_symbols]

    st.info(f"Scanning {len(symbols)} symbols…")

    cfg = Config(tickers=[], horizon_days=horizon_days, buy_threshold=buy_threshold/100.0, min_confidence_for_buy=min_conf)
    engine = ForecastEngine(cfg)

    results = []
    prog = st.progress(0)
    total = len(symbols); done = 0

    for batch in chunked(symbols, int(batch_size)):
        for t in batch:
            try:
                fc = engine.forecast_ticker(t)
                results.append(fc)
            except Exception:
                pass
        done += len(batch)
        prog.progress(min(done/total, 1.0))

    if not results:
        st.warning("No forecasts produced. Try lowering thresholds."); st.stop()

    df = pd.DataFrame([{
        "ticker": r.ticker,
        "last_close": r.last_close,
        "predicted_price": r.predicted_price,
        "predicted_change_%": round(100.0 * r.predicted_change, 2),
        "confidence": round(float(r.confidence), 4),
        "signal": r.signal,
    } for r in results])

    buys = df[(df["signal"]=="BUY") & (df["predicted_change_%"] >= buy_threshold) & (df["confidence"] >= min_conf)]
    ranked = buys.sort_values(["confidence","predicted_change_%"], ascending=[False, False]).head(top_n)

    st.subheader(f"Top {len(ranked)} Highest-Confidence Picks")
    if ranked.empty:
        st.warning("No BUY signals met your thresholds. Adjust and re-run.")
        st.dataframe(df.sort_values(["confidence","predicted_change_%"], ascending=False).head(top_n), use_container_width=True)
    else:
        st.dataframe(ranked.reset_index(drop=True), use_container_width=True)
        st.download_button("Download CSV", data=ranked.to_csv(index=False).encode("utf-8"), file_name="oracle_v2_top_picks.csv", mime="text/csv")

    st.caption("Ticker lists via DataHub; OHLC via Stooq in the engine. No API keys required.")
else:
    st.write("👈 Configure universe & thresholds, then press **Run scan**.")
