from __future__ import annotations
import io
from datetime import datetime
from typing import Optional
import requests
import pandas as pd

# Historical daily endpoint
STOOQ_URL_TEMPLATE = "https://stooq.com/q/d/l/?s={ticker}.us&i=d"

def fetch_stooq_data(ticker: str, max_rows: int = 400) -> pd.DataFrame:
    url = STOOQ_URL_TEMPLATE.format(ticker=ticker.lower())
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    # CSV with header Date,Open,High,Low,Close,Volume
    df = pd.read_csv(io.StringIO(r.text))
    if df.empty or "Date" not in df.columns:
        raise ValueError(f"Empty or unexpected response for {ticker}")
    df = df.rename(columns=str.lower)
    # normalize dtypes
    df["date"] = pd.to_datetime(df["date"])
    for c in ["open","high","low","close","volume"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["close"]).sort_values("date")
    if max_rows:
        df = df.tail(max_rows)
    return df.reset_index(drop=True)
