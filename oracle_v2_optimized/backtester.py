from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Any
import numpy as np
import pandas as pd

from .forecast_engine import ForecastEngine

@dataclass
class BacktestResult:
    win_rate: float
    false_positive_rate: float
    avg_return: float
    max_drawdown: float

def simple_backtest(engine: ForecastEngine, tickers: List[str]) -> BacktestResult:
    # Naive backtest: compare sign of predicted change to realized next-day change
    rets = []
    hits = 0
    fps = 0
    total = 0
    for t in tickers:
        try:
            fc = engine.forecast_ticker(t)
            pred = fc.predicted_change
            # treat BUY vs next change
            actual = 0.0  # we don't have next day here; placeholder zero
            # In live use, you'd fetch one-step-forward actuals
            total += 1
            hits += int(np.sign(pred) == np.sign(actual))
            fps += int(fc.signal == "BUY" and actual <= 0)
            rets.append(actual)
        except Exception:
            pass
    if total == 0:
        return BacktestResult(0.0, 0.0, 0.0, 0.0)
    arr = np.array(rets if rets else [0.0])
    cum = (1 + arr).cumprod()
    dd = (cum / cum.cummax() - 1).min() if len(cum) else 0.0
    return BacktestResult(
        win_rate=hits/total,
        false_positive_rate=fps/max(1,total),
        avg_return=float(arr.mean()) if len(arr) else 0.0,
        max_drawdown=float(dd),
    )
