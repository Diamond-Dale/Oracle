from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Dict, List
import numpy as np
import pandas as pd

from .config import Config
from .data import fetch_stooq_data
from .indicators import sma, rsi, macd
from .models import ARIMAModel, RandomForestModel
from .ensemble import combine_predictions, confidence_from_spread
from .rl import WeightAdjuster

@dataclass
class TickerForecast:
    ticker: str
    last_close: float
    predicted_price: float
    predicted_change: float   # fractional change
    confidence: float         # 0..1
    signal: str               # BUY/SELL/HOLD
    model_predictions: Dict[str, float] = field(default_factory=dict)

class ForecastEngine:
    def __init__(self, config: Config):
        self.config = config
        self.models = [
            ARIMAModel(),
            RandomForestModel(n_estimators=config.rf_n_estimators, random_state=config.rf_random_state),
        ]
        self.weights = [0.5, 0.5]
        self.adjuster = WeightAdjuster(alpha=0.05, min_weight=0.05)

    def _build_features(self, close: pd.Series) -> pd.DataFrame:
        df = pd.DataFrame({"close": close})
        df["sma5"] = sma(close, 5)
        df["sma10"] = sma(close, 10)
        df["rsi14"] = rsi(close, 14)
        macd_line, signal_line, hist = macd(close)
        df["macd"] = macd_line
        df["macd_sig"] = signal_line
        df["macd_hist"] = hist
        df["next_close"] = df["close"].shift(-1)
        return df.dropna().copy()

    def forecast_ticker(self, ticker: str) -> TickerForecast:
        df = fetch_stooq_data(ticker)
        close = df["close"]
        feats = self._build_features(close)

        preds = []
        names = ["ARIMA","RandomForest"]
        for model in self.models:
            try:
                if isinstance(model, RandomForestModel):
                    model.fit(close, feats)
                    p = model.predict(self.config.horizon_days, close, feats)
                else:
                    model.fit(close)
                    p = model.predict(self.config.horizon_days, close)
            except Exception:
                p = float(close.iloc[-1])
            preds.append(float(p))

        combined = combine_predictions(preds, self.weights)
        last = float(close.iloc[-1])
        pct_change = (combined - last) / (last if last != 0 else 1.0)

        # Update weights with simple error proxy (spread among models)
        errs = [abs(p - combined) for p in preds]
        self.weights = self.adjuster.update(self.weights, errs)

        conf = confidence_from_spread([ (p - last) / (last if last != 0 else 1.0) for p in preds ])
        signal = "HOLD"
        if pct_change >= self.config.buy_threshold and conf >= self.config.min_confidence_for_buy:
            signal = "BUY"
        elif pct_change <= -self.config.buy_threshold:
            signal = "SELL"

        return TickerForecast(
            ticker=ticker.upper(),
            last_close=last,
            predicted_price=float(combined),
            predicted_change=float(pct_change),
            confidence=float(conf),
            signal=signal,
            model_predictions={n: float(v) for n, v in zip(names, preds)},
        )
