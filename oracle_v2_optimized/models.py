from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
import pandas as pd

# ARIMA
from statsmodels.tsa.arima.model import ARIMA
# RandomForest
from sklearn.ensemble import RandomForestRegressor

class ForecastModel:
    def fit(self, series: pd.Series, feats: Optional[pd.DataFrame] = None):
        raise NotImplementedError
    def predict(self, horizon_days: int, series: pd.Series, feats: Optional[pd.DataFrame] = None) -> float:
        raise NotImplementedError

@dataclass
class ARIMAModel(ForecastModel):
    order: Tuple[int,int,int] = (1,0,0)
    model_fit: Optional[object] = None

    def fit(self, series: pd.Series, feats: Optional[pd.DataFrame] = None):
        s = series.dropna()
        if len(s) < 10:
            self.model_fit = None
            return
        try:
            self.model_fit = ARIMA(s.values, order=self.order).fit()
        except Exception:
            self.model_fit = None

    def predict(self, horizon_days: int, series: pd.Series, feats: Optional[pd.DataFrame] = None) -> float:
        last = float(series.iloc[-1])
        if self.model_fit is None:
            return last
        try:
            fc = self.model_fit.forecast(steps=1)
            return float(fc[-1])
        except Exception:
            return last

@dataclass
class RandomForestModel(ForecastModel):
    n_estimators: int = 200
    random_state: int = 42
    rf: Optional[RandomForestRegressor] = None
    last_feats: Optional[pd.Series] = None

    def fit(self, series: pd.Series, feats: Optional[pd.DataFrame] = None):
        if feats is None or feats.empty:
            self.rf = None
            return
        df = feats.copy().dropna()
        if len(df) < 50 or "next_close" not in df.columns:
            self.rf = None
            return
        X = df.drop(columns=["next_close"])
        y = df["next_close"]
        self.rf = RandomForestRegressor(n_estimators=self.n_estimators, random_state=self.random_state)
        self.rf.fit(X, y)
        self.last_feats = feats.drop(columns=["next_close"]).iloc[-1:].values

    def predict(self, horizon_days: int, series: pd.Series, feats: Optional[pd.DataFrame] = None) -> float:
        last = float(series.iloc[-1])
        if self.rf is None or feats is None or feats.empty:
            return last
        x = feats.drop(columns=["next_close"]).iloc[-1:].values
        try:
            return float(self.rf.predict(x)[0])
        except Exception:
            return last
