from dataclasses import dataclass, field
from typing import List

@dataclass
class Config:
    tickers: List[str] = field(default_factory=list)
    horizon_days: int = 3
    buy_threshold: float = 0.005           # 0.5% default
    min_confidence_for_buy: float = 0.55
    rf_n_estimators: int = 200
    rf_random_state: int = 42
