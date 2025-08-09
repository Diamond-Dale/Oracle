from typing import List
import numpy as np

class WeightAdjuster:
    def __init__(self, alpha: float = 0.1, min_weight: float = 0.05):
        self.alpha = alpha
        self.min_weight = min_weight

    def update(self, weights: List[float], errors: List[float]) -> List[float]:
        w = np.array(weights, dtype=float)
        e = np.array(errors, dtype=float)
        e = (e - e.min()) / (e.ptp() + 1e-9)  # normalize 0..1
        w = w - self.alpha * e
        w = np.maximum(w, self.min_weight)
        w = w / w.sum()
        return w.tolist()
