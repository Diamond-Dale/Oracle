from typing import List
import numpy as np

def combine_predictions(predictions: List[float], weights: List[float]) -> float:
    w = np.array(weights, dtype=float)
    w = np.maximum(w, 0)
    if w.sum() == 0:
        w = np.ones_like(w)
    w = w / w.sum()
    preds = np.array(predictions, dtype=float)
    return float((w * preds).sum())

def confidence_from_spread(predictions: List[float]) -> float:
    # Confidence inversely related to prediction spread (normalized)
    p = np.array(predictions, dtype=float)
    if len(p) <= 1:
        return 0.8
    std = p.std()
    # Heuristic: map std to 0..1 with a soft clamp
    conf = 1.0 / (1.0 + std)
    return float(np.clip(conf, 0.0, 1.0))
