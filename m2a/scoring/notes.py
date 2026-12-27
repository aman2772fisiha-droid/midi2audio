"""Note fidelity metric (precision/recall/F1 or chroma cosine proxy)."""
from __future__ import annotations
import numpy as np


def chroma_cosine_similarity(ref_chroma: np.ndarray, cand_chroma: np.ndarray) -> float:
    a = np.asarray(ref_chroma, dtype=np.float32).ravel()
    b = np.asarray(cand_chroma, dtype=np.float32).ravel()
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.clip(np.dot(a, b) / denom, 0.0, 1.0))
