"""Single-track similarity (per-window cosine similarity vs one host stem)."""
from __future__ import annotations
import numpy as np


def single_track_cosine_sim(ref_embeddings: np.ndarray, cand_embeddings: np.ndarray) -> float:
    n = min(len(ref_embeddings), len(cand_embeddings))
    if n == 0:
        return 0.0
    sims = []
    for i in range(n):
        a, b = ref_embeddings[i], cand_embeddings[i]
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        sims.append(0.0 if denom == 0 else float(np.dot(a, b) / denom))
    return float(np.mean(sims))
