"""Cross-correlation alignment of restyled stems to dry counterparts."""
from __future__ import annotations
import numpy as np


def align_by_xcorr(ref: np.ndarray, cand: np.ndarray) -> tuple[np.ndarray, int]:
    corr = np.correlate(ref - np.mean(ref), cand - np.mean(cand), mode="full")
    lag = int(np.argmax(corr) - (len(cand) - 1))
    if lag > 0:
        aligned = np.pad(cand, (lag, 0))[:len(ref)]
    elif lag < 0:
        aligned = np.pad(cand[-lag:], (0, -lag))[:len(ref)]
    else:
        aligned = cand[:len(ref)]
    return aligned, lag
