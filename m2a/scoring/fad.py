"""Frechet Audio Distance over embedding space."""
from __future__ import annotations
import numpy as np


def compute_fad(mu1: np.ndarray, sigma1: np.ndarray, mu2: np.ndarray, sigma2: np.ndarray) -> float:
    diff = mu1 - mu2
    return float(np.dot(diff, diff) + np.trace(sigma1 + sigma2 - 2.0 * np.sqrt(np.maximum(0.0, sigma1 * sigma2))))
