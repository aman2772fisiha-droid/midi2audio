"""Role-based static mix template and optional cover-pass blend."""
from __future__ import annotations
import numpy as np


def blend_with_cover(stem_mix: np.ndarray, cover_mix: np.ndarray, ratio: float = 0.3) -> np.ndarray:
    n = min(len(stem_mix), len(cover_mix))
    r = float(np.clip(ratio, 0.0, 1.0))
    return (1.0 - r) * stem_mix[:n] + r * cover_mix[:n]
