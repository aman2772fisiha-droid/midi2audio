"""Bar-aligned chunking and equal-power crossfading for long pieces."""
from __future__ import annotations

import numpy as np


def equal_power_crossfade(a: np.ndarray, b: np.ndarray, overlap_samples: int) -> np.ndarray:
    """Join two 1D/2D arrays using an equal-power sin/cos crossfade."""
    if overlap_samples <= 0:
        return np.concatenate([a, b], axis=0)
    n = min(overlap_samples, len(a), len(b))
    theta = np.linspace(0.0, np.pi / 2.0, n, dtype=np.float32)
    fade_out = np.cos(theta)
    fade_in = np.sin(theta)
    if a.ndim == 2:
        fade_out = fade_out[:, None]
        fade_in = fade_in[:, None]
    cross = a[-n:] * fade_out + b[:n] * fade_in
    return np.concatenate([a[:-n], cross, b[n:]], axis=0)
