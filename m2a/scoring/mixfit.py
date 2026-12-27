"""Mix-compatibility (mix-fit) test for single-reference mode."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from m2a.scoring.rhythm import onset_f1


@dataclass
class MixFitReport:
    beat_alignment_f1: float
    band_clash: float
    lufs_delta: float
    passed: bool


def evaluate_mixfit(
    host_onsets_s: list[float],
    cand_onsets_s: list[float],
    host_band_energy: np.ndarray,
    cand_band_energy: np.ndarray,
    host_lufs: float,
    cand_lufs: float,
    min_align_f1: float = 0.80,
    max_band_clash: float = 0.35,
    max_lufs_delta: float = 4.0,
) -> MixFitReport:
    align_f1 = onset_f1(host_onsets_s, cand_onsets_s, tolerance_s=0.05)
    h = np.asarray(host_band_energy, dtype=np.float32)
    c = np.asarray(cand_band_energy, dtype=np.float32)
    h_n = h / (np.linalg.norm(h) + 1e-8)
    c_n = c / (np.linalg.norm(c) + 1e-8)
    band_clash = float(np.clip(np.dot(h_n, c_n), 0.0, 1.0))
    lufs_delta = abs(float(cand_lufs - host_lufs))
    passed = (align_f1 >= min_align_f1) and (band_clash <= max_band_clash) and (lufs_delta <= max_lufs_delta)
    return MixFitReport(
        beat_alignment_f1=align_f1,
        band_clash=band_clash,
        lufs_delta=lufs_delta,
        passed=passed,
    )
