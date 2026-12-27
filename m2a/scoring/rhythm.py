"""Rhythmic adherence metric: onset F1 within tolerance window."""
from __future__ import annotations


def onset_f1(ref_onsets_s: list[float], cand_onsets_s: list[float], tolerance_s: float = 0.05) -> float:
    if not ref_onsets_s and not cand_onsets_s:
        return 1.0
    if not ref_onsets_s or not cand_onsets_s:
        return 0.0
    matched_ref = set()
    matched_cand = 0
    for c in cand_onsets_s:
        best_i = None
        best_d = tolerance_s + 1.0
        for i, r in enumerate(ref_onsets_s):
            if i in matched_ref:
                continue
            d = abs(c - r)
            if d <= tolerance_s and d < best_d:
                best_d = d
                best_i = i
        if best_i is not None:
            matched_ref.add(best_i)
            matched_cand += 1
    precision = matched_cand / len(cand_onsets_s)
    recall = matched_cand / len(ref_onsets_s)
    return 0.0 if (precision + recall) == 0 else (2 * precision * recall) / (precision + recall)
