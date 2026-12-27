"""Weighted objective combining four axes with hard floors on rhythm and note fidelity."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ScoreCard:
    rhythm: float
    note: float
    clap: float
    ref: float
    total: float
    rejected: bool


def combine_scores(
    rhythm: float,
    note: float,
    clap: float,
    ref: float,
    weights: dict[str, float],
    rhythm_floor: float = 0.75,
    note_floor: float = 0.70,
) -> ScoreCard:
    rejected = (rhythm < rhythm_floor) or (note < note_floor)
    total = (
        weights.get("rhythm", 0.25) * rhythm
        + weights.get("note", 0.25) * note
        + weights.get("clap", 0.25) * clap
        + weights.get("ref", 0.25) * ref
    )
    if rejected:
        total = -1.0
    return ScoreCard(rhythm=rhythm, note=note, clap=clap, ref=ref, total=total, rejected=rejected)
