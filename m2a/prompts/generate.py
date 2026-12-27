"""Per-stem prompt variant generator."""
from __future__ import annotations

from m2a.prompts.stylecard import HouseStyleCard


def generate_stem_prompts(role: str, bpm: float, card: HouseStyleCard, variants: int = 3) -> list[tuple[str, str]]:
    base = ", ".join(card.adjectives)
    era = ", ".join(card.era_markers)
    prompts = [
        (f"{role} stem, {base}, {card.space_and_mics}, {era}, {bpm:.0f} BPM", card.negative_prompt),
        (f"Tight {role} performance, {card.space_and_mics}, natural dynamics, {bpm:.0f} BPM", card.negative_prompt),
        (f"Studio-recorded {role}, {era}, intimate room, crisp transient detail, {bpm:.0f} BPM", card.negative_prompt),
    ]
    return prompts[:variants]
