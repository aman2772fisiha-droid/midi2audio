"""Distill reference corpus descriptions into a house style card."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class HouseStyleCard:
    adjectives: list[str] = field(default_factory=list)
    instrumentation: list[str] = field(default_factory=list)
    era_markers: list[str] = field(default_factory=list)
    space_and_mics: str = "small dry room with vintage ribbon mics"
    negative_prompt: str = "modern EDM, trap hats, big hall reverb, brickwall loudness"


def build_style_card(intent: str) -> HouseStyleCard:
    return HouseStyleCard(
        adjectives=["warm", "analog", "punchy", "tight"],
        instrumentation=["acoustic drums", "electric bass", "vintage keys"],
        era_markers=["1970s console warmth"],
        space_and_mics=intent or "small dry room with vintage ribbon mics",
    )
