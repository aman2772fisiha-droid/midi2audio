"""Groove specification schema validated with pydantic."""
from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field


class SwingSpec(BaseModel):
    ratio: float = Field(default=0.5, ge=0.5, le=0.75)
    subdivision: int = Field(default=8, description="8 or 16")
    applies_to: list[str] = Field(default_factory=lambda: ["drums", "bass", "comp"])


class RoleMicrotiming(BaseModel):
    by_position_16: Optional[list[float]] = Field(default=None, min_length=16, max_length=16)
    global_offset: float = 0.0
    jitter_sd: float = Field(default=0.0, ge=0.0, le=10.0)
    phrase_rubato: bool = False


class GhostNoteSpec(BaseModel):
    prob: float = Field(default=0.0, ge=0.0, le=1.0)
    vel_scale: float = Field(default=0.35, ge=0.05, le=1.0)


class PhraseArcSpec(BaseModel):
    shape: str = "flat"
    depth: float = Field(default=0.0, ge=0.0, le=1.0)


class VelocitySpec(BaseModel):
    accent_map_16: list[float] = Field(default_factory=lambda: [1.0] * 16, min_length=16, max_length=16)
    ghost_notes: dict[str, GhostNoteSpec] = Field(default_factory=dict)
    phrase_arc: PhraseArcSpec = Field(default_factory=PhraseArcSpec)


class ArticulationRoleSpec(BaseModel):
    duration_scale: float = Field(default=1.0, gt=0.1, le=2.0)
    strum_ms: float = Field(default=0.0, ge=0.0, le=80.0)


class GrooveSpec(BaseModel):
    swing: SwingSpec = Field(default_factory=SwingSpec)
    microtiming_ms: dict[str, RoleMicrotiming] = Field(default_factory=dict)
    velocity: VelocitySpec = Field(default_factory=VelocitySpec)
    anticipation: dict[str, dict] = Field(default_factory=dict)
    tempo_curve: dict[str, dict] = Field(default_factory=dict)
    articulation: dict[str, ArticulationRoleSpec] = Field(default_factory=dict)
