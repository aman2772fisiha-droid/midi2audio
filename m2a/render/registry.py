"""Role -> renderer routing registry."""
from __future__ import annotations

DEFAULT_RENDERER_BY_ROLE = {
    "drums": "fluidsynth",
    "bass": "fluidsynth",
    "comp": "sfizz",
    "lead": "ddsp",
    "pads": "sfizz",
}


def select_renderer(role: str, policy_override: dict[str, str] | None = None) -> str:
    if policy_override and role in policy_override:
        return policy_override[role]
    return DEFAULT_RENDERER_BY_ROLE.get(role, "fluidsynth")
