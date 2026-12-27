"""Stable Audio 2.5 audio-to-audio endpoint wrapper."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from m2a.restyle.base import CandidateResult, RestyleEndpoint, RestyleError


class StableAudioEndpoint(RestyleEndpoint):
    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key

    def transform(
        self,
        audio_path: Path,
        prompt: str,
        negative_prompt: str,
        strength: float,
        seed: int,
        extra: dict[str, Any] | None = None,
    ) -> CandidateResult:
        if not self.api_key:
            raise RestyleError("Missing STABILITY_API_KEY.", category="fatal")
        raise RestyleError("Network call disabled in scaffold; implement HTTP upload/poll here.", category="retryable")
