"""Suno upload-and-cover endpoint wrapper for optional full-mix cohesion pass."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from m2a.restyle.base import CandidateResult, RestyleEndpoint, RestyleError


class SunoCoverEndpoint(RestyleEndpoint):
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
            raise RestyleError("Missing SUNO_API_KEY.", category="fatal")
        raise RestyleError("Network call disabled in scaffold.", category="retryable")
