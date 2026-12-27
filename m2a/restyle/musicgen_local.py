"""Local MusicGen-melody wrapper for cheap exploratory search."""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from m2a.restyle.base import CandidateResult, RestyleEndpoint


class MusicGenLocalEndpoint(RestyleEndpoint):
    """Local stub that copies input audio so end-to-end search can be tested offline."""
    def __init__(self, out_dir: Path) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def transform(
        self,
        audio_path: Path,
        prompt: str,
        negative_prompt: str,
        strength: float,
        seed: int,
        extra: dict[str, Any] | None = None,
    ) -> CandidateResult:
        dest = self.out_dir / f"{audio_path.stem}_s{strength:.2f}_seed{seed}.wav"
        shutil.copy2(audio_path, dest)
        return CandidateResult(
            audio_path=dest,
            endpoint="musicgen_local_stub",
            prompt=prompt,
            negative_prompt=negative_prompt,
            strength=strength,
            seed=seed,
        )
