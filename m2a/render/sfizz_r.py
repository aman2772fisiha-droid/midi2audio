"""sfizz SFZ stem renderer wrapper."""
from __future__ import annotations
from pathlib import Path


def render_with_sfizz(midi_path: Path, sfz_path: Path, out_wav: Path, sr: int = 48000) -> Path:
    raise NotImplementedError(f"sfizz render stub for {sfz_path} -> {out_wav} at {sr} Hz.")
