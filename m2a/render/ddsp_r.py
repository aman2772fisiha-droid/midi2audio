"""MIDI-DDSP / RAVE f0-following timbre transfer wrapper."""
from __future__ import annotations
from pathlib import Path


def render_with_ddsp(midi_path: Path, timbre_model_path: Path, out_wav: Path, sr: int = 48000) -> Path:
    raise NotImplementedError(f"DDSP/RAVE render stub for {timbre_model_path} -> {out_wav}.")
