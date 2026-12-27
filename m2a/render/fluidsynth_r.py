"""FluidSynth deterministic stem renderer."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def render_with_fluidsynth(midi_path: Path, soundfont_path: Path, out_wav: Path, sr: int = 48000) -> Path:
    if shutil.which("fluidsynth") is None:
        raise RuntimeError("fluidsynth binary not found on PATH.")
    cmd = [
        "fluidsynth", "-ni", str(soundfont_path), str(midi_path),
        "-F", str(out_wav), "-r", str(sr),
    ]
    subprocess.run(cmd, check=True)
    return out_wav
