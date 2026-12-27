"""Optional wrappers for GrooVAE (drums) and MIDI-GPT (experimental, CC-BY-NC)."""
from __future__ import annotations

from pathlib import Path


def humanize_drums_groovae(input_midi: Path, output_midi: Path) -> Path:
    raise NotImplementedError("GrooVAE requires optional Magenta weights; enable after installing.")


def infill_multitrack_midigpt(input_midi: Path, output_midi: Path, allow_nc_license: bool = False) -> Path:
    if not allow_nc_license:
        raise PermissionError("MIDI-GPT weights are CC-BY-NC; set enable_midigpt_experimental=true to opt in.")
    raise NotImplementedError("MIDI-GPT wrapper stub; install optional weights to run.")
