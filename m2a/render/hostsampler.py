"""Auto-build an SFZ instrument from slices of a separated host stem."""
from __future__ import annotations

from pathlib import Path


def build_sfz_from_slices(slice_paths: list[Path], out_sfz: Path, base_key: int = 36) -> Path:
    lines = ["<group>"]
    for i, wav in enumerate(slice_paths):
        key = base_key + i
        lines.append(f"<region> sample={wav.name} key={key} lovel=0 hivel=127")
    out_sfz.write_text("\n".join(lines) + "\n")
    return out_sfz
