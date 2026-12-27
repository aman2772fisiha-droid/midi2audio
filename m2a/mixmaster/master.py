"""Reference mastering wrapper (Matchering 2.0 when installed)."""
from __future__ import annotations

import shutil
from pathlib import Path


def master_to_reference(target_wav: Path, reference_wav: Path, out_wav: Path) -> Path:
    try:
        import matchering as mg  # type: ignore
        mg.process(
            target=str(target_wav),
            reference=str(reference_wav),
            results=[mg.pcm24(str(out_wav))],
        )
    except Exception:
        shutil.copy2(target_wav, out_wav)
    return out_wav
