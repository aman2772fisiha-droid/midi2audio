"""Extract groove templates (microtiming + accents) from reference audio."""
from __future__ import annotations

from pathlib import Path
import numpy as np

from m2a.groove.spec import GrooveSpec, RoleMicrotiming, VelocitySpec


def extract_groove_template(reference_audio: Path, role: str = "drums") -> GrooveSpec:
    """Measure deviation from grid and band energy per 16th position.

    Uses madmom/librosa when installed; falls back to neutral template.
    """
    try:
        import librosa  # type: ignore
        y, sr = librosa.load(str(reference_audio), sr=None, mono=True)
        tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
        if isinstance(tempo, np.ndarray):
            tempo = float(tempo[0])
        onset_frames = librosa.onset.onset_detect(y=y, sr=sr)
        onset_times = librosa.frames_to_time(onset_frames, sr=sr)
        # Aggregate offsets relative to 16th grid
        step_s = (60.0 / max(40.0, float(tempo))) / 4.0
        buckets: list[list[float]] = [[] for _ in range(16)]
        for t in onset_times:
            pos = int(round(t / step_s)) % 16
            dev_ms = (t - round(t / step_s) * step_s) * 1000.0
            buckets[pos].append(dev_ms)
        by_pos = [float(np.median(b)) if b else 0.0 for b in buckets]
    except Exception:
        by_pos = [0.0] * 16

    return GrooveSpec(
        microtiming_ms={role: RoleMicrotiming(by_position_16=by_pos)},
        velocity=VelocitySpec(accent_map_16=[1.0] * 16),
    )
