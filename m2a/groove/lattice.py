"""Constrained re-quantization to a host track's onset lattice or complement."""
from __future__ import annotations


def requantize_to_lattice(
    onset_positions_16: list[float],
    host_lattice_16: list[float],
    mode: str = "snap",
    max_displacement_16th: float = 1.0,
    threshold: float = 0.5,
) -> list[float]:
    """Snap MIDI onsets (in 16th-note units) to host lattice or its complement."""
    if mode not in ("snap", "complement"):
        raise ValueError(f"Unsupported lattice mode: {mode}")

    target_steps = [
        i for i, v in enumerate(host_lattice_16)
        if (v >= threshold if mode == "snap" else v < threshold)
    ]
    if not target_steps:
        return list(onset_positions_16)

    out: list[float] = []
    for pos in onset_positions_16:
        bar_idx = int(pos // 16)
        in_bar = pos % 16
        nearest = min(target_steps, key=lambda s: abs(s - in_bar))
        delta = nearest - in_bar
        if abs(delta) <= max_displacement_16th:
            out.append(bar_idx * 16 + float(nearest))
        else:
            out.append(pos)
    return out
