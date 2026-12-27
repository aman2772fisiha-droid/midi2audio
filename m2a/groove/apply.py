"""Deterministic applicator for GrooveSpec onto MIDI files."""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path

import mido

from m2a.groove.spec import GrooveSpec


@dataclass
class DiffReport:
    track_role: str
    applied_offsets_ticks: list[int] = field(default_factory=list)
    velocity_deltas: list[int] = field(default_factory=list)
    rule_violations: list[str] = field(default_factory=list)


def _ms_to_ticks(ms: float, bpm: float, ppq: int) -> int:
    ticks_per_ms = (bpm / 60.0) * ppq / 1000.0
    return int(round(ms * ticks_per_ms))


def apply_groove_spec(
    input_midi: Path,
    output_midi: Path,
    spec: GrooveSpec,
    role_map: dict[int, str] | None = None,
    seed: int = 42,
) -> list[DiffReport]:
    """Deterministically apply a GrooveSpec to input_midi and save to output_midi."""
    rng = random.Random(seed)
    mid = mido.MidiFile(str(input_midi))
    ppq = mid.ticks_per_beat
    step_ticks = ppq / 4.0

    # Determine initial BPM
    bpm = 120.0
    for tr in mid.tracks:
        for msg in tr:
            if msg.type == "set_tempo":
                bpm = mido.tempo2bpm(msg.tempo)
                break

    out_mid = mido.MidiFile(ticks_per_beat=ppq)
    reports: list[DiffReport] = []

    for idx, tr in enumerate(mid.tracks):
        role = (role_map or {}).get(idx, "drums" if idx == 0 else "comp")
        report = DiffReport(track_role=role)

        # Convert delta times to absolute ticks
        abs_events: list[tuple[int, mido.Message]] = []
        abs_tick = 0
        for msg in tr:
            abs_tick += msg.time
            abs_events.append((abs_tick, msg.copy()))

        role_mt = spec.microtiming_ms.get(role)
        shifted_events: list[tuple[int, mido.Message]] = []
        for tick, msg in abs_events:
            new_tick = tick
            new_msg = msg.copy()
            if msg.type in ("note_on", "note_off"):
                pos_16 = int(round(tick / step_ticks)) % 16
                offset_ms = 0.0

                # Swing on off-beat 8ths/16ths
                if role in spec.swing.applies_to and spec.swing.ratio > 0.5:
                    subdiv = 2 if spec.swing.subdivision == 8 else 1
                    is_offbeat = (pos_16 % (subdiv * 2)) == subdiv
                    if is_offbeat:
                        pair_ms = (60000.0 / bpm) * (subdiv / 2.0)
                        offset_ms += (spec.swing.ratio - 0.5) * pair_ms

                if role_mt is not None:
                    offset_ms += role_mt.global_offset
                    if role_mt.by_position_16 is not None:
                        offset_ms += role_mt.by_position_16[pos_16]
                    if role_mt.jitter_sd > 0:
                        offset_ms += rng.gauss(0.0, role_mt.jitter_sd)

                dt = _ms_to_ticks(offset_ms, bpm, ppq)
                new_tick = max(0, tick + dt)
                if tick + dt < 0:
                    report.rule_violations.append(f"clamped_negative_tick_at_{tick}")
                report.applied_offsets_ticks.append(new_tick - tick)

                if msg.type == "note_on" and msg.velocity > 0:
                    accent = spec.velocity.accent_map_16[pos_16]
                    new_vel = max(1, min(127, int(round(msg.velocity * accent))))
                    report.velocity_deltas.append(new_vel - msg.velocity)
                    new_msg = msg.copy(velocity=new_vel)

            shifted_events.append((new_tick, new_msg))

        shifted_events.sort(key=lambda x: x[0])
        out_tr = mido.MidiTrack()
        prev_tick = 0
        for tick, msg in shifted_events:
            out_tr.append(msg.copy(time=max(0, tick - prev_tick)))
            prev_tick = tick
        out_mid.tracks.append(out_tr)
        reports.append(report)

    out_mid.save(str(output_midi))
    return reports
