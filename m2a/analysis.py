"""Stage 0: MIDI Analysis and Structured Description."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import mido


GM_DRUM_CHANNEL = 9


@dataclass
class TrackInfo:
    idx: int
    name: str
    role: str
    program: int
    channel: int
    note_count: int
    pitch_range: list[int]
    note_density_per_bar: float
    quantized: bool
    flat_velocity: bool
    onset_profile_16: list[float]


@dataclass
class MidiAnalysis:
    tempo_map: list[list[float]]
    meter: list[list[Any]]
    key: list[dict[str, Any]]
    ppq: int
    duration_s: float
    sections: list[dict[str, Any]]
    tracks: list[TrackInfo] = field(default_factory=list)

    def to_json(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2))


def infer_role(track_name: str, program: int, channel: int) -> str:
    if channel == GM_DRUM_CHANNEL:
        return "drums"
    name = track_name.lower()
    if any(k in name for k in ("drum", "kit", "perc", "snare", "kick")):
        return "drums"
    if any(k in name for k in ("bass",)) or 32 <= program <= 39:
        return "bass"
    if any(k in name for k in ("pad", "string", "choir", "synth pad")) or 88 <= program <= 95:
        return "pads"
    if any(k in name for k in ("lead", "melody", "solo", "vox")) or 80 <= program <= 87:
        return "lead"
    return "comp"


def analyze_midi(midi_path: Path) -> MidiAnalysis:
    mid = mido.MidiFile(str(midi_path))
    ppq = mid.ticks_per_beat
    tempo_map: list[list[float]] = []
    meter: list[list[Any]] = []

    current_tick = 0
    for msg in mid.tracks[0] if mid.tracks else []:
        current_tick += msg.time
        if msg.type == "set_tempo":
            bpm = round(mido.tempo2bpm(msg.tempo), 2)
            beat = round(current_tick / ppq, 4)
            tempo_map.append([beat, bpm])
        elif msg.type == "time_signature":
            bar = int(current_tick / (ppq * 4))
            meter.append([bar, f"{msg.numerator}/{msg.denominator}"])

    if not tempo_map:
        tempo_map = [[0.0, 120.0]]
    if not meter:
        meter = [[0, "4/4"]]

    tracks_info: list[TrackInfo] = []
    for idx, tr in enumerate(mid.tracks):
        notes: list[tuple[int, int, int]] = []  # (tick, pitch, velocity)
        program = 0
        channel = 0
        abs_tick = 0
        for msg in tr:
            abs_tick += msg.time
            if msg.type == "program_change":
                program = msg.program
                channel = msg.channel
            elif msg.type == "note_on" and msg.velocity > 0:
                channel = msg.channel
                notes.append((abs_tick, msg.note, msg.velocity))
        if not notes:
            continue

        pitches = [n[1] for n in notes]
        vels = [n[2] for n in notes]
        hist = [0.0] * 16
        step_ticks = ppq / 4.0
        on_grid = 0
        for tick, _, _ in notes:
            pos = int(round(tick / step_ticks)) % 16
            hist[pos] += 1.0
            nearest = round(tick / step_ticks) * step_ticks
            if abs(tick - nearest) <= step_ticks * 0.08:
                on_grid += 1

        max_h = max(hist) or 1.0
        hist = [round(v / max_h, 3) for v in hist]
        quantized = (on_grid / len(notes)) > 0.85
        vel_span = max(vels) - min(vels)
        flat_velocity = vel_span <= 10
        total_bars = max(1.0, (notes[-1][0] / ppq) / 4.0)
        role = infer_role(tr.name, program, channel)

        tracks_info.append(
            TrackInfo(
                idx=idx,
                name=tr.name or f"Track {idx}",
                role=role,
                program=program,
                channel=channel,
                note_count=len(notes),
                pitch_range=[min(pitches), max(pitches)],
                note_density_per_bar=round(len(notes) / total_bars, 2),
                quantized=quantized,
                flat_velocity=flat_velocity,
                onset_profile_16=hist,
            )
        )

    total_bars = max(4, int(mid.length * (tempo_map[0][1] / 60.0) / 4.0))
    mid_bar = max(1, total_bars // 2)
    sections = [
        {"label": "A", "bars": [0, mid_bar], "energy": 0.5},
        {"label": "B", "bars": [mid_bar, total_bars], "energy": 0.7},
    ]

    return MidiAnalysis(
        tempo_map=tempo_map,
        meter=meter,
        key=[{"start_bar": 0, "key": "C major"}],
        ppq=ppq,
        duration_s=round(mid.length, 3),
        sections=sections,
        tracks=tracks_info,
    )
