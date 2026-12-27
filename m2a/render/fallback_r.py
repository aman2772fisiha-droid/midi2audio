"""Deterministic pure-NumPy MIDI -> WAV fallback renderer (no FluidSynth required)."""
from __future__ import annotations

from pathlib import Path
import mido
import numpy as np
import soundfile as sf


def _midi_to_freq(note: int) -> float:
    return 440.0 * (2.0 ** ((note - 69) / 12.0))


def render_with_fallback(
    midi_path: Path,
    out_wav: Path,
    sr: int = 48000,
    peak_headroom_dbfs: float = -12.0,
) -> Path:
    mid = mido.MidiFile(str(midi_path))
    duration_s = max(mid.length, 0.1) + 0.1
    n_samples = int(np.ceil(duration_s * sr))
    audio = np.zeros(n_samples, dtype=np.float32)

    active: dict[tuple[int, int], tuple[float, int]] = {}
    t_cur = 0.0

    for msg in mid:
        t_cur += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            active[(msg.channel, msg.note)] = (t_cur, msg.velocity)
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            key = (msg.channel, msg.note)
            if key in active:
                t_start, vel = active.pop(key)
                _add_note(audio, t_start, t_cur, msg.note, vel, sr)

    # Flush any hanging notes
    for (_, note), (t_start, vel) in active.items():
        _add_note(audio, t_start, duration_s, note, vel, sr)

    peak = float(np.max(np.abs(audio)))
    if peak > 0.0:
        target = 10.0 ** (peak_headroom_dbfs / 20.0)
        audio *= target / peak

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), audio, sr)
    return out_wav


def _add_note(
    audio: np.ndarray,
    t_start: float,
    t_end: float,
    note: int,
    velocity: int,
    sr: int,
) -> None:
    i0 = max(0, int(t_start * sr))
    i1 = min(len(audio), int(t_end * sr))
    if i1 <= i0:
        return

    n = i1 - i0
    t = np.arange(n, dtype=np.float32) / sr
    freq = _midi_to_freq(note)
    amp = velocity / 127.0

    # Simple short attack/release envelope to prevent clicks
    env = np.ones(n, dtype=np.float32)
    fade = min(int(0.01 * sr), n // 2)
    if fade > 0:
        env[:fade] = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        env[-fade:] = np.linspace(1.0, 0.0, fade, dtype=np.float32)

    wave = np.sin(2.0 * np.pi * freq * t, dtype=np.float32)
    audio[i0:i1] += amp * env * wave
    