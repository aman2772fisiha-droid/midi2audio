from pathlib import Path
import mido
import numpy as np
import soundfile as sf

from m2a.render.fallback_r import render_with_fallback


def test_fallback_render_sample_rate_and_headroom(tmp_path: Path) -> None:
    mid_path = tmp_path / "note.mid"
    out_wav = tmp_path / "render.wav"

    mid = mido.MidiFile()
    track = mido.MidiTrack()
    mid.tracks.append(track)
    track.append(mido.Message("note_on", note=60, velocity=100, time=0))
    track.append(mido.Message("note_off", note=60, velocity=0, time=480))
    mid.save(str(mid_path))

    sr = 48000
    target_dbfs = -12.0
    result = render_with_fallback(mid_path, out_wav, sr=sr, peak_headroom_dbfs=target_dbfs)

    assert result == out_wav
    assert out_wav.is_file()

    y, actual_sr = sf.read(str(out_wav))
    assert actual_sr == sr
    assert len(y) > 0

    peak = float(np.max(np.abs(y)))
    assert peak > 0.0
    actual_dbfs = 20.0 * np.log10(peak)
    assert abs(actual_dbfs - target_dbfs) < 0.05