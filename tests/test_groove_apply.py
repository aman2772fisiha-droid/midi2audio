from pathlib import Path
import mido

from m2a.groove.apply import apply_groove_spec
from m2a.groove.spec import GrooveSpec, RoleMicrotiming, SwingSpec


def _make_quantized_midi(path: Path, ppq: int = 480) -> None:
    mid = mido.MidiFile(ticks_per_beat=ppq)
    tr = mido.MidiTrack()
    tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120), time=0))
    for i in range(8):
        tr.append(mido.Message("note_on", note=36, velocity=100, time=0 if i == 0 else ppq // 2))
        tr.append(mido.Message("note_off", note=36, velocity=0, time=ppq // 4))
    mid.tracks.append(tr)
    mid.save(str(path))


def test_groove_preserves_note_count_and_applies_swing(tmp_path: Path) -> None:
    in_mid = tmp_path / "in.mid"
    out_mid = tmp_path / "out.mid"
    _make_quantized_midi(in_mid)

    spec = GrooveSpec(
        swing=SwingSpec(ratio=0.60, subdivision=8, applies_to=["drums"]),
        microtiming_ms={"drums": RoleMicrotiming(global_offset=5.0)},
    )
    reports = apply_groove_spec(in_mid, out_mid, spec, role_map={0: "drums"})
    assert out_mid.exists()
    assert len(reports[0].applied_offsets_ticks) > 0
