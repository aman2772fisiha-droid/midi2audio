from pathlib import Path
import mido

from m2a.orchestrator import run_deterministic_spine


def test_end_to_end_offline_pipeline(tmp_path: Path) -> None:
    mid_path = tmp_path / "input.mid"
    out_dir = tmp_path / "out"
    config_path = Path("config/default.yaml")

    mid = mido.MidiFile()
    track = mido.MidiTrack()
    mid.tracks.append(track)
    track.append(mido.Message("note_on", note=60, velocity=80, time=0))
    track.append(mido.Message("note_off", note=60, velocity=0, time=480))
    mid.save(str(mid_path))

    manifest = run_deterministic_spine(mid_path, config_path, out_dir)

    expected_stages = [
        "stage0_analysis",
        "stage1_expressive",
        "stage2_render",
        "stage3_restyle",
        "stage4_final",
    ]
    for stage in expected_stages:
        assert stage in manifest.artifacts
        artifact_path = Path(manifest.artifacts[stage])
        assert artifact_path.is_file()
        assert Path(f"{artifact_path}.sidecar.json").is_file()