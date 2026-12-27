"""Pipeline DAG orchestrator with content-hash caching and sidecars."""
from __future__ import annotations

from pathlib import Path
from typing import Any
import yaml
import soundfile as sf
import numpy as np

from m2a.analysis import analyze_midi
from m2a.groove.apply import apply_groove_spec
from m2a.groove.spec import GrooveSpec
from m2a.manifest import RunManifest, StageSidecar, content_hash_file, content_hash_obj
from m2a.render.fluidsynth_r import render_with_fluidsynth
from m2a.render.fallback_r import render_with_fallback
from m2a.restyle.musicgen_local import MusicGenLocalEndpoint
from m2a.search.loop import BudgetGuard, search_candidates
from m2a.mixmaster.align import align_by_xcorr
from m2a.mixmaster.master import master_to_reference
from m2a.mixmaster.mix import blend_with_cover
from m2a.scoring.combine import combine_scores
from m2a.scoring.notes import chroma_cosine_similarity
from m2a.scoring.rhythm import onset_f1

def _detect_onsets_s(audio: np.ndarray, sr: int, hop: int = 512) -> list[float]:
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    n_frames = len(audio) // hop
    if n_frames < 2:
        return [0.0] if np.max(np.abs(audio)) > 1e-4 else []
    frames = audio[: n_frames * hop].reshape(n_frames, hop)
    energy = np.sqrt(np.mean(frames ** 2, axis=1))
    diff = np.maximum(0.0, np.diff(energy))
    thresh = max(float(np.mean(diff) + np.std(diff)), 1e-4)
    peaks = [i + 1 for i in range(len(diff)) if diff[i] >= thresh]
    return [p * hop / sr for p in peaks]


def _chroma_vector(audio: np.ndarray, sr: int) -> np.ndarray:
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    chroma = np.zeros(12, dtype=np.float32)
    if len(audio) == 0:
        return chroma
    spec = np.abs(np.fft.rfft(audio))
    freqs = np.fft.rfftfreq(len(audio), d=1.0 / sr)
    valid = freqs >= 27.5
    midi = 69.0 + 12.0 * np.log2(freqs[valid] / 440.0)
    bins = np.round(midi).astype(int) % 12
    np.add.at(chroma, bins, spec[valid])
    norm = float(np.linalg.norm(chroma))
    return chroma / norm if norm > 0 else chroma

def run_deterministic_spine(midi_path: Path, config_path: Path, out_dir: Path) -> RunManifest:
    out_dir.mkdir(parents=True, exist_ok=True)
    config: dict[str, Any] = yaml.safe_load(config_path.read_text())
    cfg_hash = content_hash_obj(config)
    in_hash = content_hash_file(midi_path)

    manifest = RunManifest(run_id=f"{in_hash[:8]}_{cfg_hash[:8]}", config=config)

    # Stage 0: Analysis
    analysis = analyze_midi(midi_path)
    analysis_path = out_dir / "stage0_analysis.json"
    analysis.to_json(analysis_path)
    StageSidecar("stage0_analysis", in_hash, cfg_hash).write(analysis_path)
    manifest.artifacts["stage0_analysis"] = str(analysis_path)

    # Stage 1: Symbolic Expressivization
    spec = GrooveSpec()
    role_map = {t.idx: t.role for t in analysis.tracks}
    expressive_mid = out_dir / "stage1_expressive.mid"
    reports = apply_groove_spec(midi_path, expressive_mid, spec, role_map=role_map)
    StageSidecar(
        "stage1_expressive",
        in_hash,
        cfg_hash,
        metadata={"tracks_processed": len(reports)},
    ).write(expressive_mid)
    manifest.artifacts["stage1_expressive"] = str(expressive_mid)

# Stage 2: Deterministic Audio Rendering
    stage2_cfg = config.get("stage2", {})
    renderer = stage2_cfg.get("default_renderer", "fluidsynth")
    sf_path = Path(stage2_cfg.get("soundfont_path", ""))
    sr = int(config.get("sample_rate", 48000))
    headroom = float(config.get("peak_headroom_dbfs", -12.0))

    stage2_wav = out_dir / "stage2_render.wav"
    if renderer == "fluidsynth" and sf_path.is_file():
        render_with_fluidsynth(expressive_mid, sf_path, stage2_wav, sr=sr)
        used_renderer = "fluidsynth"
    else:
        render_with_fallback(expressive_mid, stage2_wav, sr=sr, peak_headroom_dbfs=headroom)
        used_renderer = "fallback_numpy"

    StageSidecar(
        "stage2_render",
        in_hash,
        cfg_hash,
        metadata={"renderer": used_renderer, "sample_rate": sr},
    ).write(stage2_wav)
    manifest.artifacts["stage2_render"] = str(stage2_wav)

# Stage 3: Restyle Search (offline local stub)
    stage3_cfg = config.get("stage3", {})
    search_cfg = config.get("search", {})
    candidates_dir = out_dir / "stage3_candidates"
    endpoint = MusicGenLocalEndpoint(out_dir=candidates_dir)

    prompts = [("clean studio tone, balanced dynamics", "distortion, clipping")]
    strengths = [float(s) for s in stage3_cfg.get("strength_grid", [0.6, 0.7])]
    seeds = list(range(int(stage3_cfg.get("seeds_per_config", 2))))
    budget = BudgetGuard(max_calls=int(search_cfg.get("max_endpoint_calls", 40)))

    ref_audio, ref_sr = sf.read(str(stage2_wav))
    ref_onsets = _detect_onsets_s(ref_audio, ref_sr)
    ref_chroma = _chroma_vector(ref_audio, ref_sr)

    scoring_cfg = config.get("scoring", {})
    floors = scoring_cfg.get("hard_floors", {})
    rhythm_floor = float(floors.get("rhythm_f1", 0.75))
    note_floor = float(floors.get("note_f1", 0.70))
    weights = scoring_cfg.get("weights", {}).get("comp", {})

    def _score_candidate(cand) -> float:
        cand_audio, cand_sr = sf.read(str(cand.audio_path))
        r_f1 = onset_f1(ref_onsets, _detect_onsets_s(cand_audio, cand_sr))
        n_sim = chroma_cosine_similarity(ref_chroma, _chroma_vector(cand_audio, cand_sr))
        card = combine_scores(
            rhythm=r_f1,
            note=n_sim,
            clap=1.0,
            ref=1.0,
            weights=weights,
            rhythm_floor=rhythm_floor,
            note_floor=note_floor,
        )
        return card.total

    best_cand, best_score = search_candidates(
        endpoint=endpoint,
        audio_path=stage2_wav,
        prompts=prompts,
        strengths=strengths,
        seeds=seeds,
        scorer=_score_candidate,
        budget=budget,
    )

    if best_cand is not None:
        StageSidecar(
            "stage3_restyle",
            in_hash,
            cfg_hash,
            metadata={
                "endpoint": best_cand.endpoint,
                "strength": best_cand.strength,
                "seed": best_cand.seed,
                "score": best_score,
                "calls_used": budget.calls_used,
            },
        ).write(best_cand.audio_path)
        manifest.artifacts["stage3_restyle"] = str(best_cand.audio_path)

# Stage 4: Alignment, Blend & Master
    if best_cand is not None:
        dry_audio, dry_sr = sf.read(str(stage2_wav))
        cand_audio, _ = sf.read(str(best_cand.audio_path))

        aligned_cand, lag_samples = align_by_xcorr(dry_audio, cand_audio)
        blend_ratio = float(stage3_cfg.get("cover_blend_ratio", 0.3))
        blended = blend_with_cover(dry_audio, aligned_cand, ratio=blend_ratio)

        blended_wav = out_dir / "stage4_blended.wav"
        sf.write(str(blended_wav), blended, dry_sr)

        final_wav = out_dir / "stage4_final.wav"
        master_to_reference(blended_wav, stage2_wav, final_wav)

        StageSidecar(
            "stage4_final",
            in_hash,
            cfg_hash,
            metadata={
                "lag_samples": lag_samples,
                "blend_ratio": blend_ratio,
                "sample_rate": dry_sr,
            },
        ).write(final_wav)
        manifest.artifacts["stage4_final"] = str(final_wav)

    manifest_path = out_dir / "manifest.json"
    manifest.save(manifest_path)
    return manifest
