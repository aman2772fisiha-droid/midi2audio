# midi2audio

Implementation of the working design document: *"From Multitrack MIDI to Production-Quality Audio: An Automated Pipeline Using Online Generative Music Models"* (August 2026).

## Architecture Overview

1. **Stage 0 — MIDI Analysis (`m2a/analysis.py`, `m2a/host.py`)**: Extracts tempo map, meter, key, sections, track roles, onset profiles, and quantization diagnosis into a versioned, content-hashed JSON artifact. In Single-Reference Mode, extracts the host track's beat grid, Demucs stems, and onset lattice.
2. **Stage 1 — Symbolic Expressivization (`m2a/groove/`)**: Applies an LLM-authored or reference-extracted `GrooveSpec` deterministically to MIDI (swing, microtiming, velocity arcs, ghost notes, anticipations, tempo curves, articulation).
3. **Stage 2 — Deterministic Stem Rendering (`m2a/render/`)**: Renders isolated stems via FluidSynth, sfizz, DDSP, or an auto-sampled SFZ instrument built from a host stem (`hostsampler.py`).
4. **Stage 3 — Generative Restyle Layer (`m2a/restyle/`)**: Wraps online/local audio-to-audio endpoints (Stable Audio 2.5 a2a/inpaint, Suno upload-and-cover, MusicGen-melody) with bar-aligned chunking, equal-power crossfading, and seam inpainting.
5. **Stage 4 — Prompt Synthesis (`m2a/prompts/`)**: Distills reference audio descriptions into a house style card and generates per-stem prompt variants.
6. **Stage 5 — Automated Scoring & Search (`m2a/scoring/`, `m2a/search/`)**: Evaluates candidates on rhythmic adherence, note fidelity, CLAP similarity, and FAD (or single-track similarity + mix-fit in single-ref mode) using hard floors and successive-halving search.
7. **Stage 6 — Mix & Master (`m2a/mixmaster/`)**: Aligns stems by cross-correlation, normalizes loudness, blends optional full-mix cover pass, and masters against a reference via Matchering 2.0.

## Quickstart

```bash
pip install -e ".[dev]"
python scripts/run_pipeline.py --midi input.mid --config config/default.yaml --out out/
```
