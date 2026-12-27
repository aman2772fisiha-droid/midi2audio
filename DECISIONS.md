# DECISIONS.md

Agent-maintained decision log recording architectural choices and resolved specification ambiguities.

- **Tick rounding policy (`m2a/groove/apply.py`)**: Millisecond offsets are converted to ticks using the local tempo at the note's beat position and rounded to the nearest integer tick, clamped at tick >= 0.
- **Crossfade law (`m2a/restyle/chunking.py`)**: Equal-power crossfade using `sin(theta)` / `cos(theta)` over the 2-bar overlap centered on the downbeat.
- **LUFS targets (`m2a/mixmaster/mix.py`)**: Default role-based targets — drums: -14.0, bass: -16.0, comp: -18.0, lead: -15.0, pads: -20.0.
- **Budget guard (`m2a/search/loop.py`)**: Checked strictly before every paid endpoint call; aborts search gracefully and returns best-so-far when `max_endpoint_calls` or `max_usd_estimate` is reached.
- **Optional dependencies**: Heavy ML/DSP libraries (`madmom`, `demucs`, `laion-clap`, `basic-pitch`, `matchering`, `pretty_midi`) are imported lazily with clear fallbacks so the deterministic spine runs and tests cleanly in minimal environments.
