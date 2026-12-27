"""CLI entry point for midi2audio."""
from __future__ import annotations

import argparse
from pathlib import Path

from m2a.orchestrator import run_deterministic_spine


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the midi2audio pipeline.")
    parser.add_argument("--midi", type=Path, required=True, help="Input multitrack MIDI file.")
    parser.add_argument("--config", type=Path, default=Path("config/default.yaml"), help="YAML config file.")
    parser.add_argument("--out", type=Path, default=Path("out"), help="Output directory.")
    args = parser.parse_args()

    manifest = run_deterministic_spine(args.midi, args.config, args.out)
    print(f"Completed run {manifest.run_id}. Artifacts: {list(manifest.artifacts.keys())}")


if __name__ == "__main__":
    main()
