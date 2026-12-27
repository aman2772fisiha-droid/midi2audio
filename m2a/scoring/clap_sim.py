"""CLAP audio-text similarity wrapper."""
from __future__ import annotations


def clap_text_score(audio_path: str, prompt: str, negative_prompt: str = "") -> float:
    """Placeholder returning neutral score when laion-clap is not installed."""
    return 0.5
