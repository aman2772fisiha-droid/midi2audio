"""Search loop over (strength x prompt x seed) with budget guard."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from m2a.restyle.base import CandidateResult, RestyleEndpoint


@dataclass
class BudgetGuard:
    max_calls: int = 40
    calls_used: int = 0

    def can_call(self) -> bool:
        return self.calls_used < self.max_calls

    def consume(self) -> None:
        self.calls_used += 1


def search_candidates(
    endpoint: RestyleEndpoint,
    audio_path: Path,
    prompts: list[tuple[str, str]],
    strengths: list[float],
    seeds: list[int],
    scorer: Callable[[CandidateResult], float],
    budget: BudgetGuard,
) -> tuple[CandidateResult | None, float]:
    best_cand: CandidateResult | None = None
    best_score = -1e9
    for prompt, neg in prompts:
        for strength in strengths:
            for seed in seeds:
                if not budget.can_call():
                    return best_cand, best_score
                budget.consume()
                cand = endpoint.transform(audio_path, prompt, neg, strength, seed)
                score = scorer(cand)
                if score > best_score:
                    best_score = score
                    best_cand = cand
    return best_cand, best_score
