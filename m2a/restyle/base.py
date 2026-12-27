"""RestyleEndpoint ABC and normalized result/error contracts."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class CandidateResult:
    audio_path: Path
    endpoint: str
    prompt: str
    negative_prompt: str
    strength: float
    seed: int
    metadata: dict[str, Any] = field(default_factory=dict)


class RestyleError(RuntimeError):
    def __init__(self, message: str, category: str = "retryable") -> None:
        super().__init__(message)
        if category not in ("retryable", "fatal", "content-policy"):
            raise ValueError(f"Unknown error category: {category}")
        self.category = category


class RestyleEndpoint(ABC):
    @abstractmethod
    def transform(
        self,
        audio_path: Path,
        prompt: str,
        negative_prompt: str,
        strength: float,
        seed: int,
        extra: dict[str, Any] | None = None,
    ) -> CandidateResult:
        raise NotImplementedError
