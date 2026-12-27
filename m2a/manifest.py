"""Provenance and content-hash manifest records."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


def content_hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def content_hash_obj(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass
class StageSidecar:
    stage: str
    input_hash: str
    config_hash: str
    code_version: str = "0.1.0"
    timestamp: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)

    def write(self, artifact_path: Path) -> Path:
        sidecar_path = artifact_path.with_suffix(artifact_path.suffix + ".sidecar.json")
        sidecar_path.write_text(json.dumps(asdict(self), indent=2))
        return sidecar_path


@dataclass
class RunManifest:
    run_id: str
    config: dict[str, Any]
    endpoint_calls: list[dict[str, Any]] = field(default_factory=list)
    artifacts: dict[str, str] = field(default_factory=dict)
    licenses_noted: list[str] = field(default_factory=list)

    def record_call(self, endpoint: str, params: dict[str, Any], result_status: str) -> None:
        self.endpoint_calls.append({
            "timestamp": time.time(),
            "endpoint": endpoint,
            "params": params,
            "status": result_status,
        })

    def save(self, out_path: Path) -> None:
        out_path.write_text(json.dumps(asdict(self), indent=2))
