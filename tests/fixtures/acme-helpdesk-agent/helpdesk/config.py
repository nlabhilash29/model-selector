"""Load service settings and per-step model configuration."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from helpdesk.paths import repo_root


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


@dataclass(frozen=True)
class StepModel:
    name: str
    model: str
    temperature: float
    max_tokens: int
    notes: str = ""


@dataclass(frozen=True)
class Gateway:
    base_url: str
    api_key_env: str
    timeout_seconds: int
    extra_headers: dict[str, str]


class Config:
    def __init__(self, root: Path | None = None) -> None:
        self.root = root or repo_root()
        self.settings = _read_json(self.root / "config" / "settings.json")
        models = _read_json(self.root / self.settings["models_path"])
        gateway = models["gateway"]
        self.gateway = Gateway(
            base_url=os.environ.get("LLM_BASE_URL", gateway["base_url"]).rstrip("/"),
            api_key_env=gateway["api_key_env"],
            timeout_seconds=int(gateway.get("timeout_seconds", 45)),
            extra_headers=dict(gateway.get("extra_headers") or {}),
        )
        self.pricing = models.get("pricing_usd_per_million") or {}
        self.steps = {
            name: StepModel(
                name=name,
                model=os.environ.get(f"MODEL_{name.upper()}", spec["model"]),
                temperature=float(spec.get("temperature", 0)),
                max_tokens=int(spec.get("max_tokens", 400)),
                notes=spec.get("notes", ""),
            )
            for name, spec in models["steps"].items()
        }

    def path(self, key: str) -> Path:
        return self.root / self.settings[key]

    def mock_llm(self) -> bool:
        return os.environ.get("MOCK_LLM", "").strip() in {"1", "true", "TRUE", "yes"}

    def api_key(self) -> str:
        return os.environ.get(self.gateway.api_key_env, "") or os.environ.get("OPENAI_API_KEY", "")
