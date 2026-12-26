"""Output adapters write the neutral decision file into a team's platform."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class OutputAdapter(ABC):
    name: str = "base"

    @abstractmethod
    def render(self, decisions: dict[str, Any]) -> str:
        raise NotImplementedError

    def write(self, decisions: dict[str, Any], dest: Path) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(self.render(decisions), encoding="utf-8")
        return dest


FILENAMES = {
    "litellm": "litellm.config.yaml",
    "openrouter": "openrouter.config.json",
    "portkey": "portkey.config.json",
    "azure": "azure.deployments.json",
    "bedrock": "bedrock.models.json",
    "vertex": "vertex.models.json",
    "openai-compatible": "openai-compatible.json",
    "env": "models.env",
    "json": "model-decisions.json",
    "yaml": "model-decisions.out.yaml",
    "code": "model-selector.patch",
}


def apply_adapters(
    decisions: dict[str, Any],
    dest_dir: Path,
    names: list[str] | None = None,
    repo: Path | None = None,
) -> dict[str, str]:
    from model_selector.adapters.code_edit import CodeEditAdapter
    from model_selector.adapters.writers import get_writer

    dest_dir.mkdir(parents=True, exist_ok=True)
    chosen = names or [
        "litellm",
        "openrouter",
        "portkey",
        "azure",
        "bedrock",
        "vertex",
        "openai-compatible",
        "env",
        "json",
        "yaml",
        "code",
    ]
    written: dict[str, str] = {}
    for name in chosen:
        adapter = get_writer(name, repo=repo)
        path = dest_dir / FILENAMES.get(name, f"{name}.out")
        adapter.write(decisions, path)
        written[name] = str(path)
    if repo and "code" in chosen:
        review = CodeEditAdapter(repo=repo).review(decisions)
        review_path = dest_dir / "apply-review.md"
        review_path.write_text(review, encoding="utf-8")
        written["review"] = str(review_path)
    return written
