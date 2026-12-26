"""Load the synthetic Acme runtime example."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from model_selector.pii import allow_catalog_terms

DEFAULT_EXAMPLE = Path(__file__).resolve().parents[1]


def default_example_dir() -> Path:
    return DEFAULT_EXAMPLE


def _read_yaml(path: Path) -> Any:
    with path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def load_runtime(example_dir: Path | None = None) -> dict[str, Any]:
    base = Path(example_dir) if example_dir else DEFAULT_EXAMPLE
    graph = _read_yaml(base / "context-graph.yaml")
    playbooks = _read_yaml(base / "playbooks.yaml")
    policies = _read_yaml(base / "policies.yaml")
    knowledge = _read_yaml(base / "knowledge.yaml")
    work = _read_yaml(base / "work-context.yaml")
    agents = _read_yaml(base / "agents.yaml")
    scenarios = _read_yaml(base / "scenarios.yaml")
    _allowlist_from_graph(graph, base)
    return {
        "dir": str(base),
        "graph": graph,
        "playbooks": list(playbooks.get("playbooks") or playbooks or []),
        "policies": policies,
        "knowledge": list(knowledge.get("articles") or knowledge or []),
        "work_context": list(work.get("history") or work or []),
        "agents": agents,
        "scenarios": list(scenarios.get("scenarios") or scenarios or []),
    }


def _allowlist_from_graph(graph: dict[str, Any], base: Path) -> None:
    """Allow names that appear in this example's own files. No product list is hardcoded."""
    terms: list[str] = []
    allow_path = base / "allowlist.yaml"
    if allow_path.exists():
        data = _read_yaml(allow_path)
        if isinstance(data, dict):
            terms.extend(str(t) for t in data.get("terms") or [])
        elif isinstance(data, list):
            terms.extend(str(t) for t in data)
    for key in ("applications", "groups", "sites", "services", "devices", "accounts"):
        for row in graph.get(key) or []:
            if isinstance(row, dict) and row.get("name"):
                terms.append(str(row["name"]))
            for alias in (row.get("aliases") or []) if isinstance(row, dict) else []:
                terms.append(str(alias))
    # Synthetic person names are catalog terms for this sample. Keep full names,
    # first names, and ids readable so a request such as "Jordan needs access"
    # is not rewritten to "[NAME] needs access".
    for row in graph.get("persons") or []:
        if not isinstance(row, dict):
            continue
        name = str(row.get("name") or "").strip()
        if name:
            terms.append(name)
            terms.append(name.split(" ")[0])
        if row.get("id"):
            terms.append(str(row["id"]))
        for alias in row.get("aliases") or []:
            terms.append(str(alias))
    allow_catalog_terms(terms)
