"""Map design-doc tasks onto scanned call sites.

Plan decisions start with empty call_sites. Apply --repo fills them by matching
task ids to file stems and function names, or by an optional mapping file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from model_selector.infer import slugify
from model_selector.runstate import canonical_step_id, steps_match
from model_selector.scanners.scan import scan_repo


def load_mapping(path: Path | None) -> dict[str, Any]:
    if not path:
        return {}
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must be a mapping of task ids to call sites")
    return data.get("tasks") if isinstance(data.get("tasks"), dict) else data


def attach_call_sites(
    decisions: dict[str, Any],
    repo: Path | None,
    mapping: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a copy of decisions with call_sites filled from the repo scan."""
    doc = dict(decisions)
    tasks = [dict(task) for task in doc.get("tasks") or []]
    if not repo:
        doc["tasks"] = tasks
        return doc
    sites = [site.to_dict() for site in scan_repo(Path(repo))]
    mapping = mapping or {}
    used: set[tuple[str, int]] = set()
    for task in tasks:
        evidence = dict(task.get("evidence") or {})
        existing = list(evidence.get("call_sites") or task.get("call_sites") or [])
        if existing:
            evidence["call_sites"] = existing
            task["evidence"] = evidence
            task["call_sites"] = existing
            continue
        matched = _sites_for_task(str(task.get("task_id") or ""), sites, mapping, used)
        for site in matched:
            used.add((str(site.get("file")), int(site.get("line") or 0)))
        evidence["call_sites"] = matched
        task["evidence"] = evidence
        task["call_sites"] = matched
    doc["tasks"] = tasks
    return doc


def attach_sites_to_tasks(tasks: list[Any], repo: Path, mapping: dict[str, Any] | None = None) -> None:
    sites = [site.to_dict() for site in scan_repo(Path(repo))]
    mapping = mapping or {}
    used: set[tuple[str, int]] = set()
    for task in tasks:
        matched = _sites_for_task(str(task.id), sites, mapping, used)
        existing = list(getattr(task, "call_sites", None) or [])
        known = {(str(site.get("file")), int(site.get("line") or 0), str(site.get("repo") or "")) for site in existing}
        for site in matched:
            key = (str(site.get("file")), int(site.get("line") or 0), str(site.get("repo") or ""))
            if key not in known:
                existing.append(site)
        task.call_sites = existing
        matched = existing
        for site in matched:
            used.add((str(site.get("file")), int(site.get("line") or 0)))


def _sites_for_task(
    task_id: str,
    sites: list[dict[str, Any]],
    mapping: dict[str, Any],
    used: set[tuple[str, int]],
) -> list[dict[str, Any]]:
    spec = mapping.get(task_id)
    if spec:
        return _from_mapping_spec(spec, sites)
    wanted = canonical_step_id(task_id) or _norm(task_id)
    tokens = {part for part in wanted.split("-") if part and part not in {"the", "a"}}
    scored: list[tuple[int, dict[str, Any]]] = []
    for site in sites:
        key = (str(site.get("file")), int(site.get("line") or 0))
        if key in used:
            continue
        score = _score_site(wanted, tokens, site)
        if score:
            scored.append((score, site))
    if not scored:
        return []
    best = max(score for score, _ in scored)
    # Keep every site that ties for the best file/function match.
    return [site for score, site in scored if score == best]


def _from_mapping_spec(spec: Any, sites: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(spec, str):
        return [s for s in sites if s.get("file") == spec or Path(str(s.get("file"))).stem == Path(spec).stem]
    if isinstance(spec, dict):
        spec = [spec]
    if not isinstance(spec, list):
        return []
    matched = []
    for item in spec:
        if isinstance(item, str):
            matched.extend(_from_mapping_spec(item, sites))
            continue
        if not isinstance(item, dict):
            continue
        for site in sites:
            if item.get("file") and site.get("file") != item.get("file"):
                continue
            if item.get("line") and int(site.get("line") or 0) != int(item["line"]):
                continue
            if item.get("function") and site.get("function") != item.get("function"):
                continue
            matched.append(site)
    return matched


def _score_site(wanted: str, tokens: set[str], site: dict[str, Any]) -> int:
    stem = _norm(Path(str(site.get("file") or "")).stem)
    func = _norm(str(site.get("enclosing") or site.get("function") or ""))
    score = 0
    if stem == wanted or steps_match(stem, wanted):
        score += 100
    if func == wanted or steps_match(func, wanted):
        score += 90
    if wanted and wanted in stem:
        score += 40
    if wanted and wanted in func:
        score += 35
    stem_tokens = set(stem.split("-"))
    func_tokens = set(func.split("-"))
    score += 8 * len(tokens & stem_tokens)
    score += 10 * len(tokens & func_tokens)
    # Shared verbs: extract_anchors ~ request-anchors, classify_symptom ~ symptom-classify.
    aliases = {
        "extract-anchors": {"request-anchors", "anchors", "anchor-extraction"},
        "classify-symptom": {"symptom-classify"},
        "locate-fault": {"fault-location"},
        "check-fix-policy": {"fix-policy-check"},
        "pick-fix": {"fix-action"},
        "handover-summary": {"handover-summary", "sr-handover-summary"},
    }
    if wanted in aliases.get(func, set()) or func in aliases.get(wanted, set()):
        score += 80
    return score


def _norm(value: str) -> str:
    return slugify(value.replace("_", "-"))
