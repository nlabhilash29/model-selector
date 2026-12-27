"""Generic pipeline runner. Steps come from the user's pipeline.yaml."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from model_selector.graders.registry import grade
from model_selector.models import Candidate, EvalCase, TaskSpec
from model_selector.pricing import estimate_call_cost
from model_selector.providers.base import get_provider, render_prompt
from model_selector.runtime.calibration import (
    build_calibration,
    load_calibration,
    render_calibration,
    units_from_app,
    unapproved_steps,
)


class CalibrationRequired(RuntimeError):
    pass


class GenericPipeline:
    def __init__(self, root: Path, cases_path: Path | None = None) -> None:
        self.root = Path(root)
        self.cases_path = Path(cases_path) if cases_path else None
        self.doc = yaml.safe_load((self.root / "pipeline.yaml").read_text(encoding="utf-8")) or {}

    def units(self) -> list[dict[str, Any]]:
        return units_from_app(self.doc)

    def tasks(self) -> list[TaskSpec]:
        tasks = []
        approved = _approved_handling(self.root)
        for unit in self.units():
            for step in unit.get("steps") or []:
                handling = approved.get(str(step.get("id"))) or step.get("handling") or "small"
                if str(handling) == "code":
                    continue
                task_type = str(step.get("task_type") or _infer_step_type(step))
                if handling == "decision" and task_type in {"writing", "summarization"}:
                    task_type = _infer_step_type(step)
                    if task_type in {"writing", "summarization"}:
                        task_type = "pick_one"
                elif handling == "frontier" and task_type == "writing":
                    task_type = "diagnosis"
                tasks.append(
                    TaskSpec(
                        id=str(step["id"]),
                        name=str(step.get("name") or step["id"]),
                        task_type=task_type,
                        question=str(step.get("text") or step["id"]),
                        choices=list(step.get("choices") or []),
                        fields=list(step.get("fields") or []),
                        fallback=str(step.get("fallback") or ""),
                        custom={"handling": handling},
                    )
                )
        return tasks

    def cases(self) -> dict[str, list[EvalCase]]:
        by_task: dict[str, list[EvalCase]] = {t.id: [] for t in self.tasks()}
        from model_selector.runstate import resolve_logged_step as resolve_step_id

        known = set(by_task)
        rows = list(self.doc.get("cases") or [])
        side = self.cases_path
        if side is not None and Path(side).exists():
            rows = [json.loads(line) for line in Path(side).read_text(encoding="utf-8").splitlines() if line.strip()]
        for row in rows:
            task_id = resolve_step_id(str(row.get("task_id") or ""), known) or str(row.get("task_id") or "")
            if task_id not in by_task:
                continue
            by_task[task_id].append(
                EvalCase(
                    id=str(row.get("id") or f"{task_id}-{len(by_task[task_id])}"),
                    task_id=task_id,
                    input=row.get("input"),
                    expected=row.get("expected"),
                    source="example",
                )
            )
        return by_task

    def dry_run(self, *, offline: bool) -> dict[str, Any]:
        stored = load_calibration(self.root / "calibration.yaml")
        calibration = build_calibration(self.units(), stored)
        cases = self.cases()
        steps = []
        total = 0.0
        model = "mock-small" if offline else ""
        for task in self.tasks():
            n = len(cases.get(task.id) or [])
            unit = estimate_call_cost(Candidate(id="est", tier="small", model=model, provider="mock" if offline else "litellm"), 400, 80)
            cost = round(n * unit, 6)
            total += cost
            steps.append({"task_id": task.id, "cases": n, "estimated_cost_usd": cost, "target": task.quality_bar})
        return {
            "calibration": calibration,
            "calibration_text": render_calibration(calibration),
            "plan": steps,
            "estimated_cost_usd": round(total, 6),
            "offline": offline,
        }

    def scenario_types(self) -> list[dict[str, Any]]:
        cases = self.cases()
        request = _request_text(self.root, cases)
        approved = _approved_handling(self.root)
        steps = []
        for unit in self.units():
            for step in unit.get("steps") or []:
                handling = str(approved.get(str(step.get("id"))) or step.get("handling") or "small")
                steps.append(
                    {
                        "id": step.get("id"),
                        "task_id": None if handling == "code" else step.get("id"),
                        "handling": handling,
                        "purpose": str(step.get("text") or step.get("id")),
                    }
                )
        return [{"scenario_type": str(self.doc.get("title") or self.doc.get("id") or "Request"), "request": request, "steps": steps}]

    def run(self, *, offline: bool, out_dir: Path | None, require_calibration: bool) -> dict[str, Any]:
        plan = self.dry_run(offline=offline)
        missing = unapproved_steps(plan["calibration"])
        if require_calibration and missing:
            raise CalibrationRequired("Unapproved calibration steps are not run: " + ", ".join(missing[:12]))
        provider = get_provider("mock" if offline else None, offline=offline)
        tasks = {t.id: t for t in self.tasks()}
        per_step = {}
        for task_id, task in tasks.items():
            if not offline:
                raise RuntimeError(
                    "A live runtime run needs a model and provider on each step. Nothing is chosen for you."
                )
            cand = Candidate(
                id="offline",
                tier="small",
                model="mock-small",
                provider="mock",
            )
            scores = []
            for case in self.cases().get(task_id) or []:
                if cand.tier in {"decision"}:
                    output = provider.decide(cand, task, case.input)
                else:
                    output = provider.complete(cand, task, case.input, render_prompt(task, case.input))
                scores.append(grade(task, case, output).score)
            per_step[task_id] = {
                "accuracy": round(sum(scores) / len(scores), 4) if scores else None,
                "n": len(scores),
                "target": task.quality_bar,
            }
        report = {
            "kind": "pipeline",
            "units": [u.get("id") for u in self.units()],
            "per_step": per_step,
            "code_steps": [
                step.get("id")
                for unit in self.units()
                for step in unit.get("steps") or []
                if str(step.get("handling") or "code") == "code"
            ],
        }
        if out_dir:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "runtime-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            (out_dir / "runtime-report.md").write_text(_render(report), encoding="utf-8")
        return report


def _approved_handling(root: Path) -> dict[str, str]:
    path = root / "calibration.yaml"
    if not path.exists():
        return {}
    stored = load_calibration(path)
    found: dict[str, str] = {}
    for units in (stored.get("groups") or {}).values():
        for unit in units:
            for step in unit.get("steps") or []:
                if step.get("id") and step.get("handling"):
                    found[str(step["id"])] = str(step["handling"])
    return found


def _infer_step_type(step: dict[str, Any]) -> str:
    from model_selector.infer import infer_task_type

    return infer_task_type(f"{step.get('id') or ''} {step.get('text') or ''} {step.get('prompt_file') or ''}")


def _request_text(root: Path, cases: dict[str, list[EvalCase]]) -> str:
    """Label the report from this run's cases. Never open repository logs."""
    del root
    for rows in cases.values():
        for case in rows:
            found = _request_from_value(case.input)
            if found:
                return found
    return ""


def _request_from_value(raw: Any) -> str:
    if isinstance(raw, str):
        text = raw.strip()
        if text.startswith("{") and text.endswith("}"):
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                return text if " " in text else ""
            return _request_from_value(parsed)
        return _scrubbed_request(text) if text and not text.startswith("{") else ""
    if not isinstance(raw, dict):
        return ""
    for key in ("text", "message", "query", "request"):
        value = raw.get(key)
        if isinstance(value, str) and value.strip():
            return _scrubbed_request(value.strip())
    ticket = raw.get("ticket")
    if ticket is not None:
        found = _request_from_value(ticket)
        if found:
            return found
    return ""


def _scrubbed_request(text: str) -> str:
    from model_selector.pii import scrub

    cleaned = scrub(text)
    return cleaned if isinstance(cleaned, str) else str(cleaned)


def _render(report: dict[str, Any]) -> str:
    lines = ["# Pipeline run", "", f"- Units: {', '.join(report.get('units') or [])}", ""]
    for task_id, row in (report.get("per_step") or {}).items():
        lines.append(f"- {task_id}: accuracy {row.get('accuracy')} (n={row.get('n')})")
    lines.append("")
    lines.append("Code steps: " + ", ".join(report.get("code_steps") or []))
    return "\n".join(lines) + "\n"
