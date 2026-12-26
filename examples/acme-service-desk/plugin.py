"""Plugin entry for the Acme service desk sample. The core loads this file; it does not import it."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from model_selector.models import EvalCase, TaskSpec
from model_selector.runtime.calibration import build_calibration, load_calibration, render_calibration


def create_plugin(root: Path) -> "ServiceDeskPlugin":
    root = Path(root)
    sim_parent = str(root)
    if sim_parent not in sys.path:
        sys.path.insert(0, sim_parent)
    return ServiceDeskPlugin(root)


class ServiceDeskPlugin:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        from sim.cases import cases_from_runtime
        from sim.decisions import runtime_tasks
        from sim.load import load_runtime
        from sim.simulator import dry_run_plan, run_runtime

        self._load = load_runtime
        self._tasks = runtime_tasks
        self._cases = cases_from_runtime
        self._dry = dry_run_plan
        self._run = run_runtime

    def units(self) -> list[dict[str, Any]]:
        return list(self._load(self.root)["playbooks"])

    def tasks(self) -> list[TaskSpec]:
        self._load(self.root)
        return self._tasks()

    def cases(self) -> dict[str, list[EvalCase]]:
        return self._cases(self._load(self.root))

    def dry_run(self, *, offline: bool) -> dict[str, Any]:
        plan = self._dry(self.root, offline=offline)
        if "calibration_text" not in plan:
            stored = load_calibration(self.root / "calibration.yaml")
            plan["calibration_text"] = render_calibration(build_calibration(self.units(), stored))
        return plan

    def run(self, *, offline: bool, out_dir: Path | None, require_calibration: bool) -> dict[str, Any]:
        return self._run(self.root, offline=offline, out_dir=out_dir, require_calibration=require_calibration)

    def scenario_types(self) -> list[dict[str, Any]]:
        """One representative request per scenario type, with the full step list."""
        bundle = self._load(self.root)
        playbooks = {p.get("id"): p for p in bundle.get("playbooks") or []}
        return [
            _scenario_type(
                "Service request",
                "I need admin access to Figma",
                playbooks.get("figma-admin-access") or {},
                incident=False,
            ),
            _scenario_type(
                "Incident",
                "My laptop is slow",
                playbooks.get("laptop-disk-cache") or {},
                incident=True,
            ),
            _scenario_type(
                "Knowledge question",
                "How do I reset MFA?",
                {},
                incident=False,
                knowledge=True,
            ),
        ]


def _scenario_type(label: str, request: str, playbook: dict[str, Any], *, incident: bool, knowledge: bool = False) -> dict[str, Any]:
    steps = [
        {"id": "request-classify", "task_id": "request-classify", "purpose": "Decide whether {request} is a service request or an incident"},
        {"id": "anchors", "task_id": "anchor-extract", "purpose": "Extract the person, app, and device named in {request}"},
        {"id": "knowledge", "task_id": "knowledge-enough", "purpose": "Decide whether Knowledge can answer {request}, or a playbook must run"},
        {"id": "playbook", "task_id": "playbook-rank", "purpose": "Rank the playbooks that could handle {request}"},
        {"id": "facts", "handling": "code", "purpose": "Read the facts needed to carry out {request}"},
        {"id": "policy", "task_id": "policy-fuzzy", "purpose": "Apply the policy for {request}"},
    ]
    if knowledge:
        steps.append({"id": "answer", "task_id": "knowledge-answer", "purpose": "Write the Knowledge answer for {request}"})
    elif incident:
        steps.append({"id": "diagnose", "task_id": "root-cause", "purpose": "Diagnose the cause of {subject}"})
        steps.append({"id": "act", "handling": "code", "purpose": "Carry out the fix for {subject}"})
    else:
        steps.append({"id": "invoke", "task_id": "access-group", "purpose": "Pick the group that grants {subject}, and add the user to it"})
        steps.append({"id": "install", "handling": "code", "purpose": "Install {subject}, only if the laptop is compliant"})
    for playbook_step in playbook.get("steps") or []:
        steps.append(
            {
                "id": f"playbook-{playbook_step.get('id')}",
                "handling": "code",
                "purpose": str(playbook_step.get("text") or playbook_step.get("id")),
            }
        )
    steps.extend(
        [
            {"id": "errors", "task_id": "error-category", "purpose": "Map any error from carrying out {request} to a known category"},
            {"id": "done", "task_id": "dod-diagnose", "purpose": "Check whether {request} is done, and diagnose it if it is not"},
            {"id": "handover", "task_id": "handover-summary", "purpose": "Write the handover summary if {request} is still unresolved"},
        ]
    )
    return {"scenario_type": label, "request": request, "steps": steps}
