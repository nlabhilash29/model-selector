"""On-disk layout for evals, runs, and decisions."""

from __future__ import annotations

import json
from pathlib import Path

from model_selector.models import EvalCase, TaskSpec


def work_dir(root: Path | None = None) -> Path:
    return (root or Path.cwd()) / ".model-selector"


def write_eval_files(eval_dir: Path, tasks: list[TaskSpec], cases_by_task: dict[str, list[EvalCase]]) -> None:
    from model_selector.privacy import restrict_dir, restrict_file

    restrict_dir(eval_dir)
    manifest = {"version": 1, "tasks": []}
    from model_selector.pii import case_for_sending, fakify_written_case, scrub, scrub_for_sending

    written_sources = {"synthetic", "example", "design", "reasoning-model", "edited"}
    for task in tasks:
        cases = cases_by_task.get(task.id) or []
        task_row = task.to_dict()
        if any(str(c.source or "") in written_sources for c in cases):
            sample = cases[0]
            task_row, _ = fakify_written_case(task_row, sample.expected)
            manifest["tasks"].append(scrub_for_sending(task_row))
        else:
            manifest["tasks"].append(scrub(task_row))
        path = eval_dir / f"{task.id}.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for case in cases_by_task.get(task.id) or []:
                row = case.to_dict()
                if str(case.source or "") in {"real", "log"}:
                    row = scrub(row)
                elif str(case.source or "") == "edited":
                    row["input"], row["expected"] = case_for_sending(case)
                elif str(case.source or "") in {"synthetic", "example", "design", "reasoning-model"}:
                    safe_in, safe_out = fakify_written_case(case.input, case.expected, invented=str(case.source or "") in {"synthetic", "reasoning-model"})
                    row["input"] = safe_in
                    row["expected"] = safe_out
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        restrict_file(path)
    manifest_path = eval_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    restrict_file(manifest_path)


def load_eval_files(eval_dir: Path) -> tuple[list[TaskSpec], dict[str, list[EvalCase]]]:
    manifest_path = eval_dir / "manifest.json"
    tasks: list[TaskSpec] = []
    if manifest_path.exists():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        tasks = [TaskSpec.from_dict(t) for t in data.get("tasks") or []]
    cases_by_task: dict[str, list[EvalCase]] = {}
    for path in sorted(eval_dir.glob("*.jsonl")):
        cases = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                cases.append(EvalCase.from_dict(json.loads(line)))
        task_id = path.stem
        for case in cases:
            if not case.task_id:
                case.task_id = task_id
        cases_by_task[task_id] = cases
        if not any(t.id == task_id for t in tasks):
            from model_selector.runstate import steps_match

            if not any(steps_match(t.id, task_id) for t in tasks):
                tasks.append(TaskSpec(id=task_id, name=task_id, task_type="writing"))
    if tasks:
        from model_selector.runstate import align_cases

        cases_by_task = align_cases(tasks, cases_by_task)
    return tasks, cases_by_task
