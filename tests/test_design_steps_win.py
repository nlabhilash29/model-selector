"""Steps written in a design document are used by flow and loop."""

from __future__ import annotations

import json
from pathlib import Path

from model_selector.gates import configure
from model_selector.loop import run_loop
from model_selector.runtime.flow_gates import run_flow
from model_selector.runtime.plugin import is_caseless_draft

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "examples" / "support-ticket-bot" / "model-selector.yaml"

DESIGN = """# Ticket classifier

## Tasks

### classify-ticket
- id: classify-ticket
- task_type: pick_one
- choices: billing, bug, how_to
- question: Classify the ticket as billing, bug, or how-to

Examples:
- input: I was charged twice on my invoice
  expected: billing
- input: The export button crashes the page
  expected: bug
- input: How do I reset my password?
  expected: how_to
"""

DRAFT = """kind: pipeline
id: app
draft: true
units:
- id: app
  steps:
  - {id: classify, text: Model call classify, task_type: pick_one}
"""


def _design(tmp_path: Path) -> Path:
    app = tmp_path / "app"
    app.mkdir()
    (app / "design.md").write_text(DESIGN, encoding="utf-8")
    return app / "design.md"


def _approve(tmp_path: Path) -> None:
    configure(
        flags={"calibration", "flow", "flow-send", "design-send", "plan", "spend", "send", "judge", "round"},
        approver="test",
        audit_path=tmp_path / "approvals.jsonl",
    )


def _manifest_task(out: Path) -> dict:
    tasks = json.loads((out / "evals" / "manifest.json").read_text(encoding="utf-8"))["tasks"]
    assert [task["id"] for task in tasks] == ["classify-ticket"]
    return tasks[0]


def test_flow_keeps_the_declared_labels(tmp_path: Path):
    _approve(tmp_path)
    design = _design(tmp_path)
    out = tmp_path / "flow"
    result = run_flow(design_path=design, example_dir=None, out_dir=out, config_path=CONFIG, offline=True, budget=2.0, logs=[], repo=None, open_pr=False)
    assert result["status"] == "complete"
    assert _manifest_task(out)["choices"] == ["billing", "bug", "how_to"]
    assert (out / "evals" / "classify-ticket.jsonl").read_text(encoding="utf-8").strip()


def test_loop_ignores_a_draft_with_no_cases(tmp_path: Path):
    _approve(tmp_path)
    design = _design(tmp_path)
    (design.parent / "pipeline.yaml").write_text(DRAFT, encoding="utf-8")
    assert is_caseless_draft(design.parent)
    out = tmp_path / "loop"
    run_loop(design, out_dir=out, config_path=CONFIG, offline=True, budget=2.0, approve_plan=True)
    assert _manifest_task(out)["choices"] == ["billing", "bug", "how_to"]
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert any(row.get("n_cases") for row in run["results"])


def test_a_draft_with_cases_is_still_used(tmp_path: Path):
    (tmp_path / "pipeline.yaml").write_text(DRAFT + "cases:\n- {id: c1, task_id: classify, input: x, expected: y}\n", encoding="utf-8")
    assert not is_caseless_draft(tmp_path)


def test_a_draft_covering_the_declared_steps_is_still_used(tmp_path: Path):
    (tmp_path / "pipeline.yaml").write_text(DRAFT, encoding="utf-8")
    assert not is_caseless_draft(tmp_path, ["classify"])
    assert is_caseless_draft(tmp_path, ["classify", "draft-reply"])
