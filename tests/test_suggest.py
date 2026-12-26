from pathlib import Path

from model_selector.design import parse_design_file
from model_selector.models import TaskSpec
from model_selector.suggest import render_test_plan, suggest_for_tasks

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / "examples" / "acme-itsm" / "design.md"


def test_pick_one_high_volume_suggests_decision_small_and_frontier_ceiling():
    task = TaskSpec(
        id="gateway",
        name="gateway",
        task_type="pick_one",
        volume="high",
        latency_budget_ms=400,
        choices=["Service Request", "Incident"],
    )
    plan = suggest_for_tasks([task], offline=True, live=False)
    suggestions = plan["tasks"][0]["suggestions"]
    classes = [s["candidate"]["class"] for s in suggestions]
    roles = {s["candidate"]["class"]: s["role"] for s in suggestions}
    assert "decision" in classes
    assert classes.count("small") >= 2
    assert "mid" in classes
    assert roles.get("frontier") == "ceiling"
    assert any("ceiling check" in s["why"] for s in suggestions if s["candidate"]["class"] == "frontier")
    assert all(s["priors"]["label"] == "prior-not-measured" for s in suggestions)
    text = render_test_plan(plan)
    assert "priors" in text.lower() or "Priors" in text
    assert "not measurements" in plan["priors_notice"]


def test_diagnosis_suggests_mid_and_frontier_effort():
    task = TaskSpec(id="root", name="root", task_type="diagnosis", reasoning_depth="high", volume="low")
    plan = suggest_for_tasks([task], offline=True, live=False)
    suggestions = plan["tasks"][0]["suggestions"]
    classes = [s["candidate"]["class"] for s in suggestions]
    assert "mid" in classes
    assert classes.count("frontier") >= 1
    efforts = {s["candidate"].get("reasoning_effort") for s in suggestions if s["candidate"]["class"] == "frontier"}
    assert "medium" in efforts or "high" in efforts
    assert any("mixed-signal" in s["why"] or "root-cause" in s["why"] or "depth" in s["why"] for s in suggestions)


def test_design_suggest_covers_example_tasks():
    tasks = parse_design_file(DESIGN)
    plan = suggest_for_tasks(tasks, offline=True, live=False)
    assert {t["task_id"] for t in plan["tasks"]} == {t.id for t in tasks}
