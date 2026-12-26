from pathlib import Path

from model_selector.budget import BudgetExceeded, enforce_budget, estimate_run
from model_selector.config import candidates_from_config, load_config
from model_selector.design import parse_design_file
from model_selector.models import EvalCase, TaskSpec
from model_selector.providers.decisions_api import build_questions, parse_decision_response

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / "examples" / "acme-itsm" / "design.md"


def test_design_infers_six_tasks():
    tasks = parse_design_file(DESIGN)
    ids = [t.id for t in tasks]
    assert ids == [
        "gateway-classify",
        "policy-check",
        "playbook-rank",
        "anchor-extraction",
        "handover-summary",
        "root-cause",
    ]
    by_id = {t.id: t for t in tasks}
    assert by_id["gateway-classify"].task_type == "pick_one"
    assert by_id["policy-check"].task_type == "yes_no"
    assert by_id["playbook-rank"].task_type == "rank"
    assert "code" in by_id["gateway-classify"].suggested_tiers
    assert by_id["root-cause"].task_type == "diagnosis"


def test_budget_cap_blocks_before_calls():
    cfg = load_config(Path(__file__).resolve().parents[1] / "examples" / "acme-itsm" / "model-selector.yaml", offline=False)
    assert cfg.get("candidates") == []
    tasks = [TaskSpec(id="t", name="t", task_type="diagnosis", suggested_tiers=["frontier"])]
    cases = {"t": [EvalCase(id="c", task_id="t", input="x", expected="y")]}
    cand = candidates_from_config({"candidates": [{"id": "f", "tier": "frontier", "model": "user/model", "provider": "litellm"}]})
    plan = estimate_run(tasks, cases, cand, repeats=3, cap_usd=0.0, judge_model="mock-judge")
    try:
        enforce_budget(plan)
        assert False
    except BudgetExceeded as exc:
        assert "No paid calls" in str(exc)


def test_decision_question_shapes():
    yes = TaskSpec(id="p", name="p", task_type="yes_no", question="Is this allowed?")
    q = build_questions(yes)
    assert q["decision"]["type"] == "noul"
    pick = TaskSpec(id="g", name="g", task_type="pick_one", choices=["Incident", "Service Request"])
    q = build_questions(pick)
    assert q["decision"]["type"] == "choice"
    parsed = parse_decision_response(
        pick,
        {
            "answers": {
                "decision": {
                    "type": "choice",
                    "choice": "Incident",
                    "probabilities": {"Incident": 0.9, "Service Request": 0.1},
                    "confidence": 0.9,
                }
            },
            "usage": {"input_tokens": 10, "output_tokens": 0, "cost": 0.00001},
        },
        12.0,
    )
    assert parsed.parsed["choice"] == "Incident"
    assert parsed.confidence == 0.9
