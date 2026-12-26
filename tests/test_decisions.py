from pathlib import Path

from model_selector.decisions import read_decisions, write_decisions
from model_selector.models import TaskDecision


def test_round_trip(tmp_path: Path):
    decision = TaskDecision(
        task_id="gateway-classify",
        task_type="pick_one",
        pick={"model": "mock-decision", "tier": "decision", "candidate_id": "decision"},
        fallback={"tier": "llm", "model": "mock-llm", "when": {"confidence_below": 0.6}},
        why="decision cleared the bar",
        evidence={"pick_quality": 0.96},
        config_snippet="model: mock-decision\n",
    )
    path = tmp_path / "model-decisions.yaml"
    write_decisions(path, [decision], weights={"quality": 0.5}, quality_bar=0.85)
    doc = read_decisions(path)
    assert doc["version"] == 1
    assert doc["kind"] == "model-decisions"
    assert doc["tasks"][0]["task_id"] == "gateway-classify"
    assert doc["tasks"][0]["pick"]["tier"] == "decision"


def test_rejects_unknown_version(tmp_path: Path):
    path = tmp_path / "model-decisions.yaml"
    path.write_text("version: 99\nkind: model-decisions\ntasks: []\n", encoding="utf-8")
    try:
        read_decisions(path)
        assert False, "expected version error"
    except ValueError as exc:
        assert "version" in str(exc)
