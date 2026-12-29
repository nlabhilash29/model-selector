"""Patched client, JSON mode for bare-option steps, and the summary table."""

from __future__ import annotations

from model_selector.adapters.code_edit import CodeEditAdapter
from model_selector.engine import _candidate_for_call
from model_selector.models import Candidate, TaskSpec
from model_selector.report.render import _scenario_tables

CODE = '''from openai import OpenAI

client = OpenAI()


def classify(text):
    return client.chat.completions.create(model="openai/gpt-4o-mini", messages=[])
'''


def _decisions(provider="openrouter"):
    site = {"file": "app.py", "line": 7, "model": "openai/gpt-4o-mini"}
    pick = {"model": "mistralai/mistral-nemo", "provider": provider, "tier": "small"}
    return {"tasks": [{"task_id": "classify", "pick": pick, "call_sites": [site]}]}


def _patch(tmp_path, code, provider="openrouter"):
    (tmp_path / "app.py").write_text(code, encoding="utf-8")
    adapter = CodeEditAdapter(repo=tmp_path)
    return adapter.render(_decisions(provider)), adapter.review(_decisions(provider))


def test_bare_client_is_pointed_at_openrouter(tmp_path):
    diff, review = _patch(tmp_path, CODE)
    assert '+client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])' in diff
    assert "+import os" in diff
    assert "Set OPENROUTER_API_KEY" in review


def test_client_is_left_alone_when_another_call_stays_put(tmp_path):
    other = CODE + '\n\ndef other():\n    return client.chat.completions.create(model="gpt-4o", messages=[])\n'
    diff, review = _patch(tmp_path, other)
    assert "base_url" not in diff
    assert "The client was not changed" in review


def test_other_gateways_are_not_redirected(tmp_path):
    diff, review = _patch(tmp_path, CODE, provider="litellm")
    assert "openrouter.ai" not in diff
    assert "Before you apply" not in review


def test_json_mode_is_off_for_bare_option_steps():
    cand = Candidate(id="c", tier="small", model="vendor/model", output_mode="json")
    pick = TaskSpec(id="a", name="Classify", task_type="pick_one", choices=["x", "y"])
    asks_json = TaskSpec(id="b", name="Classify", task_type="pick_one", question="Reply as JSON")
    extract = TaskSpec(id="c", name="Pull fields", task_type="extraction")
    assert _candidate_for_call(cand, pick).output_mode == "text"
    assert _candidate_for_call(cand, asks_json).output_mode == "json"
    assert _candidate_for_call(cand, extract).output_mode == "json"


def test_tested_step_is_not_reported_as_simple_rules():
    decision = {"pick": {"model": "vendor/model", "tier": "small"}, "why": "It met the target.", "evidence": {}}
    table = {"scenario_type": "Request", "request": "r", "steps": [{"step": "Look up", "handling": "code", "decision": decision}]}
    text = "\n".join(_scenario_tables([table]))
    assert "Simple rules" not in text
    assert "may not need a model" in text
    table["steps"][0]["decision"] = {}
    assert "Simple rules (no AI)" in "\n".join(_scenario_tables([table]))


def test_table_is_dropped_when_the_step_lists_differ(tmp_path):
    from model_selector.modes import _attach_scenario_tables

    (tmp_path / "pipeline.yaml").write_text(
        "kind: pipeline\nid: bot\nunits:\n- id: bot\n  steps:\n"
        "  - {id: classify, text: Classify, handling: decision, task_type: pick_one, choices: [a, b]}\n"
        "  - {id: lookup-account, text: Look up, handling: code}\n",
        encoding="utf-8",
    )
    differs = {"decisions": [{"task_id": "classify"}, {"task_id": "lookup-resolution"}]}
    _attach_scenario_tables(differs, tmp_path)
    assert "scenario_tables" not in differs
    covered = {"decisions": [{"task_id": "classify"}]}
    _attach_scenario_tables(covered, tmp_path)
    assert covered["scenario_tables"]
