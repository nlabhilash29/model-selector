from __future__ import annotations

from types import SimpleNamespace

from model_selector.engine import _require_enough_cases
from model_selector.graders.registry import grade, rescore_extraction, reworded_fields
from model_selector.models import EvalCase, ModelOutput, TaskDecision, TaskSpec


def _decision():
    return TaskDecision(
        task_id="t",
        task_type="classification",
        pick={"candidate_id": "c", "model": "vendor/m", "tier": "small"},
        fallback={"model": "vendor/n"},
        why="met the target",
        evidence={"candidates": [{"candidate_id": "c", "quality": 1.0}]},
    )


def test_no_model_is_recommended_from_two_cases():
    decision = _decision()
    _require_enough_cases(decision, 2)
    assert decision.pick["model"] is None and decision.fallback["model"] is None
    assert decision.evidence["too_few_cases"] and "vendor/m" in decision.why


def test_three_cases_are_enough():
    decision = _decision()
    _require_enough_cases(decision, 3)
    assert decision.pick["model"] == "vendor/m"


def _extraction(expected, answered):
    task = TaskSpec(id="e", name="Extract", task_type="extraction")
    case = EvalCase(id="1", task_id="e", input="x", expected=expected, source="synthetic")
    import json

    return grade(task, case, ModelOutput(text=json.dumps(answered)))


def test_only_reworded_text_fields_go_to_the_judge():
    score = _extraction(
        {"person": "Maya", "goal": "manage the design library", "app": "Figma", "when": "09:00 today"},
        {"person": "Mia", "goal": "look after the design system", "app": "Figma", "when": "9am today"},
    )
    assert list(reworded_fields(score)) == ["goal"]


def test_judge_agreement_raises_the_score_and_a_bad_reply_changes_nothing():
    score = _extraction({"app": "Figma", "goal": "manage the design library"}, {"app": "Figma", "goal": "run the design library"})
    fields = reworded_fields(score)
    assert rescore_extraction(score, fields, '{"same":[true]}').passed
    assert rescore_extraction(score, fields, '{"same":[false]}').score == score.score
    assert rescore_extraction(score, fields, "nonsense").score == score.score


def test_the_judge_is_priced_at_its_listed_price(monkeypatch):
    from model_selector import budget

    monkeypatch.setattr(budget, "_listed_price", lambda model: (0.1, 0.4))
    judge = budget._judge_candidate("vendor/cheap")
    assert (judge.input_cost_per_mtok, judge.output_cost_per_mtok) == (0.1, 0.4)


def test_fit_keeps_three_cases_by_dropping_models(monkeypatch):
    from model_selector import modes

    tasks = [SimpleNamespace(id="a")]
    plan = {"tasks": [{"task_id": "a", "suggestions": ["x", "y", "z"]}]}
    cases = {"a": list(range(10))}
    monkeypatch.setattr(modes, "_cheaper_plan", lambda cfg, t, p, c, keep=2: ({"a": ["x", "y"][:keep]}, 0.1))
    sizes = {3: (1, 0.05), 2: (2, 0.05), 1: (5, 0.05)}
    monkeypatch.setattr(modes, "_cases_that_fit", lambda cfg, t, p, c: sizes[len(p["tasks"][0]["suggestions"])])
    assert modes._fit_plan({"budget_usd": 0.05}, tasks, plan, cases) == (5, 0.05, {"a": ["x"]})
    sizes[1] = (2, 0.05)
    assert modes._fit_plan({"budget_usd": 0.05}, tasks, plan, cases)[0] == 2


def test_headings_and_product_names_are_not_taken_for_people():
    from model_selector.pii import scrub_text

    for text in (
        "New Hire", "Next Step", "Actions Taken", "Current Status", "Key Findings",
        "Recommended Fix", "Please Reset", "Google Analytics", "Active Directory", "Adobe Photoshop",
    ):
        assert scrub_text(text) == text, text


def test_people_are_still_removed():
    from model_selector.pii import scrub_text

    for name in ("Sarah Connor", "Priya Sharma", "Jordan Lee", "Grace Hopper", "Wei Zhang"):
        assert scrub_text(f"{name} asked for access") == "[NAME] asked for access", name


def test_a_real_run_is_not_padded_with_copies(monkeypatch):
    from model_selector import modes

    task = TaskSpec(id="c", name="Classify", task_type="pick_one", choices=["a", "b"])
    cases = [EvalCase(id=str(i), task_id="c", input=f"message {i}", expected="a", source="synthetic") for i in range(2)]
    monkeypatch.setattr(modes, "_more_cases_from_model", lambda task, cfg: [EvalCase(id="x", task_id="c", input="another", expected="b", source="synthetic"), cases[0]])
    cfg = {"provider": "openrouter", "reasoning_model": "v/m", "cases_per_step": 10}
    out = modes._fill_to_cases_per_step([task], {"c": list(cases)}, cfg)
    assert [case.input for case in out["c"]] == ["message 0", "message 1", "another"]


def test_a_persons_own_cases_are_tested_as_they_are(monkeypatch):
    from model_selector import modes

    task = TaskSpec(id="c", name="Classify", task_type="pick_one", choices=["a", "b"])
    cases = [EvalCase(id="1", task_id="c", input="mine", expected="a", source="file")]
    monkeypatch.setattr(modes, "_more_cases_from_model", lambda *a: (_ for _ in ()).throw(AssertionError("not asked")))
    cfg = {"provider": "openrouter", "reasoning_model": "v/m"}
    assert len(modes._fill_to_cases_per_step([task], {"c": cases}, cfg)["c"]) == 1



def test_anthropic_retries_without_a_rejected_setting(monkeypatch):
    from model_selector.models import Candidate
    from model_selector.providers import hosts

    sent = []

    def fake_post(url, headers, body):
        sent.append(dict(body))
        if "temperature" in body:
            raise RuntimeError("HTTP 400 unsupported temperature")
        return {"content": [{"type": "text", "text": "ok"}], "usage": {}}

    monkeypatch.setattr(hosts, "post_json", fake_post)
    plugin = hosts.AnthropicPlugin.__new__(hosts.AnthropicPlugin)
    monkeypatch.setattr(plugin, "_headers", lambda: {}, raising=False)
    monkeypatch.setattr(plugin, "_prompt", lambda text: text, raising=False)
    cand = Candidate(id="c", tier="small", model="claude-x", provider="anthropic", temperature=0.0)
    out = plugin.complete(cand, TaskSpec(id="t", name="t", task_type="writing"), "", "hi")
    assert out.text == "ok" and "temperature" not in sent[-1] and sent[-1]["max_tokens"]


def test_the_default_judge_is_small():
    from model_selector.modes import _default_judge

    assert _default_judge({"reasoning_provider": "openrouter", "reasoning_model": "anthropic/claude-sonnet-5.6"}).endswith("haiku-4.5")
    assert _default_judge({"reasoning_provider": "anthropic"}) == "claude-haiku-4-5"
    assert _default_judge({"reasoning_provider": "litellm", "reasoning_model": "my-model"}) == "my-model"


def test_a_call_that_never_finishes_is_given_up(monkeypatch):
    import time

    from model_selector.providers import http_util

    monkeypatch.setattr(http_util, "_send", lambda *a, **k: time.sleep(5))
    started = time.monotonic()
    try:
        http_util._send_within(0.2, "POST", "u", {}, 0.1)
    except http_util._TooSlow:
        pass
    else:
        raise AssertionError("expected to give up")
    assert time.monotonic() - started < 2


def test_an_empty_answer_retry_turns_thinking_off_for_deepseek():
    from model_selector.engine import _with_more_room
    from model_selector.models import Candidate

    deepseek = Candidate(id="d", tier="small", model="deepseek/deepseek-v4.1-flash", provider="openrouter", max_tokens=1024)
    other = Candidate(id="o", tier="small", model="vendor/m", provider="openrouter", max_tokens=1024)
    assert _with_more_room(deepseek).reasoning_effort == "none"
    assert _with_more_room(other).reasoning_effort == "low"
