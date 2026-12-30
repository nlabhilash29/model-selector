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


def test_choices_from_a_design_file_are_the_allowed_answers():
    from model_selector.case_format import case_fits, step_format

    fmt = step_format(TaskSpec(id="c", name="Classify", task_type="pick_one", choices=["billing", "bug"], question="Classify the ticket"))
    assert fmt["labels"] == ["billing", "bug"]
    assert not case_fits("Account Access", fmt)


def test_your_examples_are_kept_beside_written_ones():
    from model_selector.modes import _apply_suggested_cases

    task = TaskSpec(id="c", name="Classify", task_type="pick_one", choices=["billing", "bug"])
    mine = EvalCase(id="m", task_id="c", input="charged twice", expected="billing", source="example")
    cfg = {"_suggested_cases": {"c": [{"input": "it crashes", "expected": "bug"}, {"input": "Charged twice", "expected": "bug"}]}}
    out = _apply_suggested_cases([task], {"c": [mine]}, cfg)
    assert [case.input for case in out["c"]] == ["charged twice", "it crashes"]


def test_written_cases_do_not_expect_a_removed_email():
    from model_selector.pii import fakify_written_case

    case, expected = fakify_written_case("Write to sam@example.com", {"email": "sam@example.com"})
    assert "sam@" not in case and expected == {"email": "[EMAIL]"}


def test_the_plan_path_also_hides_contacts_in_written_cases(monkeypatch):
    from model_selector import modes

    monkeypatch.setattr(modes, "_more_cases_from_model", lambda *a: [])
    task = TaskSpec(id="p", name="Pull details", task_type="extraction")
    case = EvalCase(id="1", task_id="p", input="Mail sam@example.com", expected={"email": "sam@example.com"}, source="synthetic")
    out = modes._fill_to_cases_per_step([task], {"p": [case]}, {"provider": "anthropic", "reasoning_model": "m"})
    assert out["p"][0].expected == {"email": "[EMAIL]"}


def test_a_name_after_an_ordinary_word_is_removed_whole():
    from model_selector.pii import redact_real_case, scrub_text

    for before in ("Hi", "User", "Manager", "Please", "Assigned", "Summary\n", "Contact"):
        out = scrub_text(f"{before} Priya Sharma called")
        assert "Priya" not in out and "Sharma" not in out, before
    assert "Short" not in scrub_text("Martin Short called") and "Key" not in scrub_text("Ticket from Alicia Key")
    headings = "Key Points\nShort Answer"
    assert scrub_text(headings) == headings
    safe, expected = redact_real_case("Hi Priya Sharma, from John Smith", {"who": "Priya Sharma"})
    assert safe == "Hi Person_1, from Person_2"
    assert expected == {"who": "Person_1"}


def test_real_names_in_your_own_examples_are_replaced():
    from model_selector.pii import fakify_written_case

    case, expected = fakify_written_case("Ticket from John Smith. Contact Jane Doe.", {"who": "John Smith"})
    assert not any(part in case for part in ("John", "Smith", "Jane", "Doe"))
    assert expected["who"] in case


class _Provider:
    def __init__(self, answer='{"a": "v"}'):
        self.answer, self.calls = answer, []

    def complete(self, candidate, task, case_input, prompt):
        self.calls.append(candidate)
        text = self.answer(candidate, case_input) if callable(self.answer) else self.answer
        cost = 0.01 if "big" in candidate.model else 0.001
        return ModelOutput(text=text, cost_usd=cost, cost_reported=True, latency_ms=10, input_tokens=5, output_tokens=5)


def _live(monkeypatch, tmp_path, tasks, cases, provider, *, models=("vendor/m",), **extra):
    """run_eval as a real run, with a stand-in provider and no network."""
    from model_selector import callguard, engine, gates
    from model_selector.models import Candidate

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-not-real")
    monkeypatch.setattr("model_selector.modelcheck.filter_listed_candidates", lambda group, offline=False: (group, []))
    callguard.reset_calls()
    gates.configure(flags={"plan", "send", "spend", "judge"})
    for gate in ("plan", "send", "spend", "judge"):
        callguard.record_approval(gate)
    cfg = {
        "budget_usd": 5.0, "provider": "openrouter", "checkpoint_path": str(tmp_path / "c.json"),
        "targets": {"default": {"accuracy": 0.8, "latency_ms": 2000}}, **extra,
    }
    by_task = None
    if "candidates" not in cfg:
        by_task = {t.id: [Candidate(id=f"{t.id}:{m}", tier="small", model=m, provider="openrouter") for m in models] for t in tasks}
    try:
        return engine.run_eval(tasks, cases, cfg, offline=False, provider=provider, candidates_by_task=by_task, confirm_yes=True)
    finally:
        callguard.reset_calls()
        gates.configure()


def _cases(task_id, n, expected="yes"):
    return [EvalCase(id=f"{task_id}{i}", task_id=task_id, input=f"x{i}", expected=expected, source="synthetic") for i in range(n)]


def _label_task(task_id="t"):
    return TaskSpec(id=task_id, name=task_id, task_type="pick_one", choices=["yes", "no"], quality_bar=0.8)


def test_extraction_runs_without_a_judge_model(monkeypatch, tmp_path):
    row = {"id": "m", "tier": "small", "model": "vendor/m", "provider": "openrouter"}
    task = TaskSpec(id="t", name="t", task_type="extraction", quality_bar=0.8)
    run = _live(monkeypatch, tmp_path, [task], {"t": _cases("t", 4, {"a": "v"})}, _Provider(), candidates=[row])
    assert run["decisions"][0]["pick"]["model"] == "vendor/m"


def test_saved_scores_are_dropped_when_what_they_measured_changes(monkeypatch, tmp_path):
    provider = _Provider("yes")
    run = _live(monkeypatch, tmp_path, [_label_task()], {"t": _cases("t", 2)}, provider)
    assert run["decisions"][0]["pick"]["model"] is None
    run = _live(monkeypatch, tmp_path, [_label_task()], {"t": _cases("t", 5)}, provider)
    assert len(provider.calls) == 7 and run["decisions"][0]["pick"]["model"] == "vendor/m"
    _live(monkeypatch, tmp_path, [_label_task()], {"t": _cases("t", 5)}, provider)
    assert len(provider.calls) == 7  # nothing changed, so nothing is paid for again
    changed = _label_task()
    changed.prompt = "Answer differently"
    _live(monkeypatch, tmp_path, [changed], {"t": _cases("t", 5)}, provider)
    assert len(provider.calls) == 12


def test_a_failed_model_is_tried_again_on_the_next_run(monkeypatch, tmp_path):
    class Broken(_Provider):
        def complete(self, *args):
            super().complete(*args)
            return ModelOutput(error="provider returned HTTP 402")

    _live(monkeypatch, tmp_path, [_label_task()], {"t": _cases("t", 4)}, Broken())
    run = _live(monkeypatch, tmp_path, [_label_task()], {"t": _cases("t", 4)}, _Provider("yes"))
    assert run["decisions"][0]["pick"]["model"] == "vendor/m"


def test_a_cost_limit_does_not_bring_back_a_cleared_pick(monkeypatch, tmp_path):
    answer = lambda cand, text: "yes" if "big" in cand.model or text != "x4" else "no"  # noqa: E731
    run = _live(
        monkeypatch, tmp_path, [_label_task("a"), _label_task("b")], {"a": _cases("a", 2), "b": _cases("b", 5)}, _Provider(answer),
        models=("vendor/big", "vendor/tiny"), per_run_cost_limit_usd=0.005,
        ranking={"priority": "accuracy", "limits": {"accuracy": "must_meet", "cost": "must_meet", "latency": "preferred"}},
    )
    picks = {row["task_id"]: row["pick"]["model"] for row in run["decisions"]}
    assert picks == {"a": None, "b": "vendor/tiny"}


def _planning(monkeypatch, provider, model, reply):
    from model_selector import callguard
    from model_selector.providers import registry
    from model_selector.reasoner import ProviderReasoner

    sent = []

    class Plugin:
        def complete(self, *args):
            sent.append(args)
            return reply

    monkeypatch.setattr(registry, "_plugin_for", lambda candidate: Plugin())
    callguard.reset_calls()
    callguard.record_approval("flow-send")
    callguard.set_spend_cap(5)
    try:
        ProviderReasoner(model=model, provider=provider, cfg={})._complete_json("x", purpose="candidate suggestion")
    except RuntimeError:
        pass
    spent = callguard.spent_usd()
    callguard.reset_calls()
    return len(sent), spent


def test_a_timed_out_planning_call_is_counted_and_not_sent_twice(monkeypatch):
    sent, spent = _planning(monkeypatch, "openrouter", "anthropic/claude-haiku-4.5", ModelOutput(error="took longer than 120 seconds"))
    assert sent == 1 and spent > 0.01


def test_a_direct_provider_call_counts_against_the_budget(monkeypatch):
    reply = ModelOutput(text='{"a": 1}', input_tokens=100_000, output_tokens=8_000)
    assert _planning(monkeypatch, "anthropic", "claude-opus-4-5", reply)[1] >= 0.7


def test_a_long_timeout_is_not_read_as_a_rejected_request():
    from model_selector.providers.params import looks_like_unsupported_param

    assert not looks_like_unsupported_param("took longer than 400 seconds")
    assert looks_like_unsupported_param("provider returned HTTP 400")


def test_direct_anthropic_marks_with_another_claude_and_keeps_your_choice():
    from model_selector.engine import _direct_anthropic_judge as judge

    cfg = {"provider": "anthropic", "judge_model": "claude-haiku-4-5"}
    assert judge(cfg, "claude-sonnet-4-6") == "claude-haiku-4-5"
    assert judge(cfg, "anthropic/claude-haiku-4.5") == "claude-sonnet-4-6"
    assert judge({**cfg, "judge_model": "claude-opus-4-5"}, "claude-haiku-4-5") == "claude-opus-4-5"
    assert judge({**cfg, "provider": "openrouter"}, "claude-haiku-4-5") is None


def test_direct_anthropic_field_check_stays_on_anthropic():
    from model_selector.budget import SpendTracker
    from model_selector.engine import _check_field_wording
    from model_selector import callguard

    task = TaskSpec(id="e", name="Extract", task_type="extraction")
    score = _extraction({"app": "Figma", "goal": "manage the design library"}, {"app": "Figma", "goal": "run the design library"})
    provider = _Provider('{"same":[true]}')
    callguard.reset_calls()
    for gate in ("plan", "spend"):
        callguard.record_approval(gate)
    cfg = {"provider": "anthropic", "judge_model": "claude-haiku-4-5"}
    out = _check_field_wording(task, None, None, score, provider, cfg, tracker=SpendTracker(1), candidate_model="anthropic/claude-sonnet-4.6")
    callguard.reset_calls()
    assert provider.calls[0].model == "claude-haiku-4-5" and out.passed


def test_a_lower_typed_budget_replaces_an_earlier_raise(monkeypatch):
    from model_selector import callguard, interactive

    callguard.reset_calls()
    callguard.set_spend_cap(1)
    monkeypatch.setattr(interactive, "stdin_is_interactive", lambda: True)
    monkeypatch.setattr(interactive, "ask", lambda *a, **k: "2")
    assert callguard._offer_to_raise(1.5)
    callguard.set_spend_cap(1)
    assert callguard._CAP == 2
    callguard.choose_cap(0.5)
    assert callguard._CAP == 0.5 and callguard.raised_cap() is None
    callguard.reset_calls()


def _writer(monkeypatch):
    from model_selector import reasoner

    prompts = []

    class Writer:
        def _complete_json(self, prompt, purpose):
            prompts.append(prompt)
            start = 4 * len(prompts)
            return {"cases": [{"input": f"input {start + i}", "expected": f"answer number {start + i}"} for i in range(4)]}

    monkeypatch.setattr(reasoner, "get_reasoner", lambda *a, **k: Writer())
    return prompts


def _change_count(monkeypatch, tmp_path, answers, cases):
    from model_selector import interactive, modes

    replies = iter(answers)
    monkeypatch.setattr(interactive, "ask", lambda *a, **k: next(replies))
    monkeypatch.setattr(modes, "_checked_plan_costs", lambda *a, **k: ({}, 0.5))
    task = TaskSpec(id="w", name="Write", task_type="writing")
    cfg = {"provider": "openrouter", "reasoning_model": "m", "_out_dir": str(tmp_path)}
    modes._change_case_count(cfg, [task], {}, cases)
    return cases["w"]


def test_more_cases_are_written_only_after_a_yes_and_reach_the_number(monkeypatch, tmp_path):
    prompts = _writer(monkeypatch)
    assert len(_change_count(monkeypatch, tmp_path, ["10", "", "n"], {"w": _cases("w", 2, "some answer")})) == 2
    assert prompts == []
    cases = _change_count(monkeypatch, tmp_path, ["10", "", "y"], {"w": _cases("w", 2, "some answer")})
    assert len(cases) == 10 and len({case.id for case in cases}) == 10
    assert len(prompts) == 2 and "input 4" in prompts[1]


def test_asking_for_more_cases_does_not_send_your_own(monkeypatch, tmp_path):
    prompts = _writer(monkeypatch)
    mine = EvalCase(id="r", task_id="w", input="a private real ticket", expected="an answer", source="real")
    _change_count(monkeypatch, tmp_path, ["5", "", "y"], {"w": [mine, *_cases("w", 1, "some answer")]})
    assert prompts and not any("private" in prompt for prompt in prompts)


def test_saved_cases_are_reused_only_for_the_same_model_and_when_not_asked_afresh(monkeypatch, tmp_path):
    from model_selector.modes import _more_cases_from_model

    prompts = _writer(monkeypatch)
    task = TaskSpec(id="w", name="Write", task_type="writing")
    cfg = {"reasoning_model": "m", "_out_dir": str(tmp_path)}
    _more_cases_from_model(task, cfg)
    _more_cases_from_model(task, cfg)
    assert len(prompts) == 1
    _more_cases_from_model(task, {**cfg, "_fresh_cases": True})
    _more_cases_from_model(task, {**cfg, "reasoning_model": "other"})
    assert len(prompts) == 3


def test_the_loop_does_not_pick_from_one_case():
    from model_selector.loop import _decision_evidence, decide_against_targets
    from model_selector.models import Candidate

    step = {
        "accuracy_target": 0.8, "max_latency_ms": 2000,
        "ranking": {"priority": "accuracy", "limits": {"accuracy": "must_meet", "cost": "preferred", "latency": "preferred"}},
    }
    cand = Candidate(id="c", tier="small", model="vendor/m", provider="openrouter")
    row = {"candidate_id": "c", "quality": 1.0, "cost_usd": 0, "latency_p95_ms": 10, "n_cases": 1}
    judged = decide_against_targets(step, [row], [cand], min_cases=3)
    assert judged["status"] == "missed" and judged["pick"]["model"] is None and _decision_evidence(judged)["too_few_cases"]
    assert decide_against_targets(step, [{**row, "n_cases": 3}], [cand], min_cases=3)["pick"]["model"] == "vendor/m"


def test_no_other_round_is_offered_for_a_step_short_of_cases(monkeypatch, capsys):
    from model_selector import interactive
    from model_selector.modes import _offer_next_round, _pull_request_body

    monkeypatch.setattr(interactive, "stdin_is_interactive", lambda: True)
    monkeypatch.setattr(interactive, "ask", lambda *a, **k: (_ for _ in ()).throw(AssertionError("asked")))
    row = {"task_id": "t", "pick": {"model": None}, "why": "Not enough test cases to recommend a model.", "evidence": {"too_few_cases": True}}
    assert _offer_next_round({"decisions": [row]}, {}) == ""
    assert "needs more test cases" in capsys.readouterr().out
    assert "no model met the targets" not in _pull_request_body({"decisions": [row]}, None)


def test_options_to_rank_are_not_taken_for_labels():
    from model_selector.case_format import case_fits, step_format

    fmt = step_format(TaskSpec(id="r", name="Order", task_type="rank", choices=["a", "b"]))
    assert fmt["labels"] == [] and case_fits(["b", "a"], fmt)


def test_answers_seen_in_a_few_cases_are_not_a_full_list_of_labels():
    from model_selector.case_format import case_fits, step_format
    from model_selector.taskshape import refine_task

    found = refine_task(TaskSpec(id="c", name="Classify", task_type="pick_one"), _cases("c", 2, "billing"))
    assert found.choices == ["billing"] and case_fits("bug", step_format(found))
    listed = TaskSpec(id="c", name="Classify", task_type="pick_one", choices=["billing", "bug", "other"])
    listed = refine_task(listed, _cases("c", 2, "billing"))
    assert listed.choices == ["billing", "bug", "other"] and not case_fits("sales", step_format(listed))


def test_a_live_plan_tests_the_steps_as_written(tmp_path, monkeypatch):
    from pathlib import Path

    from model_selector import modes, reasoned_flow, reasoner
    from model_selector.design import parse_design

    design = Path(__file__).resolve().parents[1] / "examples" / "support-ticket-bot" / "design.md"
    written = parse_design(design.read_text(encoding="utf-8"))
    rewrite = {"steps": [{"id": "something-else", "task_type": "writing", "purpose": "rewritten"}]}
    monkeypatch.setattr(reasoner, "ensure_reasoning_model", lambda *a, **k: None)
    monkeypatch.setattr(reasoned_flow, "draft_design_flow", lambda *a, **k: rewrite)
    monkeypatch.setattr(reasoned_flow, "approve_flow", lambda *a, **k: None)
    out = modes._maybe_reason_plan(written, design_path=design, repos=[], cfg={}, offline=False, out_dir=tmp_path, reason_flow=True)
    assert [t.id for t in out] == [t.id for t in written]
    assert out[0].question and out[0].choices


def test_a_model_stopped_early_does_not_make_a_step_look_thin():
    from model_selector.report.render import few_cases_warning

    step = {"evidence": {"candidates": [{"n_cases": 2}, {"n_cases": 5}]}}
    assert few_cases_warning([step]) is None
