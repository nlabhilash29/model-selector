from __future__ import annotations

from dataclasses import dataclass

from model_selector.pii import fakify_written_case
from model_selector.report.render import _results_table


def test_product_names_in_written_cases_are_left_alone():
    text = (
        "Our Salesforce CRM is down. Set up Google Analytics 4. "
        "How do I reset my Active Directory password? Active Directory reports an error."
    )
    case, expected = fakify_written_case(text, {"app": "Google Analytics 4"}, invented=True)
    assert case == text
    assert expected == {"app": "Google Analytics 4"}


def test_people_in_written_cases_still_get_fake_names():
    for text in (
        "Hi, I'm Sarah Connor from Marketing.",
        "Sarah Connor, Senior Product Manager, requesting Figma admin access.",
        "Sarah Connor needs access to Figma.",
    ):
        case, _ = fakify_written_case(text, "yes")
        assert "Sarah Connor" not in case
    case, expected = fakify_written_case("Access for Sarah Connor", {"person": "Sarah Connor"})
    assert "Sarah Connor" not in case and expected["person"] != "Sarah Connor"


def test_varying_answers_are_not_reported_as_a_missed_target():
    row = {
        "task_id": "rank",
        "pick": {},
        "why": "Best score 0.98, but answers changed between repeats, so it wasn't picked.",
        "evidence": {"candidates": [], "closest": {"model": "m", "quality": 0.98}},
    }
    table = "\n".join(_results_table([row]))
    assert "answers varied" in table
    assert "No model met the target" not in table


@dataclass
class _Reply:
    text: str
    cost_usd: float = 0.0
    error: str | None = None
    parsed: object = None


def test_cut_off_reply_is_retried_with_more_room(monkeypatch):
    from model_selector import reasoner as module

    limits: list[int] = []

    class _Provider:
        def complete(self, candidate, task, prompt, text):
            limits.append(candidate.max_tokens)
            return _Reply('{"keep": [tr' if len(limits) == 1 else '{"keep": [true]}')

    monkeypatch.setattr(module, "get_provider", lambda *a, **k: _Provider())
    reasoner = module.ProviderReasoner.__new__(module.ProviderReasoner)
    reasoner.provider_name, reasoner.model, reasoner.cfg = "openrouter", "m", {}
    assert reasoner._complete_json("p", purpose="case check") == {"keep": [True]}
    assert limits[1] > limits[0]


def test_over_budget_offers_a_plan_with_fewer_models(monkeypatch):
    from types import SimpleNamespace

    from model_selector import modes

    tasks = [SimpleNamespace(id="a")]
    plan = {"tasks": [{"task_id": "a", "suggestions": ["x", "y", "z"]}]}
    cases = {"a": list(range(10))}

    def fits(cfg, tasks, test_plan, cases_by_task):
        return (1, 0.02) if len(test_plan["tasks"][0]["suggestions"]) == 3 else (4, 0.04)

    monkeypatch.setattr(modes, "_cases_that_fit", fits)
    monkeypatch.setattr(modes, "_cheaper_plan", lambda *a: ({"a": ["x", "y"]}, 0.1))
    assert modes._fit_plan({"budget_usd": 0.05}, tasks, plan, cases) == (4, 0.04, {"a": ["x", "y"]})


def test_every_model_call_purpose_has_an_approval_rule():
    import re
    from pathlib import Path

    import model_selector
    from model_selector.callguard import PURPOSE_GATES

    used: set[str] = set()
    for path in Path(model_selector.__file__).parent.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        used.update(re.findall(r'_complete_json\([^\n]*purpose="([^"]+)"', text))
        used.update(re.findall(r'call_purpose\("([^"]+)"\)', text))
    assert "case check" in used
    assert used <= set(PURPOSE_GATES), used - set(PURPOSE_GATES)


def test_long_answers_are_not_priced_at_the_whole_reply_limit():
    from types import SimpleNamespace

    from model_selector.budget import _tokens_for

    cand = SimpleNamespace(reasoning_effort=None, max_tokens=4096)
    _, out = _tokens_for(SimpleNamespace(task_type="diagnosis"), cand)
    assert 340 < out < 4096


def test_planning_calls_turn_off_thinking_that_cuts_replies_off():
    from model_selector.models import Candidate
    from model_selector.providers.openrouter import _openrouter_reasoning
    from model_selector.reasoner import planning_effort

    assert planning_effort("openrouter", "deepseek/deepseek-v4.1-flash") == "none"
    assert planning_effort("openrouter", "anthropic/claude-haiku-4.5") is None
    assert planning_effort("openrouter", "anthropic/claude-haiku-4.5", retry=True) == "none"
    assert planning_effort("anthropic", "claude-haiku-4-5", retry=True) is None
    cand = Candidate(id="r", tier="frontier", model="deepseek/x", provider="openrouter", reasoning_effort="none")
    assert _openrouter_reasoning(cand) == {"enabled": False}


def test_a_judge_failure_is_not_blamed_on_the_tested_model():
    from model_selector import engine

    name = next(n for n, f in vars(engine).items() if getattr(f, "__doc__", "") and "secret-free reason" in f.__doc__)
    assert getattr(engine, name)("judge failed: http 500") == "the judge could not score the answer"


def test_extraction_accepts_the_same_short_phrase_written_differently():
    from model_selector.graders.extraction_match import values_match

    assert values_match("request_access", "request access")
    assert not values_match("request_access", "access request")  # order is for the judge to weigh
    assert not values_match("London to Paris", "Paris to London")
    assert values_match("Manage team's projects", "manage team projects")
    assert not values_match("remove access", "request access")
    assert not values_match("10 2", "2 10")
    assert not values_match("Figma", "Jira")


def test_a_result_from_very_few_cases_is_marked_as_early():
    from model_selector.report.render import few_cases_warning

    def run(n):
        return [{"evidence": {"candidates": [{"n_cases": n}]}}]

    assert "only 1 test case." in few_cases_warning(run(1))
    assert few_cases_warning(run(10)) is None
    assert few_cases_warning([{"evidence": {}}]) is None
