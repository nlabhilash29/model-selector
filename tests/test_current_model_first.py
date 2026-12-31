"""The model the code uses now is compared, or the person is told why it is not."""

from __future__ import annotations

import pytest

from model_selector import current_models, firstrun, modes
from model_selector.display_names import finalize_display_name
from model_selector.models import TaskSpec
from model_selector.report.page import render_page

ON_OPENROUTER = {"openai/gpt-4o", "anthropic/claude-sonnet-4.6", "anthropic/claude-sonnet-4.5", "google/gemini-3-pro"}


@pytest.fixture(autouse=True)
def services(monkeypatch):
    for _label, _provider, names in firstrun.GATEWAYS:
        for name in names:
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("model_selector.catalog.load.public_openrouter_models", lambda: {name: {} for name in ON_OPENROUTER})
    monkeypatch.setattr("model_selector.gateway_lists._rows", lambda provider: None)


def _code(tmp_path, *models):
    calls = "\n".join(f'client.chat.completions.create(model="{model}", messages=[])' for model in models)
    (tmp_path / "app.py").write_text(f"from openai import OpenAI\nclient = OpenAI()\n{calls}\n", encoding="utf-8")
    return [tmp_path]


def _screen(monkeypatch, capsys, repos, *answers, secret="new-key"):
    typed = iter(answers)
    monkeypatch.setattr("model_selector.interactive.ask", lambda *a, **k: next(typed))
    monkeypatch.setattr("model_selector.interactive.ask_secret", lambda *a, **k: secret)
    try:
        firstrun._connections_screen(repos)
    except RuntimeError as exc:
        assert "Stopped" in str(exc)
    return " ".join(capsys.readouterr().out.split())


def test_a_missing_key_for_the_current_model_is_asked_for_first(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.setenv("OPENAI_API_KEY", "")  # Put back after the test, which adds a key.
    shown = _screen(monkeypatch, capsys, _code(tmp_path, "gpt-4o"), "2", "y")
    before, after = shown.split("OpenAI added")
    assert "Your code uses GPT-4o. Please connect your OpenAI key so that I can compare it with other models." in before
    assert "Type '2' to add an OpenAI key (recommended)" in before
    assert "Type 'y' to continue without comparing" in before and "Type 'n' to stop" in before
    assert "Please connect" not in after and "continue with what is connected" in after


def test_the_nudge_comes_even_before_any_key_is_set(tmp_path, monkeypatch, capsys):
    shown = _screen(monkeypatch, capsys, _code(tmp_path, "claude-sonnet-4-6"), "n")
    assert "Your code uses Claude Sonnet 4.6. Please connect your Anthropic key" in shown
    assert "Type '1' to add an Anthropic key (recommended)" in shown and "Type 'y'" not in shown


@pytest.mark.parametrize("model", ["gpt-4o", "openai/gpt-4o", "claude-sonnet-4-5-20250929", "openrouter/openai/gpt-4o"])
def test_no_nudge_when_a_connected_service_has_the_model(tmp_path, monkeypatch, capsys, model):
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    shown = _screen(monkeypatch, capsys, _code(tmp_path, model), "y")
    assert "Please connect" not in shown and "recommended" not in shown and "continue with what is connected" in shown
    route = current_models.route_for(model, {"openrouter"})
    assert route.provider == "openrouter" and route.model in ON_OPENROUTER


def test_no_nudge_when_a_proxy_has_the_model_or_the_list_cannot_be_read(tmp_path, monkeypatch):
    repos = _code(tmp_path, "gpt-4o")
    monkeypatch.setattr("model_selector.modelcheck.gateway_model_ids", lambda provider: ["gpt-4o"])
    assert current_models.notices(repos, {"litellm"}) == []
    assert current_models.route_for("gpt-4o", {"litellm"}) == current_models.Route("gpt-4o", "litellm")
    monkeypatch.setattr("model_selector.modelcheck.gateway_model_ids", lambda provider: None)
    assert current_models.notices(repos, {"litellm"}) == []
    monkeypatch.setattr("model_selector.catalog.load.public_openrouter_models", lambda: {})
    assert current_models.notices(repos, {"openrouter"}) == []


def test_several_models_and_other_services(tmp_path):
    (one, two) = current_models.notices(_code(tmp_path, "gpt-4o", "gpt-4o-mini", "google/gemini-3-pro", "my-own-model"), {"anthropic"})
    assert one.text.startswith("Your code uses GPT-4o and GPT-4o mini. Please connect your OpenAI key so that I can compare them")
    assert two.provider == "openrouter" and "OpenRouter key" in two.text


def test_a_retired_model_is_compared_through_its_newer_version(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    repos = _code(tmp_path, "claude-sonnet-4", "anthropic/claude-sonnet-4-20250514")
    shown = _screen(monkeypatch, capsys, repos, "y")
    assert (
        "Your code uses Claude Sonnet 4 in 2 places. It has been retired, so those calls are likely failing today. "
        "I'll compare other models against its newer version, Claude Sonnet 4.6."
    ) in shown
    monkeypatch.setattr(modes, "_reachable_providers", lambda: {"openrouter"})
    task = TaskSpec(id="s", name="S", task_type="pick_one", call_sites=[{"model": "claude-sonnet-4"}])
    (current,) = modes._with_current_model(task, [])
    assert (current["model"], current["provider"], current["role"]) == ("anthropic/claude-sonnet-4.6", "openrouter", "current")
    monkeypatch.setattr(modes, "_checked_plan_costs", lambda *a, **k: ({}, 0.0))
    monkeypatch.setattr(modes, "_apply_live_model_filter", lambda *a, **k: None)
    screen, _total = modes._run_plan_screen({"budget_usd": 1.0}, [task], {"tasks": [{"task_id": "s", "suggestions": [current]}]}, {})
    assert "newer version of Claude Sonnet 4, which is retired" in " ".join(screen.split())
    assert "your current model" not in screen


def test_a_retired_model_that_cannot_be_compared_promises_nothing(tmp_path):
    (note,) = current_models.notices(_code(tmp_path, "claude-opus-4-20250514"), {"openai"})
    assert note.provider == "anthropic" and "I'll compare" not in note.text
    assert "in 1 place. It has been retired, so that call is likely failing today. Please connect your Anthropic key" in note.text
    (direct,) = current_models.notices(_code(tmp_path, "claude-sonnet-4"), {"anthropic"})
    assert "I'll compare" in direct.text and current_models.route_for("claude-sonnet-4", {"anthropic"}).model == "claude-sonnet-4-6"


def test_only_the_listed_names_count_as_retired():
    assert current_models.is_retired("claude-sonnet-4") and current_models.is_retired("anthropic/claude-opus-4")
    for name in ("claude-sonnet-4-6", "anthropic/claude-sonnet-4.5", "claude-opus-4-1", "vertex_ai/claude-sonnet-4", "", None):
        assert not current_models.is_retired(name)
    assert finalize_display_name("Claude Sonnet 4 6") == "Claude Sonnet 4.6" and finalize_display_name("Claude Sonnet 4") == "Claude Sonnet 4"


def test_moving_to_the_newer_version_is_offered_and_reported_as_a_replacement(tmp_path, monkeypatch):
    from model_selector.config import dump_yaml
    from model_selector.scanners.scan import scan_repo

    (tmp_path / "app.py").write_text(
        "import anthropic\n\nclient = anthropic.Anthropic()\n\n\ndef ask(text):\n    return client.messages.create(\n"
        '        model="claude-sonnet-4", max_tokens=9, messages=[{"role": "user", "content": text}]\n    ).content[0].text\n',
        encoding="utf-8",
    )
    task = {
        "task_id": "s",
        "group_name": "Write",
        "task_type": "writing",
        "pick": {"model": "claude-sonnet-4-6", "provider": "anthropic", "tier": "frontier", "candidate_id": "c"},
        "evidence": {
            "call_sites": [site.to_dict() for site in scan_repo(tmp_path)],
            "candidates": [{"candidate_id": "c", "model": "claude-sonnet-4-6", "quality": 1.0}],
        },
    }
    path = tmp_path / "model-decisions.yaml"
    dump_yaml(path, {"version": 1, "kind": "model-decisions", "tasks": [task]})
    run = {"decisions": [task]}
    modes._note_offered_changes(run, tmp_path, path)
    assert run["pull_request"]["steps"][0]["offered"]
    page = render_page(run, title="t")
    assert "<td>Claude Sonnet 4 (retired)</td>" in page and ">Replace</span>" in page and ">Switch<" not in page
    assert "Ready for a pull request: 1 change<" in page and "Claude Sonnet 4 (retired) → <b>Claude Sonnet 4.6</b>" in page
    assert "newer version of Claude Sonnet 4, which is retired" in page
