"""The pull request changes the model and where it is sent, and every change is tried first.

Nothing here calls a real service: the one function that sends requests is replaced.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from model_selector import callguard, modes, pii, safe_pr
from model_selector.models import Candidate, EvalCase, TaskSpec

OPENAI_CLIENT = '''"""Doc."""
from openai import OpenAI

client = OpenAI()


def ask(text):
    return client.chat.completions.create(
        model="openai/gpt-4o",
        messages=[{"role": "user", "content": "Pick one. " + text}],
        temperature=0,
    ).choices[0].message.content
'''
ANTHROPIC_CLIENT = '''import anthropic

client = anthropic.Anthropic()


def ask(text):
    message = client.messages.create(
        model="claude-sonnet-4", max_tokens=64, messages=[{"role": "user", "content": "Yes or no: " + text}]
    )
    return message.content[0].text
'''
LITELLM = '''import litellm


def ask(text):
    return litellm.completion(model="openai/gpt-4o", messages=[{"role": "user", "content": text}])
'''
LANGCHAIN = '''from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o", temperature=0)


def ask(text):
    return llm.invoke("Summarise. " + text)
'''


@pytest.fixture
def sent(monkeypatch):
    """Approve the run, set a key, and record requests instead of sending them."""
    calls: list[tuple[str, dict, dict]] = []

    def fake_post(url, headers, payload, timeout=None):
        callguard.authorize_call(model="gateway", provider="gateway")  # As the real function does.
        calls.append((url, headers, payload))
        if url.endswith("/messages"):
            return {"content": [{"type": "text", "text": "yes"}], "usage": {"input_tokens": 5, "output_tokens": 1, "cost": 0.0001}}
        return {"choices": [{"message": {"content": "yes"}, "finish_reason": "stop"}], "usage": {"cost": 0.0001}}

    monkeypatch.setattr("model_selector.providers.http_util.post_json", fake_post)
    monkeypatch.setattr("model_selector.catalog.load.public_openrouter_models", lambda: {})
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-key")
    callguard.record_approval("plan", {})
    callguard.set_spend_cap(1.0)
    return calls


def _run(*steps, model="vendor/new", provider="openrouter", tier="small"):
    return {
        "decisions": [
            {
                "task_id": step["id"],
                "group_name": step.get("name"),
                "pick": {"model": step.get("model", model), "provider": step.get("provider", provider), "tier": step.get("tier", tier)},
                "evidence": {"call_sites": step["sites"], **step.get("evidence", {})},
            }
            for step in steps
        ]
    }


def _step(repo: Path, step_id: str, file: str, source: str | None = None, index: int = 0, **extra):
    """Write the file and use the scanner's own call sites, as a real run does."""
    from model_selector.scanners.scan import scan_repo

    if source is not None:
        (repo / file).write_text(source, encoding="utf-8")
    sites = [site.to_dict() for site in scan_repo(repo) if site.file == file]
    return {"id": step_id, "sites": [sites[index]], **extra}


def _apply(repo: Path, patch: str) -> None:
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    done = subprocess.run(["git", "apply", "-"], cwd=repo, input=patch.encode(), capture_output=True)
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize(
    ("source", "expected", "url"),
    [
        (OPENAI_CLIENT, ['base_url="https://openrouter.ai/api/v1"', 'model="vendor/new"', "import os"], "/api/v1/chat/completions"),
        (ANTHROPIC_CLIENT, ['base_url="https://openrouter.ai/api"', 'model="vendor/new"', "messages.create"], "/api/v1/messages"),
        (LITELLM, ['model="openrouter/vendor/new"'], "/api/v1/chat/completions"),
        (LANGCHAIN, ['ChatOpenAI(model="vendor/new", temperature=0', 'base_url="https://openrouter.ai/api/v1"'], "/api/v1/chat/completions"),
    ],
)
def test_model_and_routing_change_together(tmp_path, sent, source, expected, url):
    changes = safe_pr.prepare(_run(_step(tmp_path, "s", "app.py", source)), tmp_path)
    (step,) = changes.steps
    assert (step.status, step.new_model, step.new_routing, step.env_vars) == ("works", "vendor/new", "OpenRouter", ["OPENROUTER_API_KEY"])
    _apply(tmp_path, changes.patch)
    updated = (tmp_path / "app.py").read_text(encoding="utf-8")
    compile(updated, "app.py", "exec")
    for text in expected:
        assert text in updated
    assert "or-test-key" not in changes.patch
    ((sent_url, headers, body),) = sent
    assert sent_url == "https://openrouter.ai" + url
    assert body["model"] == "vendor/new"
    assert headers["Authorization"] == "Bearer or-test-key"


def test_the_check_sends_the_settings_the_code_sends(tmp_path, sent):
    safe_pr.prepare(_run(_step(tmp_path, "s", "app.py", ANTHROPIC_CLIENT)), tmp_path)
    body = sent[0][2]
    assert body["max_tokens"] == 64
    assert body["messages"][0]["content"].startswith("Yes or no: ")


def test_the_new_code_never_falls_back_to_the_old_key(tmp_path, sent):
    for name, source in {"a.py": OPENAI_CLIENT, "b.py": ANTHROPIC_CLIENT}.items():
        changes = safe_pr.prepare(_run(_step(tmp_path, name, name, source)), tmp_path)
        # None would make the SDK read the old key and send it to OpenRouter.
        if name == "a.py":
            assert 'api_key=os.environ.get("OPENROUTER_API_KEY", "")' in changes.patch
        else:
            # Anthropic's library: an empty key, and the OpenRouter key as a bearer token.
            assert 'api_key=""' in changes.patch and '"Bearer " + os.environ.get("OPENROUTER_API_KEY", "")' in changes.patch


SHARED = OPENAI_CLIENT + '''

def other(text):
    return client.chat.completions.create(model="gpt-4o-mini", messages=[{"role": "user", "content": text}])
'''


def test_a_shared_client_is_left_alone(tmp_path, sent):
    changes = safe_pr.prepare(_run(_step(tmp_path, "s", "app.py", SHARED)), tmp_path)
    assert changes.steps[0].status == "works"
    _apply(tmp_path, changes.patch)
    updated = (tmp_path / "app.py").read_text(encoding="utf-8")
    assert "\nclient = OpenAI()\n" in updated
    assert 'client_openrouter = OpenAI(base_url="https://openrouter.ai/api/v1"' in updated
    assert updated.count("client_openrouter.chat.completions.create") == 1
    assert 'client.chat.completions.create(model="gpt-4o-mini"' in updated


def test_two_steps_on_one_client_move_together_and_split_when_one_is_left_out(tmp_path, sent):
    first = _step(tmp_path, "one", "app.py", SHARED)
    second = _step(tmp_path, "two", "app.py", index=1, model="vendor/second")
    changes = safe_pr.prepare(_run(first, second), tmp_path)
    assert [step.status for step in changes.steps] == ["works", "works"]
    assert "client_openrouter" not in changes.patch
    assert len(sent) == 2
    fewer = changes.without({"two"})
    assert len(sent) == 2, "leaving a step out sends nothing"
    assert [step.status for step in fewer.steps] == ["works", "left_out"]
    assert fewer.steps[1].reason == "You left this step out."
    assert "client_openrouter" in fewer.patch and "vendor/second" not in fewer.patch


def test_a_client_used_from_another_file_is_left_alone(tmp_path, sent):
    (tmp_path / "main.py").write_text("from app import client\n\nclient.models.list()\n", encoding="utf-8")
    changes = safe_pr.prepare(_run(_step(tmp_path, "s", "app.py", OPENAI_CLIENT)), tmp_path)
    assert "client_openrouter" in changes.patch and "-client = OpenAI()" not in changes.patch


def test_a_client_kept_on_self(tmp_path, sent):
    source = '''from openai import OpenAI


class Agent:
    def __init__(self):
        self.client = OpenAI()

    def ask(self, text):
        return self.client.chat.completions.create(model="gpt-4o", messages=[{"role": "user", "content": text}])
'''
    changes = safe_pr.prepare(_run(_step(tmp_path, "s", "app.py", source)), tmp_path)
    assert changes.steps[0].status == "works"
    assert "self.client_openrouter" not in changes.patch
    assert '+            base_url="https://openrouter.ai/api/v1",' in changes.patch


def test_langchain_model_shared_by_two_steps_gets_one_object_each(tmp_path, sent):
    source = LANGCHAIN + "\n\ndef other(text):\n    return llm.invoke(text)\n"
    first = _step(tmp_path, "one", "app.py", source)
    second = _step(tmp_path, "two", "app.py", index=1, model="vendor/second")
    changes = safe_pr.prepare(_run(first, second), tmp_path)
    assert [step.status for step in changes.steps] == ["works", "works"]
    _apply(tmp_path, changes.patch)
    updated = (tmp_path / "app.py").read_text(encoding="utf-8")
    assert "llm_one.invoke" in updated and "llm_two.invoke" in updated
    assert 'llm = ChatOpenAI(model="gpt-4o", temperature=0)' in updated


@pytest.mark.parametrize(
    ("source", "reason"),
    [
        (OPENAI_CLIENT.replace('model="openai/gpt-4o"', 'model=os.environ["MODEL"]'), "comes from your MODEL setting"),
        (OPENAI_CLIENT.replace("OpenAI()", 'OpenAI(base_url="https://llm.corp.example/v1")'), "address of your own"),
        (OPENAI_CLIENT.replace("OpenAI()", "OpenAI(http_client=proxy)"), "http_client"),
        (OPENAI_CLIENT.replace("client = OpenAI()", "from shared import client"), "another file"),
        (OPENAI_CLIENT.replace("temperature=0", "**options"), "cannot read"),
        (OPENAI_CLIENT.replace("def ask(text)", "def ask(text, client)"), "passed in"),
        (OPENAI_CLIENT.replace("from openai import OpenAI", "from openai import AzureOpenAI as OpenAI"), "does not know how to change"),
        (LITELLM.replace("messages=", 'api_base="https://llm.corp.example", messages='), "own address or key for litellm"),
        (LITELLM.replace("import litellm", "import litellm\nlitellm.api_base = URL"), "own address or key for litellm"),
        (LANGCHAIN.replace("temperature=0", "callbacks=hooks"), "callbacks"),
    ],
)
def test_anything_unclear_is_left_out_with_a_reason(tmp_path, sent, source, reason):
    changes = safe_pr.prepare(_run(_step(tmp_path, "s", "app.py", source)), tmp_path)
    (step,) = changes.steps
    assert step.status == "left_out" and not step.offered
    assert reason in step.reason and "\n" not in step.reason
    assert changes.patch == "" and sent == []


def test_a_decision_model_is_not_put_in_a_chat_call(tmp_path, sent):
    changes = safe_pr.prepare(_run(_step(tmp_path, "s", "app.py", ANTHROPIC_CLIENT, model="liquid/d1.3")), tmp_path)
    assert changes.steps[0].status == "left_out" and "rewritten by hand" in changes.steps[0].reason
    assert sent == []


def test_steps_that_share_one_call_need_the_same_model(tmp_path, sent):
    first = _step(tmp_path, "one", "app.py", OPENAI_CLIENT)
    same = {**first, "id": "two"}
    assert [s.status for s in safe_pr.prepare(_run(first, same), tmp_path).steps] == ["works", "works"]
    different = {**same, "model": "vendor/second"}
    changes = safe_pr.prepare(_run(first, different), tmp_path)
    assert [s.status for s in changes.steps] == ["left_out", "left_out"]
    # Leaving one out must not change it through the other.
    assert safe_pr.prepare(_run(first, same), tmp_path, exclude={"two"}).patch == ""


@pytest.mark.parametrize(
    ("reply", "reason"),
    [
        (RuntimeError("provider returned HTTP 404"), "does not offer this model"),
        (RuntimeError("provider returned HTTP 401"), "did not accept OPENROUTER_API_KEY"),
        (RuntimeError("provider returned HTTP 400 unsupported temperature"), "temperature"),
        ({"content": []}, "came back empty"),
        ({"content": [{"type": "thinking", "thinking": "hm"}, {"type": "text", "text": "yes"}]}, "does not read"),
        ({"error": {"message": "no"}}, "did not accept the request"),
    ],
)
def test_a_failed_check_leaves_the_step_out(tmp_path, sent, monkeypatch, reply, reason):
    def failing(url, headers, payload, timeout=None):
        if isinstance(reply, Exception):
            raise reply
        return reply

    good = _step(tmp_path, "good", "good.py", LITELLM)
    monkeypatch.setattr("model_selector.providers.http_util.post_json", failing)
    changes = safe_pr.prepare(_run(_step(tmp_path, "s", "app.py", ANTHROPIC_CLIENT)), tmp_path)
    assert changes.steps[0].status == "failed" and reason in changes.steps[0].reason
    assert changes.patch == "" and changes.offered == [] and good


def test_the_check_uses_the_budget_and_the_approval(tmp_path, sent):
    run = _run(_step(tmp_path, "s", "app.py", OPENAI_CLIENT))
    changes = safe_pr.prepare(run, tmp_path)
    assert callguard.calls()[-1]["purpose"] == "change check"
    assert callguard.spent_usd() == pytest.approx(0.0001) == changes.cost_usd == changes.steps[0].cost_usd
    callguard.set_spend_cap(0.0001)
    refused = safe_pr.prepare(run, tmp_path)
    assert refused.steps[0].status == "failed" and "budget" in refused.steps[0].reason
    callguard.reset_calls()
    unapproved = safe_pr.prepare(run, tmp_path)
    assert unapproved.steps[0].status == "failed" and "not approved" in unapproved.steps[0].reason
    assert len(sent) == 1


def test_a_check_costs_under_a_cent_even_for_a_dear_model(tmp_path, sent, monkeypatch):
    prices = {"vendor/new": {"prompt": 0.00001, "completion": 0.0005}}
    monkeypatch.setattr("model_selector.catalog.load.public_openrouter_models", lambda: prices)
    source = ANTHROPIC_CLIENT.replace("max_tokens=64", "max_tokens=8000")
    safe_pr.prepare(_run(_step(tmp_path, "s", "app.py", source)), tmp_path)
    assert sent[0][2]["max_tokens"] * 0.0005 < 0.01


def test_no_key_and_offline_send_nothing(tmp_path, sent, monkeypatch):
    run = _run(_step(tmp_path, "s", "app.py", OPENAI_CLIENT))
    offline = safe_pr.prepare(run, tmp_path, offline=True)
    assert offline.steps[0].status == "not_checked"
    monkeypatch.setattr("model_selector.providers.http_util.env_key", lambda *names: None)
    missing = safe_pr.prepare(run, tmp_path)
    assert missing.steps[0].status == "failed" and "OPENROUTER_API_KEY is not set" in missing.steps[0].reason
    pretend = safe_pr.prepare(_run(_step(tmp_path, "s", "app.py"), model="mock-small", provider="mock"), tmp_path)
    assert pretend.practice and pretend.steps[0].status == "not_checked"
    assert sent == []


FETCH = '''export async function ask(text: string): Promise<string> {
  // fetch( in a comment { is ignored
  const response = await fetch("https://openrouter.ai/api/v1/chat/completions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model: "openai/gpt-4o", messages: [{ role: "user", content: "Extract. " + text }] }),
  });
  return (await response.json()).choices[0].message.content;
}
'''
JS_OPENAI = '''import OpenAI from "openai";

const client = new OpenAI({ timeout: 5000 });

export async function ask(text) {
  return client.chat.completions.create({
    model: "gpt-4o",
    messages: [{ role: "user", content: text }],
  });
}
'''


def test_fetch_gets_the_key_it_was_missing(tmp_path, sent):
    changes = safe_pr.prepare(_run(_step(tmp_path, "s", "ask.ts", FETCH)), tmp_path)
    assert changes.steps[0].status == "works"
    assert 'model: "vendor/new"' in changes.patch
    assert "Authorization: `Bearer ${process.env.OPENROUTER_API_KEY}`" in changes.patch


def test_javascript_clients(tmp_path, sent):
    changes = safe_pr.prepare(_run(_step(tmp_path, "s", "ask.js", JS_OPENAI)), tmp_path)
    assert changes.steps[0].status == "works"
    assert 'baseURL: "https://openrouter.ai/api/v1", apiKey: process.env.OPENROUTER_API_KEY ?? "", timeout: 5000' in changes.patch
    shared = JS_OPENAI + "\nexport const list = () => client.models.list();\n"
    changes = safe_pr.prepare(_run(_step(tmp_path, "s", "ask.js", shared)), tmp_path)
    assert "const clientOpenRouter = new OpenAI(" in changes.patch and "clientOpenRouter.chat.completions" in changes.patch
    browser = '"use client";\n' + JS_OPENAI
    changes = safe_pr.prepare(_run(_step(tmp_path, "s", "ask.js", browser)), tmp_path)
    assert changes.steps[0].status == "left_out" and "browser" in changes.steps[0].reason


def test_a_template_prompt_reaches_the_test_request(tmp_path, sent):
    source = 'const RULES = "Refund within 30 days.";\n' + FETCH.replace('"Extract. " + text', "`Rules: ${RULES}\\nCase: ${text}`")
    changes = safe_pr.prepare(_run(_step(tmp_path, "s", "ask.ts", source)), tmp_path)
    assert changes.steps[0].status == "works"
    assert sent[0][2]["messages"][0]["content"].startswith("Rules: Refund within 30 days.\nCase: {...} ")
    assert "content: `Rules: ${RULES}\\nCase: ${text}`" in changes.patch


def test_windows_line_endings_and_accents_survive(tmp_path, sent):
    source = OPENAI_CLIENT.replace("Pick one.", "Choisissez, s'il vous plaît é.").replace("\n", "\r\n")
    (tmp_path / "app.py").write_bytes(source.encode("utf-8"))
    changes = safe_pr.prepare(_run(_step(tmp_path, "s", "app.py")), tmp_path)
    _apply(tmp_path, changes.patch)
    updated = (tmp_path / "app.py").read_bytes()
    assert updated.count(b"\n") == updated.count(b"\r\n")
    assert b'model="vendor/new"' in updated and "plaît é.".encode() in updated


def test_pull_request_text_uses_step_names(tmp_path, sent):
    one = _step(tmp_path, "group_1", "app.py", ANTHROPIC_CLIENT, name="Check the policy")
    two = _step(tmp_path, "group_2", "other.py", LITELLM, name="Rank playbooks", model="liquid/d1.3")
    run = _run(one, two)
    body = safe_pr.pull_request_body(safe_pr.prepare(run, tmp_path), run)
    assert "### Check the policy" in body and "OpenRouter (before: Anthropic)" in body
    assert "`OPENROUTER_API_KEY`" in body and "or-test-key" not in body
    assert "- Rank playbooks: " in body and "group_" not in body


def _git_repo(path: Path) -> None:
    for args in (["init", "-q"], ["config", "user.name", "T"], ["config", "user.email", "t@example.com"], ["add", "."], ["commit", "-qm", "init"]):
        subprocess.run(["git", *args], cwd=path, check=True, capture_output=True)


def test_the_branch_holds_only_the_changes_that_work(tmp_path, sent, monkeypatch, capsys):
    from model_selector.config import dump_yaml

    repo = tmp_path / "repo"
    repo.mkdir()
    run = _run(_step(repo, "good", "good.py", LITELLM), _step(repo, "bad", "bad.py", ANTHROPIC_CLIENT, model="liquid/d1.3"))
    _git_repo(repo)
    path = tmp_path / "model-decisions.yaml"
    dump_yaml(path, {"version": 1, "kind": "model-decisions", "tasks": run["decisions"]})
    monkeypatch.setattr("model_selector.interactive.ask", lambda *a, **k: "")
    modes._prepare_pull_request(run, repo=repo, out_dir=tmp_path / "out", decisions_path=path)
    shown = subprocess.run(["git", "show", "--stat", "model-selector/apply-decisions"], cwd=repo, capture_output=True, text=True).stdout
    assert "good.py" in shown and "bad.py" not in shown
    assert "left out" in capsys.readouterr().out
    modes._prepare_pull_request(run, repo=repo, out_dir=tmp_path / "out2", decisions_path=path, exclude={"good"})
    assert not (tmp_path / "out2" / "adapters" / "review-worktree").exists()


def test_apply_open_pr_uses_the_checked_changes(tmp_path, sent, monkeypatch):
    from model_selector.config import dump_yaml
    from model_selector.gates import configure

    repo = tmp_path / "repo"
    repo.mkdir()
    run = _run(_step(repo, "good", "good.py", LITELLM), _step(repo, "bad", "bad.py", ANTHROPIC_CLIENT, model="liquid/d1.3"))
    _git_repo(repo)
    path = tmp_path / "model-decisions.yaml"
    dump_yaml(path, {"version": 1, "kind": "model-decisions", "tasks": run["decisions"]})
    configure(flags={"write", "pr"}, approver="t", audit_path=tmp_path / "a.jsonl")
    written = modes.apply(path, out_dir=tmp_path / "out", repo=repo, open_pr=True)
    assert "openrouter/vendor/new" in Path(written["code"]).read_text(encoding="utf-8")
    assert "liquid" not in Path(written["code"]).read_text(encoding="utf-8")
    assert len(sent) == 1


# --- personal details -----------------------------------------------------------------

REAL = "Maria Gomez (415-555-2671, maria@example.com) asks for Figma"


def _case(source, text=REAL, expected="yes"):
    return EvalCase(id="1", task_id="t", input=text, expected=expected, source=source)


@pytest.mark.parametrize("provider", ["openrouter", "litellm", "openai", "openai-compatible", "groq", "anthropic", "decisions"])
@pytest.mark.parametrize("source", ["edited", "imported", "real"])
def test_every_service_gets_the_same_redaction(monkeypatch, provider, source):
    from model_selector.engine import _case_input_for_model
    from model_selector.providers.base import render_prompt
    from model_selector.providers.decisions_api import DecisionsClient
    from model_selector.providers.litellm_provider import LiteLLMProvider

    bodies = []

    def fake_post(url, headers, payload, timeout=None):
        bodies.append(json.dumps(payload))
        return {"choices": [{"message": {"content": "yes"}}], "answers": {}}

    for module in ("hosts", "openrouter", "decisions_api", "litellm_provider"):
        monkeypatch.setattr(f"model_selector.providers.{module}.post_json", fake_post)
    monkeypatch.setattr("model_selector.providers.litellm_provider._litellm_available", lambda: False)
    for name in ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "GROQ_API_KEY", "ANTHROPIC_API_KEY", "LITELLM_API_KEY"):
        monkeypatch.setenv(name, "k")
    monkeypatch.setenv("LITELLM_BASE_URL", "https://proxy.example/v1")
    monkeypatch.setenv("OPENAI_COMPAT_BASE_URL", "https://local.example/v1")
    task = TaskSpec(id="t", name="t", task_type="yes_no", question="Allowed?")
    safe = _case_input_for_model(_case(source))
    cand = Candidate(id="c", tier="small", model="vendor/m", provider=provider)
    if provider == "decisions":
        DecisionsClient(api_key="k").decide(cand, task, safe)
    else:
        LiteLLMProvider().complete(cand, task, safe, render_prompt(task, safe))
    (body,) = bodies
    for detail in ("Maria", "Gomez", "415-555-2671", "maria@example.com"):
        assert detail not in body
    assert "Person_1" in body and "Figma" in body


def test_phone_numbers_stop_at_the_last_check_too():
    from model_selector.pii import scrub_for_sending

    assert scrub_for_sending({"n": 9876543210, "t": "call 415-555-2671"}) == {"n": "[PHONE]", "t": "call [PHONE]"}
    assert scrub_for_sending("price 0.6123456789, Aisha Khan") == "price 0.6123456789, Aisha Khan"


def test_a_case_typed_over_by_hand_is_treated_as_yours(tmp_path):
    from model_selector.cases_file import read_test_cases, write_test_cases

    task = TaskSpec(id="t", name="Check", task_type="yes_no")
    path = tmp_path / "test-cases.md"
    cases = [_case("synthetic", "Aisha Khan asks for Figma\n\nand waits"), _case("synthetic", "second"), _case("synthetic", {"a": "é"}, {"b": 1})]
    write_test_cases(path, [task], {"t": cases})
    assert [case.source for case in read_test_cases(path, [task])["t"]] == ["synthetic"] * 3
    path.write_text(path.read_text(encoding="utf-8").replace("second", REAL), encoding="utf-8")
    loaded = read_test_cases(path, [task])["t"]
    assert [case.source for case in loaded] == ["synthetic", "edited", "synthetic"]
    assert loaded[1].input == REAL, "your own file keeps your words"
    assert "Aisha Khan" in pii.case_for_sending(loaded[0])[0]
    assert "Maria" not in str(pii.case_for_sending(loaded[1]))


def test_written_cases_do_not_mix_names_and_placeholders(monkeypatch):
    """The writer was told not to repeat 'Person: [NAME]', so its next cases said the same."""
    first = _case("synthetic", "Person: Priya Shah\nRequest: Figma admin")
    prompts = []

    class Writer:
        def _complete_json(self, prompt, purpose):
            prompts.append(prompt)
            return {"cases": [{"input": "Person: [NAME]\nRequest: GitHub access", "expected": {"person": "[NAME]"}}]}

    monkeypatch.setattr("model_selector.reasoner.get_reasoner", lambda cfg, offline: Writer())
    task = TaskSpec(id="t", name="Policy", task_type="summarization")
    cases = modes._fill_to_cases_per_step([task], {"t": [first]}, {"provider": "openrouter", "reasoning_model": "m", "cases_per_step": 2})["t"]
    assert "Person: [NAME]" not in prompts[0]
    assert len(cases) == 2
    for case in cases:
        assert "[NAME]" not in f"{case.input} {case.expected}"
    assert cases[1].expected["person"] in cases[1].input


def test_fake_names_are_not_swapped_twice():
    text, _ = pii.fakify_written_case("Casey Nguyen met Alex Rivera and Priya  Shah", None)
    assert text == "Alex Rivera met Jordan Hale and Casey Nguyen"
    assert pii.fakify_written_case(text, None)[0] == text


JSON_CLIENT = '''from openai import OpenAI

client = OpenAI()


def details(text):
    return client.chat.completions.create(
        model="gpt-4o", response_format={"type": "json_object"}, messages=[{"role": "user", "content": "Return JSON. " + text}]
    ).choices[0].message.content
'''


@pytest.mark.parametrize(
    ("replies", "status", "reason"),
    [
        (['{"item": "kettle"}'] * 6, "works", ""),
        (['{"item": "kettle"}', '{"item": "kettle"}', "{}"], "failed", "empty result"),
        (["{}"], "failed", "empty result"),
        (["sorry"], "failed", "valid JSON"),
        (['```json\n{"a": 1}\n```'], "failed", "wrapped the JSON"),
    ],
)
def test_a_json_call_is_tried_several_times(tmp_path, sent, monkeypatch, replies, status, reason):
    seen: list[dict] = []

    def answering(url, headers, payload, timeout=None):
        callguard.authorize_call(model="gateway", provider="gateway")
        seen.append(payload)
        text = replies[min(len(seen), len(replies)) - 1]
        return {"choices": [{"message": {"content": text}, "finish_reason": "stop"}], "usage": {"cost": 0.00001}}

    monkeypatch.setattr("model_selector.providers.http_util.post_json", answering)
    changes = safe_pr.prepare(_run(_step(tmp_path, "s", "app.py", JSON_CLIENT)), tmp_path)
    step = changes.steps[0]
    assert step.status == status and reason in step.reason
    assert seen[0]["response_format"] == {"type": "json_object"}  # The code's own setting is what gets tried.
    assert len(seen) == len(replies)
    assert step.cost_usd <= safe_pr.MAX_CHECK_USD


def test_a_wrapped_reply_is_fine_when_the_code_unwraps_it(tmp_path, sent, monkeypatch):
    def answering(url, headers, payload, timeout=None):
        callguard.authorize_call(model="gateway", provider="gateway")
        return {"choices": [{"message": {"content": '```json\n{"a": 1}\n```'}, "finish_reason": "stop"}], "usage": {"cost": 0.00001}}

    monkeypatch.setattr("model_selector.providers.http_util.post_json", answering)
    code = JSON_CLIENT + '\n\ndef clean(text):\n    return text.replace("```json", "").replace("```", "")\n'
    changes = safe_pr.prepare(_run(_step(tmp_path, "s", "app.py", code)), tmp_path)
    assert changes.steps[0].status == "works"


def test_a_plain_text_call_is_still_tried_once(tmp_path, sent):
    safe_pr.prepare(_run(_step(tmp_path, "s", "app.py", OPENAI_CLIENT)), tmp_path)
    assert len(sent) == 1
