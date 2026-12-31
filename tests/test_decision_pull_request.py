"""A step that a decision model does best can go in the pull request, and the report counts only what can."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import urllib.error
from pathlib import Path

import pytest

from model_selector import ask_decision_template as template
from model_selector import callguard, modes, pr_screen, safe_pr
from model_selector.report.page import render_page

REFUND = '''from openai import OpenAI

client = OpenAI()


def refund_allowed(case: str) -> str:
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": "Refunds are allowed within 30 days."},
            {"role": "user", "content": "Is a refund allowed? Answer Yes or No.\\n\\n" + case},
        ],
        temperature=0,
    )
    return response.choices[0].message.content
'''
TICKET = '''import anthropic

client = anthropic.Anthropic(timeout=10)
RULES = """Sort the ticket. Pick one: billing, bug, or other."""


def classify(ticket: dict) -> str:
    prompt = f"{RULES}\\nTier: {ticket['tier']}\\nTicket: {ticket['body']}"
    try:
        message = client.messages.create(
            model="claude-sonnet-4", max_tokens=20, messages=[{"role": "user", "content": prompt}]
        )
        answer = message.content[0].text.strip().lower()
        return "engineering" if answer == "bug" else answer
    except Exception:
        return "other"
'''


@pytest.fixture
def sent(monkeypatch):
    calls: list[tuple[str, dict, dict]] = []

    def fake_post(url, headers, payload, timeout=None):
        callguard.authorize_call(model="gateway", provider="gateway")
        calls.append((url, headers, payload))
        if not url.endswith("/decisions"):
            return {"choices": [{"message": {"content": "yes"}, "finish_reason": "stop"}], "usage": {"cost": 0.0001}}
        criteria = payload["questions"]["decision"].get("criteria")
        answer = {"type": "choice", "choice": list(criteria)[0]} if criteria else {"type": "noul", "noul": 0.9}
        return {"answers": {"decision": answer}, "usage": {"input_tokens": 9, "output_tokens": 0, "cost": 0.000001}}

    monkeypatch.setattr("model_selector.providers.http_util.post_json", fake_post)
    monkeypatch.setattr("model_selector.catalog.load.public_openrouter_models", lambda: {})
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-key")
    callguard.record_approval("plan", {})
    callguard.set_spend_cap(1.0)
    return calls


def _step(repo: Path, step_id: str, file: str, source: str, task_type: str, **pick):
    from model_selector.scanners.scan import scan_repo

    path = repo / file
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(source.encode("utf-8"))
    return {
        "task_id": step_id,
        "group_name": step_id.capitalize(),
        "task_type": task_type,
        "pick": {"model": "liquid/d1.3", "provider": "openrouter", "tier": "decision", **pick},
        "evidence": {"call_sites": [site.to_dict() for site in scan_repo(repo) if site.file == file]},
    }


def _apply(repo: Path, patch: str) -> None:
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    done = subprocess.run(["git", "apply", "-"], cwd=repo, input=patch.encode(), capture_output=True)
    assert done.returncode == 0, done.stderr


def _load(monkeypatch, repo: Path, module: str, answer: dict):
    """Import the changed file and answer its requests, so the new code itself runs."""
    bodies = []

    class Opener:
        def open(self, request, timeout):
            bodies.append({**json.loads(request.data), "timeout": timeout, "key": request.unredirected_hdrs["Authorization"]})
            return io.BytesIO(json.dumps({"answers": {"decision": answer}}).encode())

    class Fake:
        def __init__(self, **settings):
            pass

    monkeypatch.setattr("urllib.request.build_opener", lambda *a: Opener())
    for name in ("openai", "anthropic"):
        fake = type(sys)(name)
        fake.OpenAI = fake.Anthropic = Fake
        monkeypatch.setitem(sys.modules, name, fake)
    for name in [name for name in sys.modules if name.split(".")[0] in {"app", "pkg", "ask_decision"}]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(repo))
    return __import__(module, fromlist=["x"]), bodies


def test_a_yes_no_step_becomes_a_question(tmp_path, sent, monkeypatch):
    run = {"decisions": [_step(tmp_path, "refund", "app.py", REFUND, "yes_no")]}
    changes = safe_pr.prepare(run, tmp_path)
    (step,) = changes.steps
    assert (step.status, step.question, step.new_routing, step.env_vars) == ("works", "yes/no", "OpenRouter", ["OPENROUTER_API_KEY"])
    assert changes.new_files == ["ask_decision.py"]
    ((url, headers, body),) = sent
    assert url == "https://openrouter.ai/api/v1/decisions" and headers["Authorization"] == "Bearer or-test-key"

    _apply(tmp_path, changes.patch)
    assert (tmp_path / "ask_decision.py").read_text(encoding="utf-8") == Path(template.__file__).read_text(encoding="utf-8")
    assert "# Sends your rules and the case as a yes/no question to Liquid D1.3 on OpenRouter." in (tmp_path / "app.py").read_text()
    app, bodies = _load(monkeypatch, tmp_path, "app", {"type": "noul", "noul": 0.2})
    assert app.refund_allowed("Bought 40 days ago") == "No"
    (real,) = bodies
    assert real["state"] == "Bought 40 days ago" and real["key"] == "Bearer or-test-key"
    # The test request is the one the new code sends, apart from the case itself.
    assert (real["model"], real["questions"]) == (body["model"], body["questions"])
    assert real["questions"]["decision"]["instructions"] == "Refunds are allowed within 30 days.\n\nIs a refund allowed? Answer Yes or No."

    text = safe_pr.pull_request_body(changes, run)
    assert "## New file" in text and "`ask_decision.py`" in text and "different kind of request" in text


def test_a_pick_one_step_keeps_its_values_apart_from_its_rules(tmp_path, sent, monkeypatch):
    run = {"decisions": [_step(tmp_path, "sort", "pkg/app.py", TICKET, "pick_one")]}
    changes = safe_pr.prepare(run, tmp_path)
    assert changes.steps[0].question == "pick-one" and changes.new_files == ["pkg/ask_decision.py"]
    _apply(tmp_path, changes.patch)
    updated = (tmp_path / "pkg" / "app.py").read_text(encoding="utf-8")
    assert "prompt" not in updated and "RULES\n" in updated  # The rules are still read from the one place they are set.
    app, bodies = _load(monkeypatch, tmp_path, "pkg.app", {"type": "choice", "choice": "bug"})
    assert app.classify({"tier": "gold", "body": "It crashes"}) == "engineering"
    assert bodies[0]["state"] == "tier: gold\nbody: It crashes" and bodies[0]["timeout"] == 10
    question = bodies[0]["questions"]["decision"]
    assert question["criteria"] == {"billing": "billing", "bug": "bug", "other": "other"}
    assert question["instructions"].startswith("Sort the ticket. Pick one: billing, bug, or other.") and "gold" not in question["instructions"]
    # It also runs as a plain script.
    monkeypatch.syspath_prepend(str(tmp_path / "pkg"))
    for name in ("app", "ask_decision"):
        sys.modules.pop(name, None)
    assert __import__("app").classify({"tier": "gold", "body": "x"}) == "engineering"


def test_windows_line_endings_are_kept(tmp_path, sent):
    run = {"decisions": [_step(tmp_path, "refund", "app.py", REFUND.replace("\n", "\r\n"), "yes_no")]}
    changes = safe_pr.prepare(run, tmp_path)
    assert changes.steps[0].status == "works"
    _apply(tmp_path, changes.patch)
    assert b"\n" not in (tmp_path / "app.py").read_bytes().replace(b"\r\n", b"")


def test_answers_are_spelled_the_way_the_code_checks_them(tmp_path, sent):
    lower = REFUND.replace("Answer Yes or No.", "Answer yes or no.")
    for number, (source, expected) in enumerate(
        [
            (lower, 'answers=("yes", "no")'),
            (lower.replace("return response.choices[0].message.content", 'return response.choices[0].message.content == "Yes"'), '# Returns "Yes" or "No".'),
            (REFUND + '\n\nif refund_allowed("x") == "yes":\n    print("ok")\n', 'answers=("yes", "no")'),
        ]
    ):
        repo = tmp_path / str(number)
        repo.mkdir()
        changes = safe_pr.prepare({"decisions": [_step(repo, "refund", "app.py", source, "yes_no")]}, repo)
        assert changes.steps[0].status == "works", changes.steps[0].reason
        assert expected in changes.patch


CALL = "client.chat.completions.create("
RETURN = "return response.choices[0].message.content"


@pytest.mark.parametrize(
    ("source", "task_type", "reason"),
    [
        (REFUND, "rank", "scores each option"),
        (REFUND, "writing", "rewritten by hand"),
        (REFUND.replace("temperature=0", "stream=True"), "yes_no", "(stream)"),
        (REFUND.replace("temperature=0", "tools=TOOLS"), "yes_no", "(tools)"),
        (REFUND.replace("temperature=0", "**extra"), "yes_no", "cannot read"),
        (REFUND.replace(RETURN, "return response.choices[0].message.content, response.usage"), "yes_no", "more of the reply"),
        (REFUND.replace(RETURN, "return response"), "yes_no", "more of the reply"),
        (REFUND.replace(RETURN, "return json.loads(response.choices[0].message.content)"), "yes_no", "takes the reply apart"),
        (REFUND.replace(RETURN, "a, b = response.choices[0].message.content.split('|')\n    return a"), "yes_no", "takes the reply apart"),
        (REFUND.replace("Answer Yes or No.", "Answer Yes or No and explain."), "yes_no", "asks for more"),
        (REFUND.replace("Answer Yes or No.", "Answer Yes or No, or say unknown."), "yes_no", "full list"),
        (REFUND.replace("Answer Yes or No.", "Answer ALLOW or DENY."), "yes_no", "full list"),
        (REFUND, "pick_one", "full list"),
        (TICKET.replace("Pick one: billing, bug, or other.", "Pick the best team."), "pick_one", "full list"),
        (REFUND.replace('+ case}', '+ TEMPLATE.format(case=case)}'), "yes_no", "fixed rules from the case"),
        (REFUND.replace('+ case}', '+ "Our policy: %s" % case}'), "yes_no", "fixed rules from the case"),
        (REFUND.replace(' + case}', '}'), "yes_no", "which part of this prompt is the case"),
        (REFUND.replace("from openai import OpenAI", "from openai import OpenAI\nfrom rules import POLICY").replace("+ case", "+ POLICY + case"), "yes_no", "another file"),
        (REFUND.replace("def refund", "async def refund").replace(CALL, "await " + CALL), "yes_no", "async"),
        (REFUND.replace('{"role": "system", "content": "Refunds', '{"role": "assistant", "content": "Refunds'), "yes_no", "conversation"),
        (REFUND.replace("import OpenAI", "import OpenAI, RateLimitError") + "\n\nRETRY = RateLimitError\n", "yes_no", "handles errors"),
        (REFUND.replace("OpenAI()", 'OpenAI(base_url="https://llm.corp.example/v1")'), "yes_no", "address of your own"),
        (REFUND.replace('model="gpt-4o"', 'model=os.environ["MODEL"]'), "yes_no", "not written in the code"),
        (REFUND + "\n\ndef ask_decision():\n    pass\n", "yes_no", "already has something named ask_decision"),
    ],
)
def test_anything_uncertain_is_left_out(tmp_path, sent, source, task_type, reason):
    changes = safe_pr.prepare({"decisions": [_step(tmp_path, "s", "app.py", source, task_type)]}, tmp_path)
    (step,) = changes.steps
    assert step.status == "left_out" and reason in step.reason
    assert changes.patch == "" and changes.new_files == [] and sent == []


def test_other_shapes_and_languages_are_left_out(tmp_path, sent):
    litellm = 'import litellm\n\n\ndef ask(t):\n    return litellm.completion(model="gpt-4o", messages=[{"role": "user", "content": "Yes or no: " + t}])\n'
    js = 'const r = await client.chat.completions.create({ model: "gpt-4o", messages: [{ role: "user", content: "Yes or no: " + t }] });\n'
    run = {"decisions": [_step(tmp_path, "one", "a.py", litellm, "yes_no"), _step(tmp_path, "two", "b.js", js, "yes_no")]}
    changes = safe_pr.prepare(run, tmp_path)
    assert "OpenAI's or Anthropic's library" in changes.steps[0].reason and "Python code so far" in changes.steps[1].reason
    assert sent == []


def test_a_file_with_that_name_is_never_overwritten(tmp_path, sent):
    (tmp_path / "ask_decision.py").write_text("mine = 1\n", encoding="utf-8")
    changes = safe_pr.prepare({"decisions": [_step(tmp_path, "s", "app.py", REFUND, "yes_no")]}, tmp_path)
    assert changes.steps[0].status == "left_out" and changes.patch == ""
    # The same file from an earlier pull request is used again.
    (tmp_path / "ask_decision.py").write_text(Path(template.__file__).read_text(encoding="utf-8"), encoding="utf-8")
    changes = safe_pr.prepare({"decisions": [_step(tmp_path, "s", "app.py", REFUND, "yes_no")]}, tmp_path)
    assert changes.steps[0].status == "works" and changes.new_files == [] and "/dev/null" not in changes.patch


def test_a_reply_without_a_clear_answer_fails_the_check(tmp_path, sent, monkeypatch):
    monkeypatch.setattr("model_selector.providers.http_util.post_json", lambda *a, **k: {"answers": {"decision": {"type": "refusal"}}})
    changes = safe_pr.prepare({"decisions": [_step(tmp_path, "s", "app.py", REFUND, "yes_no")]}, tmp_path)
    assert changes.steps[0].status == "failed" and "clear answer" in changes.steps[0].reason and changes.patch == ""


def test_the_new_file_raises_instead_of_guessing(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY is not set"):
        template.ask_decision("m", "q", "s")
    replies = [None, {}, {"answers": {}}, {"answers": {"decision": {"type": "refusal"}}}, {"answers": {"decision": {"noul": "0.9"}}}]
    for reply in replies:
        with pytest.raises(RuntimeError):
            template.read_answer(reply)
    with pytest.raises(RuntimeError, match="did not pick"):
        template.read_answer({"answers": {"decision": {"choice": "none"}}}, ["a", "b"])

    class Opener:
        def open(self, request, timeout):
            raise urllib.error.HTTPError("https://openrouter.ai", 401, "no", {}, None)

    monkeypatch.setenv("OPENROUTER_API_KEY", "secret-key-value")
    monkeypatch.setattr("urllib.request.build_opener", lambda *a: Opener())
    with pytest.raises(RuntimeError, match="HTTP 401") as raised:
        template.ask_decision("m", "q", "s")
    assert "secret-key-value" not in str(raised.value)


def test_the_screen_and_the_branch_hold_the_new_file(tmp_path, sent):
    repo = tmp_path / "repo"
    repo.mkdir()
    run = {"decisions": [_step(repo, "refund", "app.py", REFUND, "yes_no")]}
    for command in (["init", "-q"], ["add", "."], ["-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "x"]):
        subprocess.run(["git", *command], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
    changes = safe_pr.prepare(run, repo)
    lines = pr_screen.screen_lines(changes, set())
    assert "GPT-4o" in lines[0] and "Liquid D1.3" in lines[0]
    assert lines[1].strip() == "your code will send a yes/no question instead of a chat message"
    patch = tmp_path / "changes.patch"
    patch.write_bytes(changes.patch.encode())
    assert modes._commit_review_branch(repo, tmp_path / "out", {"code": str(patch)})
    shown = subprocess.run(["git", "show", "--stat", "model-selector/apply-decisions"], cwd=repo, capture_output=True, text=True).stdout
    assert "ask_decision.py" in shown and "app.py" in shown


def test_the_report_counts_only_what_the_pull_request_can_offer(tmp_path, sent):
    ready = _step(tmp_path, "refund", "app.py", REFUND, "yes_no")
    by_hand = _step(tmp_path, "sort", "sort.py", TICKET.replace("max_tokens=20", "max_tokens=20, stream=True").replace("claude-sonnet-4", "claude-haiku-4-5"), "pick_one")
    same = _step(tmp_path, "keep", "keep.py", REFUND, "yes_no", model="openai/gpt-4o", tier="frontier")
    run = {"decisions": [ready, by_hand, same]}
    path = tmp_path / "model-decisions.yaml"
    from model_selector.config import dump_yaml

    dump_yaml(path, {"version": 1, "kind": "model-decisions", "tasks": run["decisions"]})
    modes._note_offered_changes(run, tmp_path, path)
    assert sent == []  # Only the code is read.
    page = render_page(run, title="t")
    assert "Ready for a pull request: 1 change<" in page
    assert "Recommended, but you need to change the code yourself: 1<" in page
    hand = page.split("change the code yourself")[1].split("</div>")[0]
    assert "2. Sort" in hand and "Claude Haiku 4.5 → <b>Liquid D1.3" in hand and "(stream)" in hand and "Keep" not in hand
    offered = {step.step_id for step in safe_pr.prepare(run, tmp_path, decisions_path=path).offered}
    assert offered == {"refund"}


def test_the_report_promises_no_pull_request_when_the_code_was_not_checked(tmp_path, sent):
    page = render_page({"decisions": [_step(tmp_path, "refund", "app.py", REFUND, "yes_no")]}, title="t")
    assert "Ready for a pull request" not in page and "Recommended changes: 1" in page


@pytest.mark.parametrize(
    ("source", "task_type", "reason"),
    [
        (REFUND.replace("Answer Yes or No.", "Answer Yes or No. If you cannot tell, answer ESCALATE."), "yes_no", "full list"),
        (TICKET.replace("or other.", "or other. If none fit, reply 'needs review'."), "pick_one", "full list"),
        (REFUND.replace("OpenAI()", "OpenAI(http_client=PROXY)"), "yes_no", "(http_client)"),
    ],
)
def test_an_extra_answer_or_a_company_proxy_is_never_dropped(tmp_path, sent, source, task_type, reason):
    changes = safe_pr.prepare({"decisions": [_step(tmp_path, "s", "app.py", source, task_type)]}, tmp_path)
    assert changes.steps[0].status == "left_out" and reason in changes.steps[0].reason
    assert changes.patch == "" and sent == []


def test_naming_an_allowed_answer_again_is_fine(tmp_path, sent):
    source = REFUND.replace("Answer Yes or No.", "Answer ONLY Yes or No. If the date is missing, answer NO.")
    assert safe_pr.prepare({"decisions": [_step(tmp_path, "s", "app.py", source, "yes_no")]}, tmp_path).steps[0].status == "works"


def _offered(repo, source, sent, task_type="yes_no", file="app.py"):
    run = {"decisions": [_step(repo, "s", file, source, task_type)]}
    changes = safe_pr.prepare(run, repo)
    assert changes.steps[0].status == "works", changes.steps[0].reason
    _apply(repo, changes.patch)
    return (repo / file).read_text(encoding="utf-8"), safe_pr.pull_request_body(changes, run)


SELF = """from openai import OpenAI


class Desk:
    def __init__(self):
        self.client = OpenAI()

    def allowed(self, case):
        reply = self.client.chat.completions.create(
            model="gpt-4o", messages=[{"role": "user", "content": "Is it allowed? Answer yes or no: " + case}]
        )
        return reply.choices[0].message.content
"""


@pytest.mark.parametrize(
    ("source", "task_type", "use"),
    [
        (REFUND, "yes_no", "app.refund_allowed('x')"),
        (REFUND.replace("from openai import OpenAI", "import openai").replace("OpenAI()", "openai.OpenAI()"), "yes_no", "app.refund_allowed('x')"),
        (
            REFUND.replace("from openai", "import os\nfrom openai").replace(
                "client = OpenAI()", 'KEY = os.environ["OPENAI_API_KEY"]\nclient = OpenAI(api_key=KEY)  # shared'
            ),
            "yes_no",
            "app.refund_allowed('x')",
        ),
        (TICKET, "pick_one", "app.classify({'tier': 'a', 'body': 'b'})"),
        (SELF, "yes_no", "app.Desk().allowed('x')"),
        (REFUND.replace("client = OpenAI()\n\n\n", "").replace("    response =", "    client = OpenAI()\n    response ="), "yes_no", "app.refund_allowed('x')"),
        (REFUND.replace("client = OpenAI()\n\n\n", "").replace("client.chat", "OpenAI().chat"), "yes_no", "app.refund_allowed('x')"),
    ],
)
def test_the_changed_file_loads_without_the_old_key_or_library(tmp_path, sent, source, task_type, use):
    # A sibling with its own connection must not keep this one alive.
    (tmp_path / "main.py").write_text("from openai import OpenAI\nimport app\n\nclient = OpenAI()\n", encoding="utf-8")
    updated, body = _offered(tmp_path, source, sent, task_type)
    assert "OpenAI" not in updated and "anthropic" not in updated.lower() and "OPENAI_API_KEY" not in updated
    assert "old service" not in body and "\n\n\n\n" not in updated
    code = (
        "import sys\nsys.modules['openai'] = sys.modules['anthropic'] = None\n"  # Any import of either one now fails.
        "import ask_decision\nask_decision.ask_decision = lambda **k: (k.get('options') or ['', 'ok'])[1]\n"
        f"import app\nassert {use}\n"
    )
    # No API key of any kind. Windows needs SystemRoot to start Python at all.
    env = {"PATH": "", "PYTHONPATH": str(tmp_path), **{name: os.environ[name] for name in ("SYSTEMROOT", "SystemRoot") if name in os.environ}}
    done = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize(
    ("extra", "other"),
    [
        ('\n\ndef names():\n    return client.models.list()\n', ""),
        ("", "from app import client\n"),
        ("", "import app\n\nprint(app.client)\n"),
        ("", "import app as a\n\nprint(a.client)\n"),
        ('\n\n__all__ = ["client"]\n', ""),
        ("", 'from unittest.mock import patch\n\n\n@patch("app.client")\ndef test_x(fake):\n    pass\n'),
    ],
)
def test_a_connection_that_is_used_elsewhere_stays(tmp_path, sent, extra, other):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_other.py").write_text(other, encoding="utf-8")
    updated, body = _offered(tmp_path, REFUND + extra, sent)
    assert "from openai import OpenAI\n" in updated and "client = OpenAI()\n" in updated
    assert "The connection to the old service stays in `app.py`" in body


def test_only_the_unused_name_leaves_the_import(tmp_path, sent):
    source = REFUND.replace("import OpenAI", "import OpenAI, NOT_GIVEN") + "\n\nEMPTY = NOT_GIVEN\n"
    updated, _body = _offered(tmp_path, source, sent)
    assert "from openai import NOT_GIVEN\n" in updated and "OpenAI()" not in updated


def test_a_shared_connection_goes_only_when_both_calls_moved(tmp_path, sent):
    second = REFUND.split("client = OpenAI()")[1].replace("refund_allowed", "exchange_allowed")
    source = REFUND + second
    one = _step(tmp_path, "one", "app.py", source, "yes_no")
    sites = one["evidence"]["call_sites"]
    two = {**one, "task_id": "two", "evidence": {"call_sites": sites[1:]}}
    one["evidence"] = {"call_sites": sites[:1]}
    changes = safe_pr.prepare({"decisions": [one, two]}, tmp_path)
    assert "-client = OpenAI()" in changes.patch and changes.still_connected == []
    left = changes.without({"two"})
    assert "-client = OpenAI()" not in left.patch and left.still_connected == ["app.py"]
