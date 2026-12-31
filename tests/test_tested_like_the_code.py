"""Every model is tested with the request the person's own code sends."""

from __future__ import annotations

import copy
import json
import sys
import types

import pytest

from model_selector import code_request
from model_selector.budget import estimate_run
from model_selector.callguard import call_purpose, record_approval
from model_selector.engine import _fingerprint, run_eval
from model_selector.graders.registry import grade
from model_selector.models import Candidate, EvalCase, ModelOutput, TaskSpec
from model_selector.modes import _tasks_from_sites
from model_selector.providers.base import render_prompt
from model_selector.report.page import _step
from model_selector.report.render import render_markdown
from model_selector.safe_pr import prepare
from model_selector.scanners.scan import scan_js, scan_python, scan_repo

ORDERS = '''
from openai import OpenAI

client = OpenAI()


def order_details(message: str) -> str:
    reply = client.chat.completions.create(
        model="gpt-4o",
        %s
        messages=[
            {"role": "system", "content": "Return JSON with keys order_number, item."},
            {"role": "user", "content": message},
        ],
    )
    return reply.choices[0].message.content
'''
JSON_MODE = 'response_format={"type": "json_object"},'
GOOD = json.dumps({"order_number": "48213", "item": "kettle"})


def orders_task(settings: str = JSON_MODE, source: str = ORDERS) -> TaskSpec:
    task = _tasks_from_sites(scan_python(source % settings if "%s" in source else source, "orders.py"))[0]
    task.task_type = task.grader = "extraction"
    return task


def request_of(source: str) -> dict:
    return next(site.request for site in scan_python(source, "step.py") if site.request)


def sent_by(task: TaskSpec, cand: Candidate, case_input="My kettle broke") -> Candidate:
    from dataclasses import replace

    return replace(cand, sent_as=code_request.for_case(code_request.step_requests(task)[0], task, case_input, cand))


def model(provider: str = "openrouter", name: str = "google/gemma-3-12b-it", **more) -> Candidate:
    return Candidate(id=name, tier="small", model=name, provider=provider, **more)


class Service:
    """Stands in for every provider's HTTP call, and keeps what was sent."""

    def __init__(self, monkeypatch, replies=None, error=None):
        self.bodies: list[dict] = []
        self.replies = list(replies or [])
        self.error = error
        for name in ("openrouter", "hosts", "litellm_provider"):
            monkeypatch.setattr(f"model_selector.providers.{name}.post_json", self)
        for key in ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
            monkeypatch.setenv(key, "test")
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
        record_approval("plan")
        record_approval("spend")

    def __call__(self, url, headers, body, *_):
        self.bodies.append(copy.deepcopy(body))
        problem = self.error(body) if self.error else None
        if problem:
            raise RuntimeError(problem)
        reply = self.replies[(len(self.bodies) - 1) % len(self.replies)] if self.replies else GOOD
        text, reason = reply if isinstance(reply, tuple) else (reply, "stop")
        if "/messages" in url:
            return {"content": [{"type": "text", "text": text}], "stop_reason": reason, "usage": {}}
        if "generateContent" in url:
            return {"candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": reason}]}
        return {"choices": [{"message": {"content": text}, "finish_reason": reason}], "usage": {"cost": 0.0}}


def call(candidate: Candidate, task: TaskSpec | None = None) -> ModelOutput:
    from model_selector.providers.registry import RouterProvider

    with call_purpose("benchmark"):
        return RouterProvider().complete(candidate, task or TaskSpec(id="t", name="t", task_type="extraction"), "in", "prompt")


def evaluate(task: TaskSpec, *candidates: Candidate, cases: int = 4, tmp_path, **cfg):
    rows = [EvalCase(id=f"c{n}", task_id=task.id, input=f"message {n}", expected=json.loads(GOOD), source="synthetic") for n in range(cases)]
    base = {"provider": "openrouter", "budget_usd": 5.0, "early_prune": False, "checkpoint_path": str(tmp_path / "state.json")}
    base["targets"] = {"default": {"accuracy": 0.85}}
    return run_eval([task], {task.id: rows}, {**base, **cfg}, candidates_by_task={task.id: list(candidates)}, provider=_Router())


class _Router:
    def complete(self, candidate, task, case_input, prompt):
        from model_selector.providers.registry import RouterProvider

        return RouterProvider().complete(candidate, task, case_input, prompt)

    decide = complete


@pytest.fixture(autouse=True)
def _approved():
    from model_selector.gates import configure

    configure(flags={"plan", "send", "spend", "judge"})


# --- reading the code --------------------------------------------------------------


@pytest.mark.parametrize(
    ("written", "name", "value"),
    [
        ('response_format={"type": "json_object"},', "response_format", {"type": "json_object"}),
        ("temperature=0,", "temperature", 0),
        ("top_p=0.9,", "top_p", 0.9),
        ("frequency_penalty=0.5,", "frequency_penalty", 0.5),
        ("presence_penalty=-1,", "presence_penalty", -1),
        ("seed=7,", "seed", 7),
        ("max_tokens=64,", "max_tokens", 64),
        ("max_completion_tokens=64,", "max_completion_tokens", 64),
        ('stop=["END"],', "stop", ["END"]),
        ('extra_body={"top_k": 40},', "top_k", 40),
    ],
)
def test_each_setting_is_read_and_sent_unchanged(monkeypatch, written, name, value):
    service = Service(monkeypatch)
    task = orders_task(written)
    assert task.call_sites[0]["request"]["settings"] == {name: value}
    for provider in ("openrouter", "openai"):
        assert call(sent_by(task, model(provider, "openai/gpt-4o"))).error is None
        body = service.bodies[-1]
        assert body[name] == value
        assert body["messages"] == [
            {"role": "system", "content": "Return JSON with keys order_number, item."},
            {"role": "user", "content": "My kettle broke"},
        ]
        assert "temperature" not in body or name == "temperature"  # The code sets none, so none is added.


def test_only_values_written_in_the_code_are_kept():
    request = request_of(ORDERS % "temperature=settings.heat, max_tokens=64, timeout=5,")
    assert request["settings"] == {"max_tokens": 64}
    assert request["unread"] == ["temperature"]
    request = request_of(ORDERS % "temperature=0, **options,")
    assert request["settings"] == {"temperature": 0} and request["unread"] == ["**"]


def test_wording_built_in_the_code_is_followed():
    source = '''
from openai import OpenAI
client = OpenAI()
RULES = "Food is never refunded."
ASK = "Rules: {rules} Case: {case}"
def f(case):
    prompt = ASK.format(rules=RULES, case=case)
    client.chat.completions.create(model="gpt-4o", messages=[{"role": "user", "content": prompt}])
'''
    assert request_of(source)["messages"] == [{"role": "user", "parts": ["Rules: Food is never refunded. Case: ", {"value": "case"}]}]


@pytest.mark.parametrize(
    "content",
    ["build(message)", "message if short else 'Say it again, please'", '"Sort: " + pick(message)'],
)
def test_wording_the_tool_cannot_follow_is_not_guessed_at(content):
    source = ORDERS.replace('"content": message}', f'"content": {content}}}')
    assert request_of(source % "temperature=0,")["messages"] is None


def test_history_tools_and_changed_lists_keep_the_usual_wording():
    history = ORDERS.replace('            {"role": "user"', '            *history,\n            {"role": "user"')
    assert request_of(history % "temperature=0,")["messages"] is None
    assert request_of(ORDERS % "temperature=0, tools=TOOLS,")["messages"] is None
    grown = '''
import litellm
def f(q):
    rows = [{"role": "user", "content": "Sort this: " + q}]
    rows.append({"role": "user", "content": "Be brief"})
    litellm.completion(model="gpt-4o", messages=rows, temperature=0)
'''
    assert request_of(grown)["messages"] is None


def test_anthropic_langchain_responses_and_web_requests_are_read():
    claude = '''
import anthropic
client = anthropic.Anthropic()
def f(q):
    client.messages.create(model="claude-sonnet-4-5", max_tokens=9, stop_sequences=["X"], system="Answer yes or no.",
        messages=[{"role": "user", "content": q}])
'''
    assert request_of(claude) == {
        "api": "messages",
        "settings": {"max_tokens": 9, "stop_sequences": ["X"]},
        "unread": [],
        "messages": [{"role": "system", "parts": ["Answer yes or no."]}, {"role": "user", "parts": [{"value": "q"}]}],
    }
    chain = '''
from langchain_openai import ChatOpenAI
llm = ChatOpenAI(model="gpt-4o", temperature=0, max_tokens=20)
def f(q):
    return llm.invoke(f"Summarise this: {q}")
'''
    assert request_of(chain)["settings"] == {"temperature": 0, "max_completion_tokens": 20}
    newer = '''
from openai import OpenAI
client = OpenAI()
def f(q):
    client.responses.create(model="gpt-4o", instructions="Return JSON.", input=q, max_output_tokens=9, text={"format": {"type": "json_object"}})
'''
    assert request_of(newer)["settings"] == {"max_completion_tokens": 9, "response_format": {"type": "json_object"}}
    web = '''
import requests
def f(q):
    requests.post("https://openrouter.ai/api/v1/chat/completions", json={"model": "a/b", "temperature": 1,
        "messages": [{"role": "user", "content": "Sort this: " + q}]})
'''
    assert request_of(web)["settings"] == {"temperature": 1}


def test_javascript_settings_and_wording_are_read():
    source = '''
import OpenAI from "openai";
const client = new OpenAI();
const RULES = "Never refund food.";
export async function sort(message: string, options) {
  return client.chat.completions.create({
    model: "gpt-4o",
    response_format: { type: "json_object" },
    temperature: 0,
    max_tokens: 64,
    stop: ["END"],
    messages: [
      { role: "system" as const, content: `Return JSON. ${RULES}` },
      { role: "user", content: message.trim() },
    ],
  });
}
'''
    request = scan_js(source, "sort.ts")[0].request
    assert request["settings"] == {"response_format": {"type": "json_object"}, "temperature": 0, "max_tokens": 64, "stop": ["END"]}
    assert request["messages"] == [
        {"role": "system", "parts": ["Return JSON. Never refund food."]},
        {"role": "user", "parts": [{"value": "message"}]},
    ]
    unclear = source.replace("message.trim()", "build(message)").replace("temperature: 0", "temperature: options.heat").replace("stop:", "...options, stop:")
    request = scan_js(unclear, "sort.ts")[0].request
    assert request["messages"] is None and request["unread"] == ["**", "temperature"]


# --- each service -------------------------------------------------------------------


def test_anthropic_gets_the_system_text_and_its_own_names(monkeypatch):
    service = Service(monkeypatch)
    task = orders_task('temperature=0, max_completion_tokens=64, stop="END",')
    assert call(sent_by(task, model("anthropic", "claude-haiku-4-5"))).error is None
    assert service.bodies == [
        {
            "model": "claude-haiku-4-5",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "My kettle broke"}],
            "temperature": 0,
            "stop_sequences": ["END"],
            "system": "Return JSON with keys order_number, item.",
        }
    ]


def test_code_for_anthropics_library_is_translated_for_chat_services(monkeypatch):
    service = Service(monkeypatch)
    source = '''
import anthropic
client = anthropic.Anthropic()
def f(q):
    client.messages.create(model="claude-sonnet-4-5", max_tokens=9, stop_sequences=["X"], system="Answer yes or no.",
        messages=[{"role": "user", "content": q}])
'''
    task = _tasks_from_sites(scan_python(source, "f.py"))[0]
    call(sent_by(task, model("openrouter")))
    call(sent_by(task, model("openai", "gpt-4o")))
    router, openai = service.bodies
    assert (router["max_tokens"], router["stop"]) == (9, ["X"]) and "stop_sequences" not in router
    assert openai["max_completion_tokens"] == 9 and "max_tokens" not in openai
    assert router["messages"][0] == {"role": "system", "content": "Answer yes or no."}


def test_litellm_library_gets_the_same_request(monkeypatch):
    seen = {}

    def completion(**kwargs):
        seen.update(kwargs)
        choice = types.SimpleNamespace(message=types.SimpleNamespace(content="{}"), finish_reason="stop")
        return types.SimpleNamespace(choices=[choice], usage=None, _hidden_params={"response_cost": 0.0})

    monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(completion=completion))
    from model_selector.providers.litellm_provider import LiteLLMProvider

    task = orders_task(JSON_MODE + "temperature=0, max_tokens=64,")
    output = LiteLLMProvider().complete(sent_by(task, model("custom", "x/y")), task, "in", "prompt")
    assert output.error is None and code_request.finish_reason(output) == "stop"
    assert seen["response_format"] == {"type": "json_object"} and seen["max_tokens"] == 64 and seen["temperature"] == 0
    assert [row["role"] for row in seen["messages"]] == ["system", "user"]

    def refuses(**kwargs):
        raise ValueError("UnsupportedParamsError: x/y does not support parameters: ['response_format']")

    monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(completion=refuses))
    output = LiteLLMProvider().complete(sent_by(task, model("custom", "x/y")), task, "in", "prompt")
    assert output.error == "setting refused: response_format"


def test_litellm_proxy_and_gemini_get_the_settings(monkeypatch):
    service = Service(monkeypatch)
    monkeypatch.setenv("LITELLM_BASE_URL", "https://proxy.example.com")
    task = orders_task(JSON_MODE + "temperature=0, max_tokens=64,")
    call(sent_by(task, model("litellm", "x/y")))
    call(sent_by(task, model("gemini", "gemini-2.0-flash")))
    proxy, gemini = service.bodies
    assert proxy["response_format"] == {"type": "json_object"} and proxy["max_tokens"] == 64
    assert gemini["generationConfig"] == {"temperature": 0, "responseMimeType": "application/json", "maxOutputTokens": 64}
    assert gemini["systemInstruction"]["parts"][0]["text"].startswith("Return JSON")


# --- refused settings -----------------------------------------------------------------


@pytest.mark.parametrize("provider", ["openrouter", "openai"])
def test_a_refused_setting_fails_the_model_and_is_named(monkeypatch, tmp_path, provider):
    service = Service(monkeypatch, error=lambda body: "provider returned HTTP 400 unsupported response_format" if "response_format" in body else None)
    result = evaluate(orders_task(), model(provider, "openai/gpt-4o-mini"), tmp_path=tmp_path)
    row = result["results"][0]
    assert row["invalid"] and not row["clears_bar"] and not result["decisions"][0]["pick"]["model"]
    assert list(row["metrics"]["error_details"]) == ["does not accept a setting your code uses (response_format)"]
    assert len(service.bodies) == 1  # Never sent again without the setting, and not repeated for each case.


def test_anthropic_has_no_json_setting_so_only_the_current_model_is_excused(monkeypatch, tmp_path):
    service = Service(monkeypatch)
    row = evaluate(orders_task(), model("anthropic", "claude-haiku-4-5"), tmp_path=tmp_path)["results"][0]
    assert row["invalid"] and service.bodies == []
    source = "import litellm\n\n\ndef f(q):\n    litellm.completion(model='claude-haiku-4-5', response_format={'type': 'json_object'},\n        messages=[{'role': 'user', 'content': 'Return JSON for: ' + q}])\n"
    row = evaluate(orders_task(source=source), model("anthropic", "claude-haiku-4-5"), tmp_path=tmp_path)["results"][0]
    assert row["quality"] == 1.0 and "response_format" not in service.bodies[0]


def test_only_the_tools_own_limit_is_dropped_when_refused(monkeypatch):
    service = Service(monkeypatch, error=lambda body: "provider returned HTTP 400 unsupported max_tokens" if "max_tokens" in body else None)
    assert call(sent_by(orders_task(), model("openai", "o4-mini"))).error is None
    assert "max_tokens" in service.bodies[0] and "max_tokens" not in service.bodies[1]
    assert service.bodies[1]["response_format"] == {"type": "json_object"}
    output = call(sent_by(orders_task("max_tokens=64,"), model("openai", "o4-mini")))
    assert output.error == "setting refused: max_tokens"


def test_the_http_layer_names_the_codes_own_settings(monkeypatch):
    from model_selector.providers import http_util

    response = types.SimpleNamespace(status_code=400, text="Invalid value: top_p is not allowed here", headers={}, content=b"")
    assert http_util._unsupported_param_hint(response) == ""
    with http_util.name_settings(["top_p", "stop"]):
        assert http_util._unsupported_param_hint(response) == " unsupported top_p"


# --- scoring ----------------------------------------------------------------------------


def test_empty_json_replies_lower_the_score(monkeypatch, tmp_path):
    Service(monkeypatch, replies=[GOOD, "{}"])
    result = evaluate(orders_task(), model(), tmp_path=tmp_path)
    row = result["results"][0]
    assert row["quality"] == 0.5 and row["n_scored"] == 4 and not row["clears_bar"]
    assert row["metrics"]["empty_answers"] == 2


@pytest.mark.parametrize("reply", ["", "{}", "[]", '{"": {}}', "Sure! Here it is", "```json\n" + GOOD + "\n```", '{"order_number": "48213", "it', '{"other": 1}'])
def test_replies_the_code_cannot_use_are_wrong_not_skipped(monkeypatch, tmp_path, reply):
    Service(monkeypatch, replies=[GOOD, GOOD, GOOD, reply])
    row = evaluate(orders_task(JSON_MODE + "max_tokens=64,"), model(), tmp_path=tmp_path)["results"][0]
    assert (row["quality"], row["n_scored"], row["n_errors"]) == (0.75, 4, 0)


def test_a_reply_cut_off_by_the_codes_limit_is_wrong_and_not_retried_with_more_room(monkeypatch, tmp_path):
    service = Service(monkeypatch, replies=[("", "length")])
    row = evaluate(orders_task(JSON_MODE + "max_tokens=64,"), model(), tmp_path=tmp_path)["results"][0]
    assert row["quality"] == 0 and len(service.bodies) == 4
    assert {body["max_tokens"] for body in service.bodies} == {64}


def test_only_the_tools_own_limit_earns_a_second_try(monkeypatch, tmp_path):
    service = Service(monkeypatch, replies=[("", "length"), GOOD, GOOD, GOOD, GOOD])
    row = evaluate(orders_task(), model(), tmp_path=tmp_path)["results"][0]
    assert row["quality"] == 1.0
    assert service.bodies[1]["max_tokens"] > service.bodies[0]["max_tokens"]
    assert all("reasoning" not in body for body in service.bodies)  # The code asks for none.


def test_calls_that_differ_take_turns(monkeypatch, tmp_path):
    service = Service(monkeypatch)
    both = ORDERS % JSON_MODE + (ORDERS % "temperature=1,").replace("order_details", "order_again")
    task = orders_task(source=both)
    result = evaluate(task, model(), tmp_path=tmp_path)
    assert ["response_format" in body for body in service.bodies] == [True, False, True, False]
    assert result["decisions"][0]["evidence"]["code_settings"] == "Tested with your code's settings: JSON reply; temperature 1."


def test_unreadable_answers_are_never_right():
    def score(task_type, expected, text, **more):
        task = TaskSpec(id="t", name="t", task_type=task_type, choices=["Refund", "Delivery"])
        return grade(task, EvalCase(id="c", task_id="t", input="x", expected=expected), ModelOutput(text=text, **more)).passed

    for text in ("{}", "[]", "", "I am not sure what you mean by that".replace("not ", "un"), "null"):
        assert not score("yes_no", "no", text)
        assert not score("yes_no", "yes", text)
        assert not score("pick_one", "Refund", text)
        assert not score("extraction", {"item": "kettle"}, text)
        assert not score("rank", ["A", "B"], text)
        assert not score("writing", "The kettle will be replaced this week.", text)
        assert not score("code", "42", text)
    assert score("yes_no", "no", "No.") and score("yes_no", "yes", "Yes, it is allowed")
    assert score("yes_no", "no", "It is not allowed") and score("yes_no", "yes", '{"allowed": true, "reason": "unused"}')
    assert score("yes_no", "no", '{"allowed": false, "reason": "opened"}') and score("yes_no", "yes", '{"p_yes": 0.8}')


def test_a_live_judge_is_not_asked_about_an_empty_reply(monkeypatch, tmp_path):
    service = Service(monkeypatch, replies=["{}"])
    task = TaskSpec(id="w", name="w", task_type="writing", prompt="Write a reply")
    cfg = {"judge_model": "openai/gpt-4o-mini", "judge_family": "openai"}
    row = evaluate(task, model(), tmp_path=tmp_path, **cfg)["results"][0]
    assert row["quality"] == 0 and len(service.bodies) == 4


# --- nothing else changes ----------------------------------------------------------------


def test_a_step_with_nothing_read_from_code_is_asked_exactly_as_before(monkeypatch, tmp_path):
    service = Service(monkeypatch)
    task = TaskSpec(id="orders", name="orders", task_type="extraction", prompt="Get the order", fields=["item"], call_sites=[{"file": "a.py", "line": 1}])
    result = evaluate(task, model(), cases=1, tmp_path=tmp_path)
    prompt = "Get the order\nExtract fields: item as JSON.\n\nInput:\nmessage 0"
    assert json.dumps(service.bodies[0]) == json.dumps(
        {
            "model": "google/gemma-3-12b-it",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": 1200,
            "usage": {"include": True},
        }
    )
    assert "code_settings" not in result["decisions"][0]["evidence"]
    assert "sent_as" not in model().to_dict()
    assert "request" not in scan_python("import litellm\nlitellm.completion(model=m, messages=rows)", "a.py")[0].to_dict()


def test_wording_from_a_design_file_is_kept_with_the_codes_settings(monkeypatch, tmp_path):
    service = Service(monkeypatch)
    task = orders_task()
    task.prompt = "Find the order as JSON"
    evaluate(task, model(), cases=1, tmp_path=tmp_path)
    assert service.bodies[0]["messages"] == [{"role": "user", "content": render_prompt(task, "message 0")}]
    assert service.bodies[0]["response_format"] == {"type": "json_object"}


def test_practice_runs_and_decision_models_are_not_affected():
    from model_selector.engine import _requests_for

    requests = code_request.step_requests(orders_task())
    assert _requests_for(model(), requests) == requests
    assert _requests_for(Candidate(id="d", tier="decision", model="liquid/d1.3", provider="openrouter"), requests) == []
    assert _requests_for(Candidate(id="m", tier="small", model="mock-slm", provider="mock"), requests) == []
    assert _requests_for(Candidate(id="r", tier="code", model="code", provider="code"), requests) == []


def test_settings_are_part_of_the_saved_score_and_the_estimate():
    task, other = orders_task("max_tokens=40,"), orders_task("max_tokens=50,")
    cases = [EvalCase(id="c", task_id=task.id, input="x", expected={"item": "y"})]
    marks = [_fingerprint(task, cases, model(), {}, 1, code_request.step_requests(item)) for item in (task, other)]
    marks += [_fingerprint(task, cases, model(), {}, 1), _fingerprint(task, cases, model(), {}, 1, [])]
    assert marks[0] != marks[1] and marks[2] == marks[3] and marks[0] != marks[2]

    def tokens(item):
        plan = estimate_run([item], {item.id: cases}, [], 1, 5.0, judge_calls=False, candidates_by_task={item.id: [model()]})
        return plan.breakdown[0]["input_tokens"], plan.breakdown[0]["output_tokens"]

    layout = {"type": "json_schema", "json_schema": {"name": "order", "schema": {"type": "object", "description": "word " * 900}}}
    assert tokens(task)[1] == 40 and tokens(other)[1] == 50
    assert tokens(orders_task(f"response_format={layout!r},"))[0] > 1000


def test_how_to_answer_is_added_only_when_the_code_does_not_say(monkeypatch):
    plain = ORDERS.replace("Return JSON with keys order_number, item.", "Which kind of message is this?")
    task = orders_task("", plain)
    task.task_type, task.choices = "pick_one", ["Refund", "Delivery"]
    assert "Pick exactly one of: Refund, Delivery" in sent_by(task, model()).sent_as["messages"][-1]["content"]
    for settings in (JSON_MODE, "max_tokens=5,"):
        limited = orders_task(settings, plain)
        limited.task_type, limited.choices = "pick_one", ["Refund", "Delivery"]
        assert sent_by(limited, model()).sent_as["messages"][-1]["content"] == "My kettle broke"


PICK = """
from openai import OpenAI
client = OpenAI()

def sort(text):
    return client.chat.completions.create(model="gpt-4o", %s messages=[{"role": "user", "content": "%s" + text}])
"""


@pytest.mark.parametrize(
    "kind,settings,wording,added",
    [
        ("pick_one", "", "Pick one: Refund or Delivery. ", "Reply with only that option"),
        ("pick_one", "max_tokens=200,", "Pick one: Refund or Delivery. ", "Reply with only that option"),
        ("pick_one", "", "Pick one: Refund or Delivery. Reply with the label only. ", ""),
        ("rank", "", "Rank these playbooks. ", "ranked array"),
        ("rank", "", "Rank these playbooks as JSON. ", ""),
        ("yes_no", "", "There is no rush. Is this urgent? ", "Answer yes or no"),
        ("yes_no", "", "Is this urgent? Yes/No: ", ""),
        ("extraction", "", "Extract the order as JSON. ", "Extract fields: order_number, item"),
        ("extraction", JSON_MODE, "Extract the order as JSON. ", "Extract fields: order_number, item"),
        ("extraction", JSON_MODE, "Return JSON with order_number, item. ", ""),
    ],
)
def test_models_are_told_how_to_answer_when_marking_needs_it(kind, settings, wording, added):
    """Without this, right answers given as an essay or under other field names were marked wrong."""
    task = _tasks_from_sites(scan_python(PICK % (settings, wording), "sort.py"))[0]
    task.task_type = kind
    task.choices = ["Refund", "Delivery"] if kind == "pick_one" else []
    task.fields = ["order_number", "item"] if kind == "extraction" else []
    sent = sent_by(task, model()).sent_as["messages"][-1]["content"]
    assert sent.startswith(wording + "My kettle broke")
    assert added in sent if added else sent == wording + "My kettle broke"


@pytest.mark.parametrize(
    "reply,expected",
    [
        ("Yes, it is not past 30 days.", "yes"),
        ("**Yes**\nNone of the exclusions apply", "yes"),
        ("The answer is yes, because it isn't late.", "yes"),
        ("It is not late.\nAnswer: yes", "yes"),
        ('{"answer": "Yes, not late"}', "yes"),
        ("No. Yes would need a receipt.", "no"),
        ("This is not supported.", "no"),
    ],
)
def test_the_explanation_does_not_turn_a_yes_into_a_no(reply, expected):
    task = TaskSpec(id="t", name="t", task_type="yes_no", grader="yes_no")
    for wanted in ("yes", "no"):
        case = EvalCase(id="1", task_id="t", input="x", expected=wanted)
        assert grade(task, case, ModelOutput(text=reply)).passed == (wanted == expected)


def test_two_values_with_the_same_last_name_are_not_one_value():
    source = PICK.replace('"%s" + text', 'f"Compare {text.body} with {client.body}"') % ""
    assert [part["value"] for part in request_of(source)["messages"][0]["parts"] if isinstance(part, dict)] == ["body", "client.body"]
    script = """import OpenAI from "openai";
import rules from "./rules";
const client = new OpenAI();
export const compare = (a, b) => client.chat.completions.create({ model: "gpt-4o", temperature: 0, messages: [{ role: "user", content: `%s` }] });
"""
    request = scan_js(script % "Compare ${a.body} with ${b.body}", "a.ts")[0].request
    assert [part["value"] for part in request["messages"][0]["parts"] if isinstance(part, dict)] == ["body", "b.body"]
    assert scan_js(script % "${rules.main} Now answer the question", "a.ts")[0].request["messages"] is None


@pytest.mark.parametrize("line", ['text.replace("```json", "")', 're.search(r"\\{.*\\}", text, re.S)', 'text.startswith("```")'])
def test_a_wrapped_reply_is_right_when_the_code_unwraps_it(monkeypatch, tmp_path, line):
    source = ORDERS % JSON_MODE + f"\n\nimport re\n\ndef clean(text):\n    return {line}\n"
    Service(monkeypatch, replies=["```json\n" + GOOD + "\n```", "```json\n{}\n```"])
    row = evaluate(orders_task(source=source), model(), tmp_path=tmp_path)["results"][0]
    assert row["quality"] == 0.5  # An empty result is still wrong.


def test_code_that_does_not_unwrap_is_not_taken_for_code_that_does():
    assert not code_request.reads_wrapped('RULES.replace("{ticket}", text)\n"Do not use ```json"\ntext.split("\\n")')


def test_stop_text_that_belongs_to_unread_wording_is_not_sent():
    source = """
import anthropic
client = anthropic.Anthropic()

def ask(text):
    return client.messages.create(model="claude-haiku-4-5", max_tokens=300, stop_sequences=["```"],
        messages=[{"role": "user", "content": "Return the order as JSON: " + text}, {"role": "assistant", "content": "```json"}])
"""
    task = _tasks_from_sites(scan_python(source, "ask.py"))[0]
    assert sent_by(task, model()).sent_as["settings"] == {"max_tokens": 300}


# --- the report and the pull request ----------------------------------------------------


def test_the_report_has_one_line_only_when_settings_were_read(monkeypatch, tmp_path):
    Service(monkeypatch)
    line = "Tested with your code's settings: JSON reply, temperature 0, up to 64 tokens."
    result = evaluate(orders_task(JSON_MODE + "temperature=0, max_tokens=64,"), model(), tmp_path=tmp_path)
    decision = result["decisions"][0]
    assert decision["evidence"]["code_settings"] == line
    assert _step(1, decision).count("Tested with your code") == 1
    assert line in render_markdown(result, title="Report")
    assert all("request" not in site for site in decision["evidence"]["call_sites"])
    assert (decision["pick"]["temperature"], decision["pick"]["max_tokens"], decision["pick"]["output_mode"]) == (0, 64, "json")
    plain = evaluate(orders_task(""), model(), tmp_path=tmp_path)["decisions"][0]
    assert "Tested with your code" not in _step(1, plain)


def test_the_pull_request_check_and_the_test_send_the_same_settings(tmp_path):
    repo = tmp_path / "shop"
    repo.mkdir()
    (repo / "orders.py").write_text(ORDERS % (JSON_MODE + 'temperature=0, top_p=0.5, max_tokens=64, stop=["END"],'), encoding="utf-8")
    site = scan_repo(repo)[0].to_dict()
    pick = {"model": "google/gemma-3-12b-it", "provider": "openrouter", "tier": "small"}
    changes = prepare({"decisions": [{"task_id": "orders", "task_type": "extraction", "pick": pick, "call_sites": [site]}]}, repo, check=False)
    assert changes.offered
    from model_selector.safe_pr_python import plan_python
    from model_selector.safe_pr_targets import target_for

    item = {"step": "orders", "site": site, "target": target_for(pick), "sample": "x"}
    change = plan_python((repo / "orders.py").read_text(), [item], other_lines=set(), used_elsewhere=lambda name: False)[0]
    sent = {name: value for name, value in change.request["body"].items() if name not in {"model", "messages"}}
    assert sent == site["request"]["settings"]
