"""Decide which recommended changes are safe to put in a pull request, and write them.

A change covers both the model name and where the request is sent. Each one is tried once,
with the request the changed code would send, before it is offered. A step that cannot be
changed safely, or whose test request fails, is left out with a plain reason.

    changes = prepare(run, repo, decisions_path=path)   # may send one small request per step
    changes = changes.without({"step_id"})              # the person leaves a step out; sends nothing
    changes.steps, changes.offered, changes.patch, changes.env_vars
"""

from __future__ import annotations

import difflib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from model_selector.code_request import reads_wrapped
from model_selector.current_models import same_model
from model_selector.safe_pr_targets import KEYS, Edit, LeaveOut, NotACall, SiteChange, Target, request_key, target_for

WORKS = "works"
FAILED = "failed"
LEFT_OUT = "left_out"
NOT_CHECKED = "not_checked"

PURPOSE = "change check"
MAX_CHECK_USD = 0.01  # Per step.
_CHECK_REPLY_TOKENS = 1024
_PYTHON_ONLY = "The recommended model needs a different kind of request, and the tool can only write it into Python code so far."
_JS = {".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs"}


@dataclass
class StepChange:
    """One step, as the pull request screen shows it."""

    step_id: str
    name: str
    status: str  # works | failed | left_out | not_checked
    reason: str = ""  # One plain line. Set unless status is works.
    old_model: str = ""
    new_model: str = ""
    old_routing: str = ""  # A plain service name, such as "Anthropic".
    new_routing: str = ""
    file: str = ""
    files: list[str] = field(default_factory=list)
    env_vars: list[str] = field(default_factory=list)
    cost_usd: float = 0.0  # What the test request cost.
    question: str = ""  # "yes/no" or "pick-one" when the code will ask a decision model instead of sending a chat message.
    tests: list[str] = field(default_factory=list)  # Test files that use a file whose kind of call changes.
    note: str = ""  # Something to know about an offered step.

    @property
    def offered(self) -> bool:
        return self.status in {WORKS, NOT_CHECKED}

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "offered": self.offered}


@dataclass
class _Outcome:
    ok: bool
    reason: str = ""


class SafeChanges:
    """Every step with its status, and the patch for the steps that are offered."""

    def __init__(self, repo: Path, tasks: list[dict[str, Any]], *, offline: bool, practice: bool, blocked: dict[str, str] | None = None) -> None:
        self.repo = repo
        self.blocked = blocked or {}  # Steps to leave out for a reason found before the code was read.
        self.notes: dict[str, str] = {}
        self.offline = offline
        self.practice = practice  # Pretend models only: names are changed, nothing is redirected or tried.
        self.steps: list[StepChange] = []
        self.patch = ""
        self.new_files: list[str] = []
        self.still_connected: list[str] = []  # Files that ask a decision model but keep their old connection.
        self._tasks = tasks
        self._outcomes: dict[str, _Outcome] = {}
        self._costs: dict[str, float] = {}

    @property
    def offered(self) -> list[StepChange]:
        return [step for step in self.steps if step.offered]

    @property
    def left_out(self) -> list[StepChange]:
        return [step for step in self.steps if not step.offered]

    @property
    def env_vars(self) -> list[str]:
        return sorted({name for step in self.offered for name in step.env_vars})

    @property
    def cost_usd(self) -> float:
        return sum(self._costs.values())

    def without(self, step_ids: Iterable[str]) -> "SafeChanges":
        """The same result with these steps left out. Requests already sent are not sent again."""
        other = SafeChanges(self.repo, self._tasks, offline=self.offline, practice=self.practice, blocked=self.blocked)
        other._outcomes = dict(self._outcomes)
        other._costs = dict(self._costs)
        other.notes = dict(self.notes)
        _build(other, exclude={str(item) for item in step_ids}, check=False)
        return other

    def to_dict(self) -> dict[str, Any]:
        return {
            "steps": [step.to_dict() for step in self.steps],
            "env_vars": self.env_vars,
            "cost_usd": self.cost_usd,
            "practice": self.practice,
        }


def prepare(
    run: dict[str, Any],
    repo: Path,
    *,
    decisions_path: Path | None = None,
    exclude: Iterable[str] = (),
    offline: bool = False,
    check: bool = True,
    on_step: Callable[[StepChange], None] | None = None,
) -> SafeChanges:
    """Plan the change for every step and try each one once.

    `run` holds "decisions" (a finished run) or "tasks" (a decisions file). `exclude` names step
    ids to leave out. With `check` False, or in an offline or pretend run, nothing is sent and the
    steps read not_checked. `on_step` is called as each step is settled by its test request.
    """
    from model_selector.netguard import network_forbidden

    repo = Path(repo).expanduser().resolve()
    tasks = _tasks(run, repo, decisions_path)
    picks = [task["pick"] for task in tasks if (task.get("pick") or {}).get("model") and task["pick"].get("tier") != "code"]
    practice = bool(picks) and all(_pretend(pick) for pick in picks)
    changes = SafeChanges(repo, tasks, offline=offline or practice or network_forbidden(), practice=practice)
    _build(changes, exclude={str(item) for item in exclude}, check=check and not changes.offline, on_step=on_step)
    return changes


def check_estimate(run: dict[str, Any], repo: Path, *, decisions_path: Path | None = None) -> tuple[int, float]:
    """How many test requests `prepare` would send, and the most they can cost together."""
    planned = prepare(run, repo, decisions_path=decisions_path, check=False)
    count = 0 if planned.offline else len(planned.offered)
    return count, count * MAX_CHECK_USD


# --- planning --------------------------------------------------------------------


def _pretend(pick: dict[str, Any]) -> bool:
    return str(pick.get("provider") or "") == "mock" or str(pick.get("model") or "").startswith("mock-")


def plan_tasks(changes: SafeChanges, *, check: bool) -> None:
    """Plan the steps already placed in this repository, for a run with several repositories."""
    _build(changes, exclude=set(), check=check and not changes.offline)


def _tasks(run: dict[str, Any], repo: Path, decisions_path: Path | None) -> list[dict[str, Any]]:
    from model_selector.mapping import attach_call_sites

    return attach_call_sites({"tasks": read_rows(run, decisions_path)}, repo)["tasks"]


def read_rows(run: dict[str, Any], decisions_path: Path | None) -> list[dict[str, Any]]:
    from model_selector.decisions import read_decisions

    rows = [dict(row) for row in run.get("decisions") or run.get("tasks") or []]
    if decisions_path:
        # The file keeps the calls that were found for each step; the run keeps their names and answers.
        known = {str(row.get("task_id")): row for row in rows}
        rows = [{**known.get(str(row.get("task_id")), {}), **row} for row in read_decisions(Path(decisions_path))["tasks"]]
    return rows


def repeat_failures(task: dict[str, Any], model: str) -> tuple[list[tuple[int, str]], int, int]:
    """Test cases this model got wrong on every try.

    An average can pass while one case always fails, which is not luck. Returns each such case's
    number and input, how many cases the model answered, and the tries each one had. A single try
    says nothing about "every time", and a call that errored is not the model's answer.
    """
    from model_selector.current_models import same_model

    rows = (task.get("evidence") or {}).get("candidates") or []
    names = [model] + [row.get("candidate_id") for row in rows if same_model(row.get("model"), model)]
    failed: list[tuple[int, str]] = []
    answered, tries = 0, 0
    for number, case in enumerate(task.get("tested_with") or [], start=1):
        answer = next(
            (item for item in case.get("answers") or [] if any(name and same_model(item.get("model"), name) for name in names)), None
        )
        if not answer:
            continue
        answered += 1
        if answer.get("passed") is False and not answer.get("error") and int(answer.get("tries") or 0) > 1:
            failed.append((number, str(case.get("input") or "")))
            tries = int(answer["tries"])
    return failed, answered, tries


def _failure_lines(task: dict[str, Any], model: str) -> list[str]:
    """The warning for the pull request. The inputs are kept short, and as code so that nothing in them notifies or links."""
    failed, answered, _tries = repeat_failures(task, model)
    if not failed:
        return []
    lines = [f"- ⚠ Failed every time on {len(failed)} of {answered} test case{'' if answered == 1 else 's'}:"]
    for _number, text in failed[:3]:
        short = " ".join(text.split()).replace("`", "'")
        short = short if len(short) <= 120 else short[:117].rstrip() + "..."
        lines.append(f'  `"{short}"`')
    if len(failed) > 3:
        lines.append(f"  and {len(failed) - 3} more. See the report.")
    return [line + ("  " if number < len(lines) - 1 else "") for number, line in enumerate(lines)]


def step_name(task: dict[str, Any]) -> str:
    from model_selector.report.render import plain_step_name

    name = str(task.get("group_name") or task.get("name") or "").strip()
    if not name or re.fullmatch(r"[a-z0-9]+(?:[_-][a-z0-9]+)*", name):
        return plain_step_name(name or str(task.get("task_id") or ""))
    return name


def _build(changes: SafeChanges, *, exclude: set[str], check: bool, on_step=None) -> None:
    steps: list[StepChange] = []
    targets: dict[str, Target] = {}
    for task in changes._tasks:
        pick = task.get("pick") or {}
        step = StepChange(step_id=str(task.get("task_id") or ""), name=step_name(task), status=NOT_CHECKED, new_model=str(pick.get("model") or ""))
        sites = _sites(task)
        step.files = sorted({str(site.get("file")) for site in sites if site.get("file")})
        step.file = step.files[0] if step.files else ""
        step.old_model = next((str(site["model"]) for site in sites if site.get("model")), "")
        steps.append(step)
        try:
            if step.step_id in exclude:
                raise LeaveOut("You left this step out.")
            if pick.get("tier") == "code":
                raise LeaveOut("A simple rule is enough for this step, so there is no model to change.")
            if not pick.get("model"):
                raise LeaveOut(_no_pick_reason(task))
            if same_model(step.old_model, pick.get("model")):
                raise LeaveOut("The best model is the one it already uses, so nothing changes.")
            if step.step_id in changes.blocked:
                raise LeaveOut(changes.blocked[step.step_id])
            if changes.practice:
                continue
            if _pretend(pick):
                raise LeaveOut("This step was only tested with a pretend model.")
            targets[step.step_id] = target_for(pick, str(task.get("task_type") or ""))
            if not sites:
                raise LeaveOut("The tool did not find the call for this step in this repository.")
        except LeaveOut as exc:
            _leave_out(step, str(exc))
            targets.pop(step.step_id, None)
    for step in steps:
        step.note = changes.notes.get(step.step_id, "")
    changes.steps = steps
    if changes.practice:
        changes.patch = _practice_patch(changes)
        return

    by_id = {step.step_id: step for step in steps}
    planned = _plan_until_stable(changes, targets, by_id)
    if check:
        for step in steps:
            if step.step_id in targets:
                _check_step(changes, step, planned[step.step_id])
                if on_step:
                    on_step(step)
    for step in steps:
        if step.step_id in targets:
            _settle(changes, step, planned[step.step_id])
            if not step.offered:
                targets.pop(step.step_id)
    _plan_until_stable(changes, targets, by_id)


def _leave_out(step: StepChange, reason: str, status: str = LEFT_OUT) -> None:
    step.status = status
    step.reason = " ".join(reason.split())
    step.env_vars = []


def _no_pick_reason(task: dict[str, Any]) -> str:
    evidence = task.get("evidence") or {}
    if evidence.get("too_few_cases"):
        return "There were not enough test cases to recommend a model."
    if evidence.get("not_tested"):
        return "This step was not tested."
    return "No model met the targets, so this step stays as it is."


def _sites(task: dict[str, Any]) -> list[dict[str, Any]]:
    return list((task.get("evidence") or {}).get("call_sites") or task.get("call_sites") or [])


def _plan_until_stable(changes: SafeChanges, targets: dict[str, Target], by_id: dict[str, StepChange]) -> dict[str, list[SiteChange]]:
    """Plan the steps together. Dropping one can change how the others must be edited, so repeat."""
    while True:
        planned, reasons, patch, new_files, still_connected = _plan(changes, targets)
        if not reasons:
            break
        for step_id, reason in reasons.items():
            _leave_out(by_id[step_id], reason)
            targets.pop(step_id, None)
    changes.patch = patch
    changes.new_files = new_files
    changes.still_connected = still_connected
    for step_id, site_changes in planned.items():
        step = by_id[step_id]
        step.old_model = site_changes[0].old_model
        step.new_model = targets[step_id].model
        step.old_routing = " and ".join(dict.fromkeys(change.old_routing for change in site_changes))
        step.new_routing = site_changes[0].new_routing
        step.question = site_changes[0].decision
        step.env_vars = sorted({name for change in site_changes for name in change.env_vars})
    return planned


def _plan(changes: SafeChanges, targets: dict[str, Target]) -> tuple[dict[str, list[SiteChange]], dict[str, str], str, list[str], list[str]]:
    from model_selector.pathsafety import PathEscape, inside
    from model_selector.safe_pr_decision import NEW_FILE_REASON, add_helper_import, helper_path, helper_source, helper_state, remove_old_connections
    from model_selector.safe_pr_js import finish_js, plan_js
    from model_selector.safe_pr_python import finish_python, plan_python

    repo = changes.repo
    reasons: dict[str, str] = {}
    by_file: dict[str, list[dict[str, Any]]] = {}
    other_lines: dict[str, set[int]] = {}
    for task in changes._tasks:
        step_id = str(task.get("task_id") or "")
        for site in _sites(task):
            rel = str(site.get("file") or "")
            if step_id not in targets:
                other_lines.setdefault(rel, set()).add(int(site.get("line") or 0))
                continue
            home = Path(str(site.get("repo") or repo))
            if home.resolve() != repo and home.exists():
                reasons[step_id] = "This step's code is in another repository."
                continue
            by_file.setdefault(rel, []).append({"step": step_id, "site": site, "target": targets[step_id], "sample": _sample(task)})
    planned: dict[str, list[SiteChange]] = {}
    patches = []
    new_files: list[str] = []
    still_connected: list[str] = []
    files = _RepoText(repo)
    for rel, items in sorted(by_file.items()):
        try:
            path = inside(repo, repo / rel)
            source = path.read_bytes().decode("utf-8")
            if path.is_symlink():
                raise OSError("symlink")
        except (OSError, UnicodeDecodeError, PathEscape):
            reasons.update({item["step"]: "The tool could not read this step's file." for item in items})
            continue
        suffix = path.suffix
        lines = other_lines.get(rel, set())
        if suffix == ".py":
            results = plan_python(
                source, items, other_lines=lines, used_elsewhere=files.checker(rel), litellm_settings=files.sets_litellm_address()
            )
        elif suffix in _JS:
            asked = [item for item in items if not item["target"].decision]
            planned_js = iter(plan_js(source, asked, other_lines=lines, used_elsewhere=files.checker(rel)))
            results = [LeaveOut(_PYTHON_ONLY) if item["target"].decision else next(planned_js) for item in items]
        else:
            results = [LeaveOut("The tool cannot change this kind of file.") for _ in items]
        edits: list[Edit] = []
        helper = helper_state(repo, rel) if any(item["target"].decision for item in items) else ""
        asks = False
        moved: list[SiteChange] = []
        for item, result in zip(items, results):
            if helper == "taken" and isinstance(result, SiteChange) and result.decision:
                result = LeaveOut(NEW_FILE_REASON)
            if isinstance(result, NotACall):
                continue
            if isinstance(result, Exception):
                reasons.setdefault(item["step"], str(result))
                continue
            if result.request and reads_wrapped(source):
                result.request["reads_wrapped"] = True
            planned.setdefault(item["step"], []).append(result)
            edits += result.edits
            moved.append(result)
            asks = asks or bool(result.decision)
            if result.decision:
                for step in changes.steps:
                    if step.step_id == item["step"]:
                        step.tests = sorted(set(step.tests) | set(_tests_using(rel, files.files())))
        try:
            updated = _apply_edits(source, edits)
            if asks:
                updated = add_helper_import(updated, repo, rel)
                updated, kept = remove_old_connections(updated, moved, rel, files.files())
            updated = finish_python(updated) if suffix == ".py" else finish_js(updated)
        except Exception:  # noqa: BLE001 — never offer code that may not run
            for item in items:
                reasons.setdefault(item["step"], "The tool could not write a change for this file that it is sure will run.")
            continue
        if updated != source:
            patches.append(_diff(rel, source, updated))
        if asks and kept:
            still_connected.append(rel)
        if asks and helper == "missing" and helper_path(rel) not in new_files:
            new_files.append(helper_path(rel))
    patches += [_new_file(name, helper_source()) for name in new_files]
    for step_id in targets:
        if step_id in reasons:
            continue
        if step_id not in planned:
            reasons[step_id] = "The tool did not find the call for this step in this repository."
        elif not any(change.edits for change in planned[step_id]):
            reasons[step_id] = "Your code already uses this model."
    return planned, reasons, "".join(patches), new_files, still_connected


def _apply_edits(source: str, edits: list[Edit]) -> str:
    ordered = sorted(dict.fromkeys(edits), key=lambda edit: (edit.start, edit.end))
    pieces = []
    position = 0
    for edit in ordered:
        if edit.start < position:
            raise ValueError("two edits overlap")
        pieces += [source[position : edit.start], edit.text]
        position = edit.end
    return "".join([*pieces, source[position:]])


def _new_file(name: str, text: str) -> str:
    lines = text.splitlines()
    return f"--- /dev/null\n+++ b/{name}\n@@ -0,0 +1,{len(lines)} @@\n" + "".join(f"+{line}\n" for line in lines)


def _diff(rel: str, before: str, after: str) -> str:
    name = rel.replace("\\", "/")
    out = []
    # Split on newlines only, as git does.
    old, new = (re.split(r"(?<=\n)", text) for text in (before, after))
    for line in difflib.unified_diff([x for x in old if x], [x for x in new if x], fromfile=f"a/{name}", tofile=f"b/{name}"):
        out.append(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n")
    return "".join(out)


def _practice_patch(changes: SafeChanges) -> str:
    from model_selector.adapters.code_edit import CodeEditAdapter

    keep = {step.step_id for step in changes.offered}
    tasks = [task for task in changes._tasks if str(task.get("task_id") or "") in keep]
    return CodeEditAdapter(repo=changes.repo).render({"tasks": tasks}) if tasks else ""


class _RepoText:
    """Read the repository's code once, to see whether a name is used from another file."""

    def __init__(self, repo: Path) -> None:
        self.repo = repo
        self._files: dict[str, str] | None = None

    def files(self) -> dict[str, str]:
        if self._files is None:
            from model_selector.limits import MAX_SOURCE_BYTES, read_text_limited
            from model_selector.scanners.scan import _iter_files

            self._files = {}
            for path in _iter_files(self.repo):
                try:
                    self._files[path.relative_to(self.repo).as_posix()] = read_text_limited(path, MAX_SOURCE_BYTES)
                except (OSError, UnicodeDecodeError, ValueError, RuntimeError):
                    continue
        return self._files

    def checker(self, rel: str) -> Callable[[str], bool]:
        stem = Path(rel).stem
        if stem in {"__init__", "index"}:
            stem = Path(rel).parent.name or stem

        def used(name: str) -> bool:
            both = [re.compile(rf"(?<![\w$]){re.escape(word)}(?![\w$])") for word in (stem, name)]
            return any(other != rel and not _is_test(other) and all(p.search(text) for p in both) for other, text in self.files().items())

        return used

    def sets_litellm_address(self) -> bool:
        pattern = re.compile(r"\blitellm\.(?:api_base|api_key|openrouter_key|model_alias_map|use_litellm_proxy)\s*=(?!=)")
        return any(pattern.search(text) for text in self.files().values())


def _is_test(rel: str) -> bool:
    path = Path(rel)
    return path.name.startswith("test_") or any(part in {"tests", "test"} for part in path.parts[:-1])


def _sample(task: dict[str, Any]) -> str:
    """An invented test input, so the request looks like a real one. The person's own cases are not used."""
    for row in task.get("tested_with") or []:
        if row.get("from") == "written for you" and row.get("input"):
            return str(row["input"])[:1200]
    return "Reply with one short sentence."


# --- the test request --------------------------------------------------------------


def _requests(site_changes: list[SiteChange]) -> dict[str, dict[str, Any]]:
    return {request_key(change.request): change.request for change in site_changes}


def _check_step(changes: SafeChanges, step: StepChange, site_changes: list[SiteChange]) -> None:
    wanted = _requests(site_changes)
    for key, request in wanted.items():
        if key not in changes._outcomes:
            changes._outcomes[key], changes._costs[key] = _try_change(request, MAX_CHECK_USD / len(wanted))
        if not changes._outcomes[key].ok:
            break
    _settle(changes, step, site_changes)


# A model can return an empty result only some of the time, so one good reply proves little.
_JSON_TRIES = 6


def _wants_json(request: dict[str, Any]) -> bool:
    """True when the person's code asks the service for a JSON reply."""
    asked = request.get("body", {}).get("response_format")
    return request.get("shape") == "chat" and isinstance(asked, dict) and str(asked.get("type") or "").startswith("json")


def _try_change(request: dict[str, Any], limit_usd: float) -> tuple[_Outcome, float]:
    """One test request, or several for a JSON reply, within the same money limit."""
    if not _wants_json(request):
        return _try_request(request, limit_usd)
    spent, outcome = 0.0, None
    for _ in range(_JSON_TRIES):
        this, cost = _try_request(request, limit_usd)
        spent += cost
        if not this.ok:
            # A later refusal for money or approval does not undo the replies that already worked.
            if outcome and not this.reason.startswith("A test request with the new model"):
                break
            return this, spent
        outcome = this
        if spent + cost > limit_usd:
            break
    return outcome or _Outcome(False, "The change could not be tried out."), spent


def _empty_json(text: str, *, wrapped_ok: bool = False) -> str:
    """Why the code could not use this JSON reply, or an empty string if it can."""
    from model_selector.code_request import unusable_json

    return {
        "wrapped": "A test request with the new model wrapped the JSON in other text, which your code does not read.",
        "invalid": "A test request with the new model did not reply with valid JSON.",
        "empty": "A test request with the new model returned an empty result with your code's JSON setting.",
    }.get(unusable_json(text, wrapped_ok=wrapped_ok), "")


def _settle(changes: SafeChanges, step: StepChange, site_changes: list[SiteChange]) -> None:
    keys = list(_requests(site_changes))
    outcomes = [changes._outcomes.get(key) for key in keys]
    step.cost_usd = sum(changes._costs.get(key, 0.0) for key in keys)
    failed = next((outcome for outcome in outcomes if outcome and not outcome.ok), None)
    if failed:
        _leave_out(step, failed.reason, FAILED)
    elif outcomes and all(outcomes):
        step.status, step.reason = WORKS, ""
    else:
        step.status, step.reason = NOT_CHECKED, "No test request was sent for this change."


def _try_request(request: dict[str, Any], limit_usd: float) -> tuple[_Outcome, float]:
    """Send the request the changed code would send. Returns whether it worked, and its cost."""
    from model_selector.callguard import call_estimate, call_purpose, current_purpose, guard_model_call, log_call
    from model_selector.code_request import SETTINGS
    from model_selector.models import Candidate, ModelOutput
    from model_selector.providers.http_util import env_key, name_settings, post_json
    from model_selector.providers.registry import _charge

    provider, model = request["provider"], str(request["body"]["model"])
    key = env_key(request["key_env"])
    if not key:
        return _Outcome(False, f"{request['key_env']} is not set on this computer, so the change could not be tried out."), 0.0
    if request["shape"] == "decision":
        return _try_decision(request, key, limit_usd)
    price_in, price_out = _prices(provider, model)
    candidate = Candidate(
        id=PURPOSE, tier="frontier", model=model, provider=provider, input_cost_per_mtok=price_in * 1e6, output_cost_per_mtok=price_out * 1e6
    )
    body = _safe_body(request["body"])
    limit_name = next((name for name in ("max_completion_tokens", "max_tokens") if name in body), None)
    own_limit = int(body[limit_name]) if limit_name else None
    # Three characters a token is on the high side for plain text.
    prompt_usd = (len(str(body)) // 3 + 50) * price_in
    room = int((limit_usd - prompt_usd) / price_out) if price_out > 0 else _CHECK_REPLY_TOKENS
    allowed = min(own_limit or _CHECK_REPLY_TOKENS, room)
    if allowed < min(16, own_limit or 16):
        return _Outcome(False, "This model costs too much to try out for under a cent."), 0.0
    body[limit_name or ("max_completion_tokens" if provider == "openai" else "max_tokens")] = allowed
    shortened = own_limit is None or allowed < own_limit
    estimate = prompt_usd + allowed * price_out

    data: dict[str, Any] = {}
    error: str | None = None
    with call_purpose("change check"), call_estimate(estimate):
        try:
            approval = guard_model_call(candidate)
        except RuntimeError as exc:
            return _Outcome(False, _not_sent_reason(str(exc))), 0.0
        try:
            with name_settings(SETTINGS):
                data = post_json(request["url"], _headers(request, key), body)
        except RuntimeError as exc:
            error = str(exc)
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        reported = usage.get("cost")
        output = ModelOutput(
            input_tokens=int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or usage.get("output_tokens") or 0),
            cost_usd=float(reported or 0.0) if isinstance(reported, (int, float)) else 0.0,
            cost_reported=isinstance(reported, (int, float)),
            error=error,
        )
        cost = _charge(candidate, output, estimate)
        try:
            log_call(model=model, provider=provider, purpose=current_purpose(), approval_id=approval, cost_usd=cost)
        except RuntimeError:
            pass  # The budget is now used up. This answer still counts, and the next request is refused.
    if error:
        return _Outcome(False, _failure_reason(error, request["key_env"])), cost
    problem = _unreadable(request["shape"], data, shortened)
    if not problem and _wants_json(request):
        choice = data["choices"][0]
        cut_off = shortened and choice.get("finish_reason") == "length"  # Our own limit, not the code's.
        if not cut_off and choice["message"].get("content"):
            problem = _empty_json(choice["message"]["content"], wrapped_ok=bool(request.get("reads_wrapped")))
    return _Outcome(not problem, problem), cost


def _try_decision(request: dict[str, Any], key: str, limit_usd: float) -> tuple[_Outcome, float]:
    """The same, for a decision model. The new file's own code reads the reply."""
    from model_selector.ask_decision_template import read_answer
    from model_selector.callguard import call_estimate, call_purpose, current_purpose, guard_model_call, log_call
    from model_selector.models import Candidate, ModelOutput
    from model_selector.pii import scrub
    from model_selector.pricing import token_prices
    from model_selector.providers.http_util import post_json
    from model_selector.providers.registry import _charge
    from model_selector.secrets import redact_text

    decision = request["body"]["questions"]["decision"]
    body = {
        **request["body"],
        "state": redact_text(scrub(request["body"]["state"])),
        "questions": {"decision": {**decision, "instructions": redact_text(scrub(decision["instructions"]))}},
    }
    # These models send back the answer alone, so the reply costs next to nothing.
    candidate = Candidate(id=PURPOSE, tier="decision", model=body["model"], provider=request["provider"], supports_decisions=True)
    price_in, price_out = token_prices(candidate)
    price_in = max(price_in, 0.25)  # Above the dearest decision model listed when this was written.
    estimate = ((len(str(body)) // 3 + 50) * price_in + 20 * price_out) / 1e6
    if estimate > limit_usd:
        return _Outcome(False, "This model costs too much to try out for under a cent."), 0.0
    data: dict[str, Any] = {}
    problem = ""
    with call_purpose("change check"), call_estimate(estimate):
        try:
            approval = guard_model_call(candidate)
        except RuntimeError as exc:
            return _Outcome(False, _not_sent_reason(str(exc))), 0.0
        try:
            data = post_json(request["url"], _headers(request, key), body)
        except RuntimeError as exc:
            problem = str(exc)
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        reported = usage.get("cost")
        output = ModelOutput(
            input_tokens=int(usage.get("input_tokens") or 0),
            output_tokens=int(usage.get("output_tokens") or 0),
            cost_usd=float(reported or 0.0) if isinstance(reported, (int, float)) else 0.0,
            cost_reported=isinstance(reported, (int, float)),
            error=problem or None,
        )
        cost = _charge(candidate, output, estimate)
        try:
            log_call(model=candidate.model, provider=candidate.provider, purpose=current_purpose(), approval_id=approval, cost_usd=cost)
        except RuntimeError:
            pass  # As above: this answer still counts, and the next request is refused.
    if problem:
        return _Outcome(False, _failure_reason(problem, request["key_env"])), cost
    try:
        read_answer(data, request["options"])
    except RuntimeError:
        return _Outcome(False, "A test request with the new model did not come back with a clear answer."), cost
    return _Outcome(True), cost


def _headers(request: dict[str, Any], key: str) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if not request["shape"].startswith("messages"):
        return {**headers, "Authorization": f"Bearer {key}"}
    headers["anthropic-version"] = "2023-06-01"
    if request["provider"] == "anthropic":
        headers["x-api-key"] = key
    else:
        # Exactly what the rewritten code sends: an empty x-api-key and the key as a bearer token.
        headers.update({"x-api-key": "", "Authorization": f"Bearer {key}"})
    return headers


def _safe_body(body: dict[str, Any]) -> dict[str, Any]:
    """The prompt wording comes from the person's code, so it is cleaned like any other text that is sent."""
    from model_selector.pii import scrub
    from model_selector.secrets import redact_text

    clean = dict(body)
    clean["messages"] = [{**row, "content": redact_text(scrub(row["content"]))} for row in body["messages"]]
    if isinstance(body.get("system"), str):
        clean["system"] = redact_text(scrub(body["system"]))
    return clean


def _prices(provider: str, model: str) -> tuple[float, float]:
    """US dollars per token. A model without a listed price is taken to be an expensive one."""
    from model_selector.models import Candidate
    from model_selector.pricing import PRICE_TABLE, token_prices

    listed = model if provider == "openrouter" else f"{provider}/{model}"
    try:
        from model_selector.catalog.load import openrouter_price

        row = openrouter_price(listed)
        if row and float(row.get("prompt")) >= 0 and float(row.get("completion")) >= 0:  # type: ignore[arg-type]
            return float(row["prompt"]), float(row["completion"])
    except Exception:  # noqa: BLE001 — no price list means the careful default
        pass  # nosec B110
    if listed in PRICE_TABLE:
        return PRICE_TABLE[listed][0] / 1e6, PRICE_TABLE[listed][1] / 1e6
    price_in, price_out = token_prices(Candidate(id="price", tier="frontier", model=model, provider=provider))
    return price_in / 1e6, price_out / 1e6


def _not_sent_reason(message: str) -> str:
    if "approval" in message or "purpose" in message:
        return "The change could not be tried out, because the test request was not approved."
    return "The change could not be tried out, because the budget does not cover the test request."


def _failure_reason(error: str, key_env: str) -> str:
    start = "A test request with the new model failed: "
    if "HTTP 401" in error or "HTTP 403" in error:
        return start + f"the service did not accept {key_env}."
    if "HTTP 404" in error:
        return start + "the service does not offer this model for this kind of request."
    if "HTTP 402" in error:
        return start + "the account is out of credit."
    if "HTTP 429" in error:
        return start + "the service is limiting requests right now."
    unsupported = re.search(r"unsupported ([\w,]+)", error)
    if unsupported:
        return start + f"it does not accept a setting your code uses ({unsupported.group(1).replace(',', ', ')})."
    if "HTTP 4" in error:
        return start + "the service did not accept the request."
    if "took longer" in error:
        return start + f"it {error}."
    return start + "the service could not be reached or did not answer properly."


def _unreadable(shape: str, data: dict[str, Any], shortened: bool) -> str:
    """Why the surrounding code could not read this reply, or an empty string if it can."""
    broken = "A test request with the new model came back in a form your code does not read."
    empty = "A test request with the new model came back empty."
    if data.get("error"):
        return "A test request with the new model failed: the service did not accept the request."
    if shape == "chat":
        try:
            choice = data["choices"][0]
            message = choice["message"]
        except (KeyError, IndexError, TypeError):
            return broken
        if message.get("content") or message.get("tool_calls"):
            return ""
        # Only our own shorter limit cut it off. With the limit your code sets, empty means it breaks.
        return "" if shortened and choice.get("finish_reason") == "length" else empty
    blocks = data.get("content")
    if not isinstance(blocks, list):
        return broken
    texts = [block for block in blocks if isinstance(block, dict) and block.get("type") == "text"]
    if not blocks or not any(block.get("text") for block in texts):
        return empty
    if shape == "messages" and blocks[0].get("type") != "text":
        return broken  # Code for this SDK reads the first block, which here is the model's thinking.
    return ""


# --- the pull request text -------------------------------------------------------------


def summary_lines(changes: SafeChanges) -> list[str]:
    """Plain lines for the terminal. The pull request screen can use the fields instead."""
    lines = []
    for step in changes.steps:
        if step.offered:
            lines.append(f"  {step.name}: {_plain_change(step)}. {_checked_text(changes, step)}")
        else:
            lines.append(f"  {step.name}: left out. {step.reason}")
    return lines


def _plain_change(step: StepChange) -> str:
    from model_selector.report.render import plain_model_name

    old = plain_model_name(step.old_model) if step.old_model else "the current model"
    text = f"{old} to {plain_model_name(step.new_model)}"
    if step.new_routing and step.old_routing and step.new_routing != step.old_routing:
        text += f", sent to {step.new_routing} instead of {step.old_routing}"
    if step.question:
        text += f", as {_question_words(step)} instead of a chat message"
    return text


def _question_words(step: StepChange) -> str:
    return f"a {step.question} question"


def _checked_text(changes: SafeChanges, step: StepChange) -> str:
    if step.status == WORKS:
        return "A test request worked."
    return "Practice run, so nothing was tried out." if changes.practice else "Not tried out yet."


def _tests_using(rel: str, sources: Any) -> list[str]:
    """Test files that import the changed file. Tests that fake the old call will not fake the new one."""
    name = re.compile(rf"\b{re.escape(Path(rel).stem)}\b")
    found = []
    for other, source in sources.items():
        path = Path(other)
        is_test = {"tests", "test"} & set(path.parts[:-1]) or path.name.startswith("test_") or ".test." in path.name or path.stem.endswith("_test")
        if other != rel and is_test and name.search(source):
            found.append(other)
    return sorted(found)


def tests_warning(step: StepChange) -> str:
    named = ", ".join(step.tests)
    return f"tests in {named} use this code; if they fake the old call, update them before merging"


def _flow_lines(changes: SafeChanges, flow: dict[str, Any]) -> list[str]:
    """What the whole-flow check showed, said only about the changes it actually ran."""
    here = (flow.get("repos") or {}).get(str(changes.repo))
    if not here or not (here["tested"] or here["outside"]):
        return []
    outside = set(here["outside"])
    mine = {step.step_id: step.new_model for step in changes.offered}
    same = True
    for repo, checked in flow["repos"].items():
        final = mine if repo == str(changes.repo) else (flow.get("offered") or {}).get(repo)
        if final is not None:
            same = same and {key: value for key, value in final.items() if key not in set(checked["outside"])} == checked["tested"]
    lines = ["## Whole-flow check", ""]
    (good, total), (new_good, new_total) = flow["today"], flow["mix"]
    if here["tested"] and same:
        together = " together with the changes for the other repositories" if len(flow["repos"]) > 1 else ""
        lines.append(
            f"`{flow['start']}` was run on {flow['inputs']} inputs. Good final answers: {good} of {total} with the models used before, "
            f"{new_good} of {new_total} with these changes{together}."
        )
        if flow.get("run_once"):
            lines.append("These changes were run once only: the budget ran out before they could be run again.")
    elif here["tested"]:
        lines.append("The changes here are not the mix that the whole-flow check ran, so its result does not apply to them.")
    not_run = [step.name for step in changes.offered if step.step_id in outside]
    if not_run:
        lines.append(f"Not run by that check, so resting on their own test only: {', '.join(not_run)}.")
    partly = [step.name for step in changes.offered if step.step_id in set(here.get("partly") or [])]
    if partly:
        lines.append(f"Only some calls of these ran in that check: {', '.join(partly)}.")
    return [*lines, ""]


def pull_request_body(changes: SafeChanges, run: dict[str, Any]) -> str:
    from model_selector.modes import _money_plain

    evidence = {str(task.get("task_id") or ""): task.get("evidence") or {} for task in changes._tasks}
    tasks = {str(task.get("task_id") or ""): task for task in changes._tasks}
    lines = ["This pull request changes which model each step below uses, and where its request is sent.", "", "## What changes", ""]
    for step in changes.offered:
        lines.append(f"### {step.name}")
        lines.append("")
        lines.append(f"- Model: `{step.old_model or 'not recorded'}` to `{step.new_model}`")
        if step.new_routing:
            moved = step.old_routing != step.new_routing
            lines.append(f"- Sent to: {step.new_routing}" + (f" (before: {step.old_routing})" if moved else " (no change)"))
        if step.question:
            lines.append(f"- Your code sends {_question_words(step)} instead of a chat message")
        if step.tests:
            named = ", ".join(f"`{name}`" for name in step.tests)
            lines.append(f"- **Check your tests:** {named} use this code. If they fake the old call, they will fail until you update them.")
        if step.files:
            lines.append("- File: " + ", ".join(f"`{name}`" for name in step.files))
        if step.env_vars:
            lines.append("- Needs: " + ", ".join(f"`{name}`" for name in step.env_vars))
        found = evidence.get(step.step_id) or {}
        if found.get("pick_quality") is not None:
            lines.append(
                f"- Test result: score {found.get('pick_quality')} (target {found.get('quality_bar')}), "
                f"median time {found.get('pick_latency_p50_ms')} ms, cost {_money_plain(found.get('pick_cost_usd'))}"
            )
        lines += _failure_lines(tasks.get(step.step_id) or {}, step.new_model)
        lines.append(f"- {_checked_text(changes, step)}")
        lines.append("")
    if changes.new_files:
        named = ", ".join(f"`{name}`" for name in changes.new_files)
        lines += [
            "## New file",
            "",
            f"This pull request adds {named}.",
            "",
            "Decision models answer yes/no and pick-one questions through a different kind of request than chat models. "
            "The new file sends that request to OpenRouter and returns the answer as text, so the code around the call stays the same. "
            "It uses only Python's standard library, and it raises an error if there is no clear answer.",
            "",
        ]
    if changes.still_connected:
        named = ", ".join(f"`{name}`" for name in changes.still_connected)
        lines += [f"The connection to the old service stays in {named}, because other code uses it or may use it. Keep its key set where the app runs.", ""]
    if changes.env_vars:
        lines += ["## Before you merge", "", "Set these where the app runs. No key is stored in the code.", ""]
        services = {env: name for name, env in KEYS.items()}
        from model_selector.safe_pr_targets import LABELS

        for name in changes.env_vars:
            service = LABELS.get(services.get(name, ""), "")
            lines.append(f"- `{name}`" + (f": your {service} key" if service else ""))
        lines.append("")
    lines += _flow_lines(changes, run.get("flow_check") or {})
    if changes.left_out:
        lines += ["## Left out", ""] + [f"- {step.name}: {step.reason}" for step in changes.left_out] + [""]
    lines += ["The full report is saved with the run.", ""]
    return "\n".join(lines)
