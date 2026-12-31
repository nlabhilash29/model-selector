"""The HTML report: the recommendation first, then each step, then its test cases."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from model_selector.current_models import is_retired, newer_version, same_model
from model_selector.report import render as r

_PASS = 0.8


def _e(value: Any) -> str:
    return html.escape(" ".join(str(value).split()))


def step_name(task: dict[str, Any]) -> str:
    return str(task.get("group_name") or task.get("name") or r.plain_step_name(str(task.get("task_id") or "")))


def _number(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _speed(ms: Any) -> str:
    value = _number(ms)
    if value is None or value <= 0:
        return "-"
    return f"{value / 1000:.1f} s" if value >= 1000 else f"{value:.0f} ms"


def _speed_cell(ms: Any, target: Any) -> str:
    value, limit = _number(ms), _number(target)
    slow = value is not None and limit is not None and limit > 0 and value > limit
    return f'<span class="{"slow" if slow else "ok"}">{_speed(ms)}</span>' + ("<br><small>slower than target</small>" if slow else "")


def _per_thousand(row: dict[str, Any]) -> str:
    cost = _number(row.get("cost_usd"))
    calls = _number(row.get("n_scored") or row.get("n_cases"))
    if cost is None or not calls:
        return "-"
    value = cost / calls * 1000
    return f"${value:.2f}" if value >= 0.01 else "under $0.01"


def _model(value: Any, tier: Any = None) -> str:
    return r.plain_model_name(value, tier) if value else "-"


def _sites(task: dict[str, Any]) -> list[dict[str, Any]]:
    return [site for site in (task.get("evidence") or {}).get("call_sites") or [] if isinstance(site, dict)]


def current_model(task: dict[str, Any]) -> str:
    sites = _sites(task)
    if len({str(site.get("repo") or "") for site in sites}) > 1:
        # One service may already use the pick while another does not: show the one that changes.
        pick = (task.get("pick") or {}).get("model")
        changing = [str(site["model"]) for site in sites if site.get("model") and not same_model(site["model"], pick)]
        if changing:
            return changing[0]
    return next((str(site["model"]) for site in _sites(task) if site.get("model")), "")


def _gone(task: dict[str, Any]) -> bool:
    return is_retired(current_model(task))


def _now(task: dict[str, Any]) -> str:
    return _model(current_model(task)) + (" (retired)" if _gone(task) else "")


def _files(task: dict[str, Any], labels: dict[str, str] | None = None) -> str:
    if labels:  # Several repositories, which may use the same file names.
        named = [(labels.get(str(site.get("repo") or "")), Path(str(site["file"])).name) for site in _sites(task) if site.get("file")]
        return ", ".join(dict.fromkeys(f"{label}/{name}" if label else name for label, name in named))
    return ", ".join(dict.fromkeys(Path(str(site["file"])).name for site in _sites(task) if site.get("file")))


def verdict(task: dict[str, Any]) -> dict[str, str]:
    """What to do about one step, in words a person can act on."""
    pick = task.get("pick") or {}
    evidence = task.get("evidence") or {}
    rows = evidence.get("candidates") or []
    best = max((_number(row.get("quality")) or 0.0 for row in rows), default=None)
    target = _number(evidence.get("quality_bar") or task.get("accuracy_target"))
    model = pick.get("model")
    if task.get("code_recommended") or pick.get("tier") == "code":
        return {"use": "Simple rules (no AI)", "why": "This step follows a fixed rule.", "tag": "Use a rule", "kind": "good"}
    if evidence.get("not_tested"):
        return {"use": "No pick", "why": "There are no test cases for this step.", "tag": "Not tested", "kind": "warn"}
    if evidence.get("too_few_cases"):
        return {"use": "No pick yet", "why": str(task.get("why") or "Too few test cases."), "tag": "Add test cases", "kind": "warn"}
    if model:
        chosen = next((row for row in rows if row.get("candidate_id") == pick.get("candidate_id")), {})
        score = _number(chosen.get("quality"))
        why = f"{score * 100:.0f}% correct" if score is not None else "Met the target"
        if same_model(model, current_model(task)):
            return {"use": _model(model, pick.get("tier")), "why": why + ". This is what you use now.", "tag": "Keep your model", "kind": "none"}
        tag = "Replace" if _gone(task) else "Switch" if current_model(task) else "Use this"
        return {"use": _model(model, pick.get("tier")), "why": why, "tag": tag, "kind": "good"}
    if r._answers_varied(task):
        score = f"Scored {best * 100:.0f}%, but gave" if best is not None else "A model scored well but gave"
        return {"use": "No pick yet", "why": f"{score} different answers to the same question.", "tag": "Needs your review", "kind": "warn"}
    if best is not None and target is not None:
        why = f"Best model got {best * 100:.0f}%; you asked for {target * 100:.0f}%"
    else:
        why = "No model met your targets."
    if _gone(task):
        reached = f"No model reached {target * 100:.0f}%" if target is not None else "No model met your targets"
        return {"use": f"{reached}. Choose a model yourself; the current one is retired.", "why": why, "tag": "Needs your review", "kind": "warn"}
    return {"use": "No pick", "why": why, "tag": "No change suggested", "kind": "none"}


def _summary(decisions: list[dict[str, Any]], untestable: set[str] = frozenset(), labels: dict[str, str] | None = None) -> str:
    with_current = any(current_model(task) for task in decisions)
    head = "<th>Step</th>" + ("<th>You use now</th>" if with_current else "") + "<th>Recommended</th><th>Why</th><th>Speed</th><th>Action</th>"
    body = []
    for number, task in enumerate(decisions, start=1):
        v = verdict(task)
        fallback = (task.get("fallback") or {}).get("model")
        backup = f"<br><small>Backup: {_e(_model(fallback))}</small>" if (task.get("pick") or {}).get("model") and fallback and _model(fallback) != _model((task.get("pick") or {}).get("model")) else ""
        files = f"<br><small>{_e(_files(task, labels))}</small>" if _files(task) else ""
        missing = "<br><small>not offered on your connections, so not tested</small>" if str(task.get("task_id")) in untestable else ""
        now = f"<td>{_e(_now(task))}{missing}</td>" if with_current else ""
        evidence = task.get("evidence") or {}
        speed = _speed_cell(evidence.get("pick_latency_p50_ms"), evidence.get("latency_budget_ms")) if (task.get("pick") or {}).get("model") else "-"
        body.append(
            f"<tr><td><b>{number}. {_e(step_name(task))}</b>{files}</td>{now}<td><b>{_e(v['use'])}</b>{backup}</td>"
            f"<td>{_e(v['why'])}</td><td>{speed}</td><td><span class='tag {v['kind']}'>{_e(v['tag'])}</span></td></tr>"
        )
    return f"<div class='box'><table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"


def _checked_steps(run: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """What the pull request can hold, worked out from the code before this report was written."""
    noted = run.get("pull_request") or {}
    found: dict[str, dict[str, Any]] = {}
    for step in [*(noted.get("steps") or []), *(step for row in noted.get("repos") or [] for step in row["steps"]), *(noted.get("unplaced") or [])]:
        step_id = str(step.get("step_id"))
        if step_id not in found or (step.get("offered") and not found[step_id].get("offered")):
            found[step_id] = step
    return found


def _changes(decisions: list[dict[str, Any]], checked: dict[str, dict[str, Any]]) -> list[tuple[str, str, str, str, str]]:
    found = []
    for number, task in enumerate(decisions, start=1):
        pick = (task.get("pick") or {}).get("model")
        step_id = str(task.get("task_id") or "")
        step = checked.get(step_id) or {}
        if pick and (verdict(task)["tag"] in {"Switch", "Replace"} or (step.get("offered") and step.get("old_model"))):
            now = _now(task) if current_model(task) else _model(step.get("old_model"))
            found.append((f"{number}. {step_name(task)}", now, _model(pick), _files(task), step_id))
    return found


def _change_list(changes: list[tuple[str, str, str, str, str]], reasons: dict[str, str]) -> str:
    items = []
    for step, old, new, files, step_id in changes:
        where = f" <small>({_e(files)})</small>" if files else ""
        why = f"<br><small>{_e(reasons[step_id])}</small>" if reasons.get(step_id) else ""
        items.append(f"<li><b>{_e(step)}</b>: {_e(old)} → <b>{_e(new)}</b>{where}{why}</li>")
    return f"<ul>{''.join(items)}</ul>"


def _repo_box(run: dict[str, Any], decisions: list[dict[str, Any]]) -> str:
    """With several repositories: what each pull request can hold, under the repository's name."""
    noted = run["pull_request"]
    by_id = {str(task.get("task_id") or ""): (number, task) for number, task in enumerate(decisions, start=1)}
    ready: dict[str, list[tuple[str, str, str, str, str]]] = {}
    by_hand: dict[str, list[tuple[str, str, str, str, str]]] = {}
    reasons: dict[str, dict[str, str]] = {}
    for repo in [*noted["repos"], {"label": "Not in any of these repositories", "steps": noted.get("unplaced") or []}]:
        label = str(repo["label"])
        for step in repo["steps"]:
            number, task = by_id.get(str(step.get("step_id")), (0, {}))
            pick, old = (task.get("pick") or {}).get("model"), step.get("old_model")
            if not pick or (not step.get("offered") and (verdict(task)["tag"] not in {"Switch", "Replace"} or same_model(pick, old))):
                continue
            now = (_model(old) + (" (retired)" if is_retired(old) else "")) if old else "your model"
            files = ", ".join(dict.fromkeys(Path(str(name)).name for name in step.get("files") or []))
            row = (f"{number}. {step_name(task)}", now, _model(pick), files, str(step["step_id"]))
            (ready if step.get("offered") else by_hand).setdefault(label, []).append(row)
            reasons.setdefault(label, {})[row[4]] = str(step.get("reason") or "")

    def listed(groups: dict[str, list[tuple[str, str, str, str, str]]], why: bool) -> str:
        return "".join(f"<p><b>{_e(label)}</b></p>{_change_list(rows, reasons[label] if why else {})}" for label, rows in groups.items())

    boxes = ""
    if ready:
        count = sum(map(len, ready.values()))
        noun, places = "change" if count == 1 else "changes", "repo" if len(ready) == 1 else "repos"
        boxes += (
            f"<div class='box'><b>Ready for a pull request: {count} {noun} in {len(ready)} {places}</b>{listed(ready, False)}"
            "Type <code>p</code> in the terminal to prepare them, with one pull request for each repo. "
            "Each change is tried with one small request first, and left out if that fails. Review the test cases below first.</div>"
        )
    if by_hand:
        count = sum(map(len, by_hand.values()))
        boxes += f"<div class='box'><b>Recommended, but you need to change the code yourself: {count}</b>{listed(by_hand, True)}</div>"
    unchanged = [str(repo["label"]) for repo in noted["repos"] if str(repo["label"]) not in {**ready, **by_hand}]
    if boxes and unchanged:
        boxes += f"<div class='box'><b>No changes in:</b> {_e(', '.join(unchanged))}</div>"
    return boxes


def _change_box(run: dict[str, Any], decisions: list[dict[str, Any]]) -> str:
    if (run.get("pull_request") or {}).get("repos"):
        return _repo_box(run, decisions)
    checked = _checked_steps(run)
    changes = _changes(decisions, checked)
    if not changes:
        return ""
    if not checked:  # The code was not looked at, so nothing is said about a pull request.
        return f"<div class='box'><b>Recommended changes: {len(changes)}</b>{_change_list(changes, {})}</div>"
    ready = [row for row in changes if (checked.get(row[4]) or {}).get("offered")]
    by_hand = [row for row in changes if row not in ready]
    boxes = ""
    if ready:
        noun = "change" if len(ready) == 1 else "changes"
        boxes += (
            f"<div class='box'><b>Ready for a pull request: {len(ready)} {noun}</b>{_change_list(ready, {})}"
            "Type <code>p</code> in the terminal to prepare it. Each change is tried with one small request first, "
            "and left out if that fails. Review the test cases below first.</div>"
        )
    if by_hand:
        reasons = {step_id: str(step.get("reason") or "") for step_id, step in checked.items()}
        boxes += (
            f"<div class='box'><b>Recommended, but you need to change the code yourself: {len(by_hand)}</b>"
            f"{_change_list(by_hand, reasons)}</div>"
        )
    return boxes


def _plain_answer(value: Any) -> str:
    """The answer itself, without the wrapping some models and tools put around it."""
    text = str(value if value is not None else "").strip()
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()
    parsed = value
    if text.startswith(("{", "[")):
        try:
            parsed = json.loads(text)
        except ValueError:
            return text
    if isinstance(parsed, dict):
        for key in ("choice", "answer", "diagnosis", "text", "summary"):
            if isinstance(parsed.get(key), str):
                return parsed[key]
        return "; ".join(f"{key}: {item}" for key, item in parsed.items())
    return r._plain_case_value(parsed)


def _mark(answer: dict[str, Any]) -> str:
    if answer.get("error"):
        return f"<td class='n'>✗ {_e(answer['error'])}</td>"
    text = _e(_plain_answer(answer.get("answer"))[:220])
    passed = answer.get("passed")
    if passed is None:
        return f"<td>{text}</td>"
    if passed == "sometimes":
        return f"<td class='m'>~ {text}<br><small>right on some tries only</small></td>"
    return f"<td class='{'y' if passed else 'n'}'>{'✓' if passed else '✗'} {text}</td>"


def _cases(task: dict[str, Any], *, opened: bool) -> str:
    tested = task.get("tested_with") or []
    if not tested:
        return ""
    title = str(task.get("group_name") or task.get("name") or "")
    models = list(dict.fromkeys(str(a.get("model")) for case in tested for a in case.get("answers") or []))
    known = {
        str(key): _model(row.get("model") or row.get("candidate_id"), row.get("tier"))
        for row in (task.get("evidence") or {}).get("candidates") or []
        for key in (row.get("model"), row.get("candidate_id"))
        if key
    }
    heads = "".join(f"<th>{_e(known.get(model) or r.plain_answer_label(model, title))}</th>" for model in models)
    rows = []
    for number, case in enumerate(tested, start=1):
        answers = {str(a.get("model")): a for a in case.get("answers") or []}
        cells = "".join(_mark(answers[m]) if m in answers else "<td><small>not run</small></td>" for m in models)
        origin = f"<br><small>{_e(case.get('from'))}</small>" if case.get("from") else ""
        rows.append(
            f"<tr><td>{number}</td><td class='given'>{_e(_plain_answer(case.get('input'))[:400])}{origin}</td>"
            f"<td>{_e(_plain_answer(case.get('expected'))[:300])}</td>{cells}</tr>"
        )
    noun = "test case" if len(tested) == 1 else "test cases"
    return (
        f"<details{' open' if opened else ''}><summary>What we tested with ({len(tested)} {noun})</summary>"
        f"<div class='wide'><table class='cases'><thead><tr><th>#</th><th>Input</th><th>Expected answer</th>{heads}</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div></details>"
    )


def _step(number: int, task: dict[str, Any]) -> str:
    v = verdict(task)
    evidence = task.get("evidence") or {}
    target = evidence.get("latency_budget_ms") or task.get("max_latency_ms")
    now = current_model(task)
    newer = newer_version(now)
    rows = []
    for row in evidence.get("candidates") or []:
        name = row.get("model") or row.get("candidate_id")
        score = _number(row.get("quality"))
        notes = []
        if same_model(name, now):
            notes.append("your current model")
        elif newer and same_model(name, newer):
            notes.append(f"newer version of {_model(now)}, which is retired")
        if row.get("pruned"):
            notes.append(f"stopped early after {row.get('n_scored') or row.get('n_cases')} answers")
        label = _e(_model(name, row.get("tier"))) + (f"<br><small>{_e('; '.join(notes))}</small>" if notes else "")
        picked = " class='win'" if row.get("candidate_id") == (task.get("pick") or {}).get("candidate_id") else ""
        rows.append(
            f"<tr{picked}><td>{label}</td><td>{'-' if score is None else f'{score * 100:.0f}%'}</td>"
            f"<td>{_speed_cell(row.get('latency_p50_ms'), target)}</td><td>{_per_thousand(row)}</td></tr>"
        )
    table = ""
    if rows:
        aim = f"<br><small>target {_speed(target)}</small>" if _number(target) else ""
        table = (
            f"<table><thead><tr><th>Model</th><th>Correct</th><th>Typical speed{aim}</th><th>Cost per 1,000 calls</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table>"
        )
    handover = "<p>If no model fits, send this step to a person.</p>" if task.get("handover_to_human") else ""
    why = v["why"].rstrip(".")
    return (
        f"<section><h3>{number}. {_e(step_name(task))} <span class='tag {v['kind']}'>{_e(v['tag'])}</span></h3>"
        f"<p>{_e(why)}.</p>{handover}{table}{r._html_call_problems(evidence.get('candidates') or [])}"
        f"{_cases(task, opened=number == 1)}</section>"
    )


def render_page(run: dict[str, Any], *, title: str) -> str:
    decisions = run.get("decisions") or []
    budget = run.get("budget") or {}
    changes = _changes(decisions, _checked_steps(run))
    picked = sum(1 for task in decisions if (task.get("pick") or {}).get("model"))
    if any(current_model(task) for task in decisions):
        headline = f"{len(changes)} of {len(decisions)} steps have a suggested model change."
    else:
        headline = f"{picked} of {len(decisions)} steps have a recommended model."
    spent = _number(budget.get("spent_usd")) or 0.0
    practice = (
        "<div class='practice'>Practice run: the models, answers and numbers here are made up. "
        "It only shows what a report looks like.</div>"
        if run.get("practice")
        else ""
    )
    settings = "".join(f"<p>{_e(line)}</p>" for line in r._target_header_md(run) if line and not line.startswith("#"))
    money = f"Approx. max cost ${_number(budget.get('estimated_usd')) or 0.0:.2f} · your budget ${_number(budget.get('cap_usd')) or 0.0:.2f}"
    early = r.few_cases_warning(decisions)
    warning = f"<p class='warnline'>{_e(early)}</p>" if early else ""
    steps = "".join(_step(number, task) for number, task in enumerate(decisions, start=1))
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{html.escape(title)}</title>
<style>
body {{ font: 15px/1.45 system-ui, "Segoe UI", sans-serif; max-width: 1060px; margin: 0 auto; padding: 32px 20px 64px; background: #f7f7f5; color: #1c1f23; }}
h1 {{ margin: 0 0 4px; }}
section, .box {{ background: #fff; border: 1px solid #e4e4e0; border-radius: 10px; padding: 18px 22px; margin: 18px 0; }}
table {{ border-collapse: collapse; width: 100%; }}
th, td {{ text-align: left; vertical-align: top; padding: 9px 10px; border-bottom: 1px solid #ececE8; }}
th {{ font-size: 13px; color: #5b616b; }}
small {{ color: #6b7079; }}
.tag {{ display: inline-block; padding: 2px 9px; border-radius: 20px; font-size: 12.5px; font-weight: 600; white-space: nowrap; }}
.good {{ background: #d9f2df; color: #14612a; }} .warn {{ background: #fdeec2; color: #7a5200; }} .none {{ background: #e9e9e6; color: #444; }}
.slow {{ color: #a65300; white-space: nowrap; }} .ok {{ white-space: nowrap; }}
tr.win {{ background: #eef6f0; }}
td.y {{ color: #14612a; }} td.n {{ color: #a3261b; background: #fdf0ee; }} td.m {{ color: #7a5200; background: #fef7e0; }}
.cases {{ font-size: 13px; margin-top: 10px; }} .cases td.given {{ min-width: 220px; }} .wide {{ overflow-x: auto; }}
summary {{ cursor: pointer; color: #1b5fc1; margin-top: 12px; }}
.practice {{ background: #fdeec2; color: #5c3d00; border-radius: 8px; padding: 12px 16px; font-weight: 600; margin-bottom: 16px; }}
.warnline {{ color: #7a5200; }}
</style>
</head>
<body>
{practice}
<h1>Model recommendations</h1>
<p><b>{_e(headline)}</b> Spent on this test: ${spent:.2f}.</p>
{warning}
{r._html_not_tested(run)}
{r._html_check_cases(run)}
{_summary(decisions, {str(row.get("task_id")) for row in (run.get("test_plan") or {}).get("tasks") or [] if row.get("current_unavailable")}, {str(row["repo"]): str(row["label"]) for row in (run.get("pull_request") or {}).get("repos") or []})}
{_change_box(run, decisions)}
<h2>Details per step</h2>
{steps}
<details class="box"><summary>Settings for this run</summary><p>{_e(money)}</p>{settings}</details>
</body>
</html>
"""
