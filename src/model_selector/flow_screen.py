"""The whole-flow check, as the person sees it. It sits between trying each change and the pull request."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from model_selector import flow_check as flows
from model_selector.screens import print_next_steps, print_section


def offer(run: dict[str, Any], parts: list[Any]) -> bool:
    """Check the flow if the person wants to. `parts` are RepoChanges and may be updated.

    False when they choose to stop. Anything that goes wrong leaves the changes as they were.
    """
    from model_selector.interactive import ask

    usable = parts if any(_usable(part.changes) for part in parts) else []
    if not usable or not flows._SETTINGS.get("reasoning_model"):
        return True
    print_section("Check the whole flow before the pull request?")
    print("Each step passed on its own. This runs them together, old models then new.", flush=True)
    print_next_steps([("y", "check the whole flow"), ("s", "skip")])
    if ask("Your choice: ", optional=True).strip().lower() not in {"y", "yes"}:
        return True
    try:
        with tempfile.TemporaryDirectory(prefix="model-selector-flow-") as folder:
            return _check(run, usable, Path(folder))
    except flows.FlowStopped as exc:
        print(f"\n{exc}\nThe whole-flow check did not finish. Your list of changes is as it was.", flush=True)
    except Exception as exc:  # noqa: BLE001 — the audit's results must not be lost to this check
        from model_selector.privacy import safe_error

        print(f"\nThe whole-flow check did not finish: {safe_error(exc)}\nYour list of changes is as it was.", flush=True)
    return True


def _usable(changes: Any) -> bool:
    return bool(not changes.offline and not changes.practice and changes.offered and any(str(step.file).endswith(".py") for step in changes.offered))


def _start(parts: list[Any], folder: Path) -> tuple[Any, ...] | None:
    """Ask how the flow runs, until it can be started or the person skips."""
    from model_selector.interactive import ask

    model = str(flows._SETTINGS.get("reasoning_model"))
    print("\nHow does your flow run?", flush=True)
    from model_selector.screens import bullet

    print("")
    for line in ("Type the function that starts it, like 'app.py:handle'", "Type 'd' if it runs with Docker Compose", "Type 's' to skip"):
        print(f"  {bullet()} {line}", flush=True)
    print(
        "If your flow uses more than one repository, name the file that calls them.\n"
        "This runs your code on this computer. Use a test setup: anything it does,\n"
        "such as sending email or issuing refunds, really happens.\n"
        f"The file you name and your steps' prompts are sent to {model} to write inputs.\n"
        "The final answers, and any inputs of your own, are sent to it to be judged.",
        flush=True,
    )
    repos = [part.repo for part in parts]
    while True:
        typed = ask("Your choice: ", optional=True).strip()
        if typed.lower() in {"", "s", "skip", "n"}:
            return None
        try:
            if typed.lower() in {"d", "docker"}:
                return _start_compose(repos)
            file, function = flows.find_entry(typed, repos)
            try:
                python = flows.find_python(repos, file, function, folder)
            except flows.FlowStopped as exc:
                if "package your program needs is missing" not in str(exc):
                    raise
                print(f"{exc}\nType the Python that runs your program, such as one inside its .venv folder.", flush=True)
                chosen = ask("Python (or 's' to skip): ", optional=True).strip()
                if chosen.lower() in {"", "s", "skip"}:
                    return None
                python = flows.find_python(repos, file, function, folder, chosen)
            return "function", file, function, python
        except flows.FlowStopped as exc:
            print(str(exc), flush=True)


def _start_compose(repos: list[Path]) -> tuple[Any, ...]:
    from model_selector import flow_compose as compose
    from model_selector.interactive import ask

    file = compose.find_compose(ask("Compose file: ", optional=True), repos)
    url = compose.local_address(ask("Address to send each input to: ", optional=True))
    field = ask("Field that holds the input (Enter to send plain text): ", optional=True).strip()
    return "compose", file, url, field


def _check(run: dict[str, Any], parts: list[Any], folder: Path) -> bool:
    from model_selector import callguard

    started = _start(parts, folder)
    if started is None:
        return True
    if started[0] == "function":
        # Only here do the repositories share one Python, where one's module could stand in for the other's.
        clash = flows.shared_names([part.repo for part in parts])
        if clash:
            named = ", ".join(f"'{name}'" for name in clash)
            raise flows.FlowStopped(f"Your repositories both have {named}, so one could be run in place of the other.")
    before, checked = callguard.spent_usd(), _test_costs(parts)
    try:
        return _run(run, parts, started, folder)
    finally:
        # Backup test requests are counted with the changes, so they are left out here.
        run["flow_spent_usd"] = float(run.get("flow_spent_usd") or 0.0) + callguard.spent_usd() - before - (_test_costs(parts) - checked)


def _run(run: dict[str, Any], parts: list[Any], started: tuple[Any, ...], folder: Path) -> bool:
    from model_selector import callguard
    from model_selector.interactive import ask, progress_work

    changes = [part.changes for part in parts]
    if started[0] == "compose":
        from model_selector import flow_compose as compose

        _kind, file, url, field = started
        flow: Any = compose.ComposeFlow(changes, file, url, field, folder, flows._SETTINGS)
        function, label = "", f"{file.name} → {compose.shown_address(url)}"
        flow.check_file()
        about = f"The program is a set of services. A request to it is one piece of text{f' in the field {field!r}' if field else ''}."
    else:
        _kind, file, function, python = started
        flow = flows.Flow(changes, file, function, python, folder, flows._SETTINGS)
        label, about = f"{file.name}:{function}", file.read_text(encoding="utf-8", errors="replace")
    flow.steps = flows.candidates(flow.changes, flows.ranking_order(run.get("ranking")))
    flow.limit = flows.run_limit(flows._SETTINGS, run.get("ranking"))
    callguard.record_approval("flow-check", {"file": str(file), "function": function})
    prompts = [str(site.get("prompt") or "") for step in flow.steps for site in step.task.get("call_sites") or [] if site.get("prompt")]
    with progress_work("Writing inputs for your flow…"):
        flow.cases = flows.write_inputs(about, prompts, flows._SETTINGS)
    while True:
        best = {step.id: step.options[0] for step in flow.steps}
        needed = flow.estimate({}) + flow.estimate(best)
        print(f"\nWhole-flow check · {len(flow.cases)} inputs, {flows.RUNS} runs each · about ${needed:.2f}", flush=True)
        print("If the results drop, it tries changes one at a time, which costs more. It stops at your budget.", flush=True)
        print_next_steps([("y", "run it"), ("v", "see the inputs"), ("f", "use your own inputs"), ("n", "skip the check")])
        answer = ask("Your choice: ", optional=True).strip().lower()
        if answer == "v":
            for number, case in enumerate(flow.cases, start=1):
                print(f"\n{number}. {case['input']}\n   A good answer: {case['good']}", flush=True)
        elif answer == "f":
            print('One line for each input, like {"input": "...", "expected": "..."}.', flush=True)
            try:
                flow.cases = flows.read_cases(ask("File path: ", optional=True).strip().strip("\"'"))
                print("Names are removed from your inputs and the answers before judging, so a wrong name is not noticed.", flush=True)
            except flows.FlowStopped as exc:
                print(str(exc), flush=True)
        elif answer in {"y", "yes"}:
            if callguard.room_for(needed) or callguard.offer_to_raise(needed):
                break
        elif answer in {"", "n", "no", "s"}:
            return True
    today = flow.evaluate({})
    if today is None:
        raise flows.FlowStopped("The budget does not cover the check.")
    changing = flow.steps
    flow.steps = [step for step in changing if flow.in_flow(step)]
    outside = [step for step in changing if step not in flow.steps]
    if flow.routed:
        print("  Your current models are reached through OpenRouter for this check, as their own key is not set.", flush=True)
    if not flow.steps:
        raise flows.FlowStopped("Your flow did not reach any step that has a change, so there is nothing to compare.")
    flow.label = label
    first = [today]
    outcome = flows.search(flow.steps, lambda mix: first.pop() if not mix and first else flow.evaluate(mix))
    return _results(run, parts, flow, outcome, outside)


def _names(step: Any, pick: dict[str, Any] | None) -> tuple[str, str]:
    from model_selector.report.render import plain_model_name

    old = plain_model_name(step.old_model) if step.old_model else "your model"
    return old, plain_model_name(pick["model"]) if pick else old


def _verdict(score: Any, today: Any) -> str:
    if not score.total:
        return ""
    if score.verdict is not None:
        return "As good as today" if score.verdict else "Worse"
    if score.good * today.total == today.good * score.total:
        return "Same as today"
    if not flows.holds(score, today):
        return "Worse"
    return "Better than today" if score.good * today.total > today.good * score.total else "As good as today"


def result_lines(parts: list[Any], flow: Any, outcome: Any, outside: list[Any]) -> tuple[list[str], int]:
    """The results screen, and how many changes are left to offer."""
    from model_selector.current_models import is_retired

    changed = [step for step in flow.steps if step.id in outcome.chosen]
    offered = len(changed) + len(outside)
    suggested = len(flow.steps)
    noun = "change" if suggested == 1 else "changes"
    lines = [f"You had {suggested} suggested {noun} in this flow. After running the whole flow, {len(changed)} {'remains' if len(changed) == 1 else 'remain'}.", "", "  Good final answers"]
    rows = [("Your models today", outcome.today, "")]
    rows.append((f"All {suggested} {noun}", outcome.everything, _verdict(outcome.everything, outcome.today)))
    if changed and len(changed) != suggested:
        rows.append((f"Only these {len(changed)}", outcome.mix, _verdict(outcome.mix, outcome.today)))
    for label, score, verdict in rows:
        count = f"{score.good} of {score.total}" if score.total else "not run"
        lines.append(f"    {label:<24} {count:<10} {verdict}".rstrip())
    if outcome.today.good * 2 < outcome.today.total:
        lines += ["", "  Fewer than half of today's answers were good, so this comparison says little.", "  Read them with 'v' before relying on it."]
    lines += ["", f"  Flow cost per 1,000 runs   ${outcome.today.cost * 1000:.2f} → ${outcome.mix.cost * 1000:.2f}",
              f"  Typical time               {outcome.today.seconds:.1f} s → {outcome.mix.seconds:.1f} s"]
    if changed:
        lines += ["", f"CHANGE ({len(changed)})", f"  {'Step':<28} {'Now':<20} Change to"]
        for step in changed:
            old, new = _names(step, outcome.chosen[step.id])
            backup = "" if outcome.chosen[step.id]["model"] == step.options[0]["model"] else "  (backup: the first pick lowered quality)"
            lines.append(f"  {step.name:<28} {old:<20} {new}{backup}")
            if flow.partly(step):
                lines.append("      One of this step's calls did not run in the flow.")
    keep = [
        (step.name, _names(step, None)[0], "New model could not be tried" if step.id in outcome.untried else "Change lowered the final result", step.old_model)
        for step in flow.steps
        if step.id in outcome.dropped
    ]
    keep += [(step.name, _names(step, None)[0], "Not checked: the budget ran out", step.old_model) for step in flow.steps if step.id in outcome.unchecked]
    known = {step.id for step in flow.steps} | {step.id for step in outside}
    for step in [step for part in parts for step in part.changes.steps]:
        if step.step_id not in known:
            known.add(step.step_id)
            old = _names(flows.Step(step.step_id, step.name, {}, step.old_model, []), None)[0]
            keep.append((step.name, old, step.reason, step.old_model))
    if keep:
        lines += ["", f"KEEP AS IS ({len(keep)})", f"  {'Step':<28} {'Stays on':<20} Why"]
        for name, model, why, raw in keep:
            if raw and is_retired(raw):
                why += " (retired: replace it)"
            lines.append(f"  {name:<28} {model:<20} {why}")
    if outside:
        lines += ["", f"NOT CHECKED AS A FLOW ({len(outside)})", "  These steps did not run in it. Their changes rest on their own test."]
        for step in outside:
            old, new = _names(step, step.options[0])
            lines.append(f"  {step.name:<28} {old:<20} {new}")
    return lines, offered


def _compare(flow: Any, outcome: Any) -> None:
    for index, case in enumerate(flow.cases):
        print(f"\n{index + 1}. {case['input']}\n   A good answer: {case['good']}", flush=True)
        for label, score in (("Today", outcome.today), ("All changes", outcome.everything), ("This mix", outcome.mix)):
            for row in score.answers:
                if row["input"] == index:
                    text = " ".join(str(row.get("output") or row.get("error") or "").split())
                    print(f"   {label:<12} {'good    ' if row['good'] else 'not good'} {text[:200]}", flush=True)
                    break


def _results(run: dict[str, Any], parts: list[Any], flow: Any, outcome: Any, outside: list[Any]) -> bool:
    from model_selector.interactive import ask, progress_work

    lines, offered = result_lines(parts, flow, outcome, outside)
    print_section("Whole-flow results")
    print("\n".join(lines), flush=True)
    if not offered:
        print("\nNo change held up, so keep your current setup.", flush=True)
    while True:
        actions = [("y", f"continue with {'this' if offered == 1 else 'these'} {offered} {'change' if offered == 1 else 'changes'}")] if offered else []
        print_next_steps([*actions, ("v", "compare the final answers side by side"), ("n", "stop")])
        answer = ask("Your choice: ", optional=True).strip().lower()
        if answer == "v":
            _compare(flow, outcome)
        elif answer in {"y", "yes"} and offered:
            break
        elif answer in {"n", "no"} or not answer:
            print("Stopped. Nothing was pushed and no pull request was opened.", flush=True)
            return False
    ran = {step.id for step in flow.steps}
    unreached = {step.step_id for part in parts for step in part.changes.offered if step.step_id not in ran}
    partly = {step.id for step in flow.steps if flow.partly(step)}
    notes = {step_id: "not run by the whole-flow check" for step_id in unreached}
    notes.update({step_id: "one of its calls did not run in the whole-flow check" for step_id in partly & set(outcome.chosen)})
    with progress_work("Updating the list of changes…"):
        for part in parts:
            part.changes = flows.with_mix(part.changes, outcome, notes)
    run["flow_check"] = {
        "repos": {
            str(part.changes.repo): {
                "tested": {step.step_id: step.new_model for step in part.changes.offered if step.step_id in outcome.chosen},
                "outside": sorted(step.step_id for step in part.changes.offered if step.step_id in unreached),
                "partly": sorted(step.step_id for step in part.changes.offered if step.step_id in partly),
            }
            for part in parts
        },
        "start": flow.label,
        "inputs": len(flow.cases),
        "today": [outcome.today.good, outcome.today.total],
        "mix": [outcome.mix.good, outcome.mix.total],
    }
    return True


def _test_costs(parts: list[Any]) -> float:
    """What the test requests for the changes have cost. Repositories share one list of them."""
    return sum({key: cost for part in parts for key, cost in part.changes._costs.items()}.values())
