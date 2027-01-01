"""The whole-flow check, as the person sees it. It sits between trying each change and the pull request."""

from __future__ import annotations

import tempfile
import textwrap
import time
from pathlib import Path
from typing import Any

from model_selector import flow_check as flows
from model_selector.screens import bullet, print_next_steps, print_section, tick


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

    model = str(flows._SETTINGS.get("reasoning_model")).split("/")[-1]
    print_section("Where does your flow start?")
    if len(parts) > 1:
        print("\n  Name the file that calls your repositories.", flush=True)
    print(
        "\n  ! Your code really runs, so use a test setup.\n"
        f"  ! Your code file, prompts, inputs and answers are sent to {model}.\n",
        flush=True,
    )
    mark = bullet()
    print(f"  {mark} Type the file and function where your flow starts, for example 'app.py:handle'", flush=True)
    print("    (app.py is the file, handle is the function that calls your steps)", flush=True)
    print(f"  {mark} Type 'd' if it runs with Docker Compose", flush=True)
    print(f"  {mark} Type 's' to skip\n", flush=True)
    repos = [part.repo for part in parts]
    while True:
        typed = ask("Flow starts at: ", optional=True).strip()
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
    print("")
    with progress_work("Writing inputs for your flow…", done_text=f"{tick()} Inputs written"):
        flow.cases = flows.write_inputs(about, prompts, flows._SETTINGS)
    while True:
        best = {step.id: step.options[0] for step in flow.steps}
        needed = 2 * flow.estimate({}) + 2 * flow.estimate(best)
        print_section(f"Whole-flow check · {len(flow.cases)} inputs, {flows.RUNS} runs each")
        cap = callguard.spend_cap()
        limit = f"up to your budget of ${cap:.2f}" if cap is not None else "it costs more"
        print(f"\n  Likely about ${needed:.2f}. If results drop, {limit}.", flush=True)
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

    say = Narrator(flow)
    flow.on_short = say.ask_for_more
    runs = []
    for number in (1, 2):
        say.today_starts(number)
        score = flow.evaluate({})
        if score is None:
            raise flows.FlowStopped("The budget does not cover the check.")
        say.today_done(score)
        runs.append(score)
        if number == 1 and flow.routed:
            print("  Your current models are reached through OpenRouter for this check, as their own key is not set.", flush=True)
    today = flows._added(runs[0], runs[1])
    changing = flow.steps
    flow.steps = [step for step in changing if flow.in_flow(step)]
    outside = [step for step in changing if step not in flow.steps]
    if not flow.steps:
        raise flows.FlowStopped("Your flow did not reach any step that has a change, so there is nothing to compare.")
    flow.label = label
    say.begin(flow.steps, today)
    outcome = flows.search(flow.steps, flow.evaluate, say, today)
    say.finish(outcome)
    return _results(run, parts, flow, outcome, outside)


def _plain(model: Any) -> str:
    from model_selector.report.render import plain_model_name

    return plain_model_name(str(model)) if model else "your model"


class Narrator:
    """Says, for each run of the flow, what is being tried, how it did, and what happens next."""

    def __init__(self, flow: Any) -> None:
        self.flow = flow
        self.steps: list[Any] = []
        self.today: Any = None
        self.number = 0
        self.most = 0
        self.mix: dict[str, Any] = {}
        self.step: Any = None
        self.earlier: Any = None  # This mix's first run, when it is run again.
        self.decided: dict[str, bool] = {}
        self.last_run = False
        self.started = time.monotonic()
        self.took: list[float] = []
        self.run_began = self.started

    def _status(self, low: int, high: int) -> str:
        from model_selector import callguard

        parts = [f"Elapsed {int((time.monotonic() - self.started) // 60)} min"]
        if self.took:
            each = sum(self.took) / len(self.took) / 60
            least, most = max(1, round(low * each)), max(1, round(high * each))
            parts.append(f"about {least} min left" if least == most else f"about {least} to {most} min left")
        cap = callguard.spend_cap()
        parts.append(f"${callguard.spent_usd():.2f} of ${cap:.2f}" if cap is not None else f"${callguard.spent_usd():.2f} spent")
        return " · ".join(parts)

    def today_starts(self, number: int) -> None:
        print_section("Today's models, " + ("first run" if number == 1 else "second run, to steady the score"))
        print(self._status(2, 6), flush=True)
        self.run_began = time.monotonic()

    def today_done(self, score: Any) -> None:
        self.took.append(time.monotonic() - self.run_began)
        print(f"  Today's models     {score.good} of {score.total} good", flush=True)

    def begin(self, steps: list[Any], today: Any) -> None:
        self.steps, self.today = steps, today
        # Every model of every step, and the first run of all of them, each possibly run twice.
        self.most = 2 * (1 + sum(len(step.options) for step in steps)) + len(steps)

    def _left(self) -> int:
        return sum(1 for step in self.steps if step.id not in self.decided)

    def _changed(self) -> list[str]:
        lines = []
        shown = [self.step] if self.step else [step for step in self.steps if step.id in self.mix]
        for step in shown:
            lines.append(f"    {step.name:<22} {_plain(step.old_model)} → {_plain(self.mix[step.id]['model'])}")
        kept = [step.name for step in self.steps if self.step and step.id in self.mix and step is not self.step]
        if kept:
            lines.append(f"    Already kept           {', '.join(kept)}")
        return lines

    def confirming(self, mix: dict[str, Any]) -> None:
        self.last_run = True
        self.start(mix, None, True)

    def start(self, mix: dict[str, Any], step: Any, again: bool) -> None:
        self.number += 1
        self.mix, self.step = mix, step
        if not again:
            self.earlier = None
        if self.last_run:
            what = "the recommended " + ("changes" if len(mix) > 1 else "change")
        elif step is None:
            what = f"all {len(mix)} suggested changes" if len(mix) > 1 else "the suggested change"
        else:
            backup = " (backup model)" if mix[step.id]["model"] != step.options[0]["model"] else ""
            what = f"{step.name}{backup}"
        more = ", once more" if self.last_run else ", again" if again else ""
        print_section(f"Iteration {self.number} of at most {self.most} · {what}{more}")
        print(self._status(1, max(2, 2 * self._left())), flush=True)
        print("\n".join(self._changed()), flush=True)

        self.run_began = time.monotonic()

    def done(self, score: Any, result: str) -> None:
        self.took.append(time.monotonic() - self.run_began)
        if score.total:
            print(f"  Today's models     {self.today.good} of {self.today.total} good (from the start)", flush=True)
            print(f"  Suggested models   {score.good} of {score.total} good", flush=True)
        several = self.step is None and len(self.mix) > 1
        these = "these changes are" if several else "this change is"
        backup_left = self.step is not None and self.mix[self.step.id]["model"] != self.step.options[-1]["model"]
        words = {
            "close": "one answer short. Running it again to rule out chance.",
            "confirm": f"as good as today. Running it again, so both are compared on {self.today.total} answers.",
            "confirmed": f"as good as today over {score.total} answers, so this is what is recommended.",
            "not confirmed": "the results dropped on the second run, so the last change added is taken out.",
            "all kept": f"as good as today, so {these} kept.",
            "kept": "as good as today, so this change is kept.",
            "all worse": "the results dropped. Adding the changes one at a time, to find the cause.",
            "not kept": "the results dropped, so this model is not kept. "
            + ("Trying the backup." if backup_left else "This step stays on today's model."),
            "cannot": "this could not be run, so it is not kept.",
        }[result]
        print(f"  Result: {words}", flush=True)
        if self.step is not None and result in {"kept", "not kept", "cannot"} and (result == "kept" or not backup_left):
            self.decided[self.step.id] = result == "kept"

    def reused(self, mix: dict[str, Any], step: Any, score: Any, holding: bool) -> None:
        backup_left = mix[step.id]["model"] != step.options[-1]["model"]
        print(f"\n  {step.name} → {_plain(mix[step.id]['model'])}: this mix was already tried at the start.", flush=True)
        if not score.total:
            after = "Trying the backup." if backup_left else "This step stays on today's model."
            print(f"  Result: it could not be run, so it is not kept. {after}", flush=True)
            if not backup_left:
                self.decided[step.id] = False
        elif not holding:
            after = "Trying the backup." if backup_left else "This step stays on today's model."
            print(f"  Result: the results dropped, so this model is not kept. {after}", flush=True)
            if not backup_left:
                self.decided[step.id] = False
        else:
            self.decided[step.id] = True

    def ask_for_more(self, needed: float) -> bool:
        """The budget does not cover the next run. Ask, rather than stop without saying."""
        from model_selector import callguard
        from model_selector.interactive import ask, pause_progress

        pause_progress()
        spent, cap = callguard.spent_usd(), callguard.spend_cap() or 0.0
        waiting = [step.name for step in self.steps if step.id not in self.decided]
        least = max(spent + needed, cap) + 0.005
        print_section("Budget reached during the whole-flow check")
        print(f"\n  Spent so far     ${spent:.2f} of ${cap:.2f}", flush=True)
        if self.steps:
            print(f"  Checked          {len(self.steps) - len(waiting)} of {len(self.steps)} changes", flush=True)
            print(f"  Still to check   {', '.join(waiting)}", flush=True)
        print(f"  To finish        at least ${needed * max(1, len(waiting)):.2f} more\n", flush=True)
        mark = bullet()
        print(f"  {mark} Type a new total budget of at least ${least:.2f} to continue", flush=True)
        print(f"  {mark} Type 'n' to stop and keep only what was checked\n", flush=True)
        raw = ask("New budget: ", optional=True).strip().lstrip("$")
        try:
            value = float(raw)
        except ValueError:
            return False
        if not (spent + needed <= value < float("inf") and value > cap):
            return False
        callguard.choose_cap(value)
        return True

    def finish(self, outcome: Any) -> None:
        if outcome.unchecked or outcome.unconfirmed:
            why = "your budget was reached."
        elif outcome.mix is outcome.everything and outcome.chosen:
            why = "the results held up."
        else:
            why = "every change has been tried."
        kept = [step.name for step in self.steps if step.id in outcome.chosen]
        stays = [step.name for step in self.steps if step.id in outcome.dropped and step.id not in outcome.untried]
        tried = [step.name for step in self.steps if step.id in outcome.untried]
        print_section("Final result")
        print(f"  Why the check ends here: {why}", flush=True)
        if kept:
            print(textwrap.fill(", ".join(kept), 78, initial_indent="  Keep the new model for    ", subsequent_indent=" " * 28), flush=True)
        if stays:
            print(textwrap.fill(f"{', '.join(stays)} (it lowered the results)", 78, initial_indent="  Stay on today's for       ", subsequent_indent=" " * 28), flush=True)
        if tried:
            print(textwrap.fill(f"{', '.join(tried)} (the new model could not be tried)", 78, initial_indent="  Stay on today's for       ", subsequent_indent=" " * 28), flush=True)


def _names(step: Any, pick: dict[str, Any] | None) -> tuple[str, str]:
    old = _plain(step.old_model)
    return old, _plain(pick["model"]) if pick else old


def _verdict(score: Any, today: Any) -> str:
    if not score.total:
        return ""
    if score.verdict is False or (score.verdict is None and not flows.holds(score, today)):
        return "Worse"
    return "Better" if score.good * today.total > today.good * score.total else "As good"


def _share(score: Any) -> str:
    if not score.total:
        return "not run"
    return f"{round(100 * score.good / score.total)}%  ({score.good} of {score.total})"


def _row(label: str, under: str, score: Any, verdict: str = "") -> list[str]:
    """A line of the first table. Text under a label wraps inside the first column."""
    lines = [f"  {label:<34} {_share(score):<18} {verdict}".rstrip()]
    if under:
        lines += [f"  {part}" for part in textwrap.wrap(under, 32)]
    return [*lines, ""]


def result_lines(parts: list[Any], flow: Any, outcome: Any, outside: list[Any]) -> tuple[list[str], int]:
    """The results screen, and how many changes are left to offer."""
    from model_selector.current_models import is_retired

    changed = [step for step in flow.steps if step.id in outcome.chosen]
    offered = len(changed) + len(outside)
    suggested = len(flow.steps)
    waiting = len(outcome.unchecked)
    if not changed and waiting:
        headline = f"The budget ran out before {'this change' if suggested == 1 else 'these changes'} could be decided."
    elif not changed:
        headline = f"None of your {suggested} suggested {'change is' if suggested == 1 else 'changes are'} worth making."
    else:
        headline = f"{len(changed)} of your {suggested} suggested {'change' if suggested == 1 else 'changes'} {'is' if len(changed) == 1 else 'are'} worth making."
    lines = [headline]
    if changed and waiting:
        lines.append(f"{waiting} could not be checked, as the budget ran out.")
    if outcome.unconfirmed:
        lines.append("The recommended changes were run once only: the budget ran out before the second run.")
    lines += ["", f"{'Final results':<36} Correct answers", ""]
    lines += _row("Models today", "", outcome.today)
    lines += _row("Suggested models", f"({suggested} new {'model' if suggested == 1 else 'models'})", outcome.everything, _verdict(outcome.everything, outcome.today))
    if changed:
        named = " and ".join([", ".join(step.name for step in changed[:-1]), changed[-1].name] if len(changed) > 1 else [changed[0].name])
        under = f"({len(changed)} new {'model for the step' if len(changed) == 1 else 'models for the steps'}: {named})"
        lines += _row("Recommended changes", under, outcome.mix, _verdict(outcome.mix, outcome.today))
    if 0 < outcome.everything.total < outcome.today.total and not flows.holds(outcome.everything, outcome.today):
        lines += [f"  {outcome.everything.total} answers means that mix was clearly worse, so it was not run a second time.", ""]
    if outcome.today.good * 2 < outcome.today.total:
        lines += ["  Fewer than half of today's answers were good, so this comparison says little.", "  Read them with 'v' before relying on it.", ""]
    after = [
        f"{'After the recommended changes':<37}{'Today':<9}After",
        "",
        f"  {'Cost per 1,000 customer messages':<35}{f'${outcome.today.cost * 1000:.2f}':<9}${outcome.mix.cost * 1000:.2f}",
        f"  {'Time to answer 1 message':<35}{f'{outcome.today.seconds:.1f} s':<9}{outcome.mix.seconds:.1f} s",
    ]
    lines += after if changed else []
    if changed:
        lines += ["", f"CHANGE ({len(changed)})"]
        for step in changed:
            old, new = _names(step, outcome.chosen[step.id])
            lines.append(f"  {step.name:<22} {old} → {new}")
            if outcome.chosen[step.id]["model"] != step.options[0]["model"]:
                first = "gave fewer correct answers" if step.id in outcome.fell else "could not be tried"
                lines += [f"    The first suggestion {first},", "    so its backup is used."]
            if flow.partly(step):
                lines.append("    One of this step's calls did not run in the flow.")
    keep: list[tuple[str, str, str, str]] = []
    for step in flow.steps:
        if step.id in outcome.untried:
            why = "Its new model could not be tried."
        elif step.id in outcome.dropped:
            worse = outcome.fell.get(step.id)
            why = f"With the new model, correct answers fell to {round(100 * worse.good / worse.total)}%." if worse else "The new model lowered the results."
        elif step.id in outcome.unchecked:
            why = "Not checked: the budget ran out."
        else:
            continue
        keep.append((step.name, _names(step, None)[0], why, step.old_model))
    known = {step.id for step in flow.steps} | {step.id for step in outside}
    for step in [step for part in parts for step in part.changes.steps]:
        if step.step_id not in known:
            known.add(step.step_id)
            keep.append((step.name, _plain(step.old_model), step.reason, step.old_model))
    if keep:
        lines += ["", f"KEEP AS IS ({len(keep)})"]
        for name, model, why, raw in keep:
            lines.append(f"  {name:<22} stays on {model}" + (" (retired: replace it)" if raw and is_retired(raw) else ""))
            lines.append(f"    {why}")
    if outside:
        lines += ["", f"NOT CHECKED AS A FLOW ({len(outside)})", "  These steps did not run in it. Their changes rest on their own test."]
        for step in outside:
            old, new = _names(step, step.options[0])
            lines.append(f"  {step.name:<22} {old} → {new}")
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
