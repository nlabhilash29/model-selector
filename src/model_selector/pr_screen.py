"""The pull request screen: what will change, what was left out, and a link at the end."""

from __future__ import annotations

import subprocess  # nosec B404 - opens the finished report with the system viewer
import sys
from pathlib import Path
from typing import Any

from model_selector.screens import print_next_steps, print_section, tick


def _cross() -> str:
    return "✗" if tick() == "✓" else "x"


def _change_text(step: Any) -> str:
    from model_selector.report.render import plain_model_name

    old = plain_model_name(step.old_model) if step.old_model else "your model"
    return f"{old} → {plain_model_name(step.new_model)}" if tick() == "✓" else f"{old} to {plain_model_name(step.new_model)}"


def screen_lines(changes: Any, left_out_by_you: set[str]) -> list[str]:
    """One line per step, numbered so a step can be left out by typing its number."""
    lines = []
    for number, step in enumerate(changes.steps, start=1):
        lines += _step_lines(number, step, step.step_id in left_out_by_you)
    return lines


def _step_lines(number: int, step: Any, left_out_by_you: bool) -> list[str]:
    if left_out_by_you:
        return [f"  - {number}. {step.name}: left out by you"]
    if not step.offered:
        return [f"  {_cross()} {number}. {step.name}: left out. {step.reason}"]
    lines = [f"  {tick()} {number}. {step.name}: {_change_text(step)}"]
    if getattr(step, "question", ""):
        lines.append(f"        your code will send a {step.question} question instead of a chat message")
    if getattr(step, "tests", None):
        from model_selector.safe_pr import tests_warning

        lines.append(f"        {tests_warning(step)}")
    if step.new_routing and step.old_routing and step.new_routing != step.old_routing:
        lines.append(f"        requests will go to {step.new_routing} instead of {step.old_routing}")
    if getattr(step, "note", ""):
        lines.append(f"        {step.note}")
    return lines


def _menu(changes: Any, chosen: list[Any]) -> None:
    actions = []
    if chosen:
        noun = "step" if len(chosen) == 1 else "steps"
        actions.append(("y", f"open the pull request with {len(chosen)} {noun}"))
    offered = [str(number) for number, step in enumerate(changes.steps, start=1) if step.offered]
    if offered:
        actions.append(("number", "leave a step out, or put it back"))
        actions.append(("v", "view the code changes"))
    actions.append(("n", "stop"))
    print_next_steps(actions)


def offer(run: dict[str, Any], *, repo: Path | list[Path], out_dir: Path, decisions_path: Path, chosen: bool = False) -> None:
    from model_selector import modes
    from model_selector.interactive import ask, stdin_is_interactive

    if not stdin_is_interactive():
        return
    repos = list(repo) if isinstance(repo, (list, tuple)) else [repo]
    repo = repos[0]
    if not [row for row in run.get("decisions") or [] if (row.get("pick") or {}).get("model")]:
        print("No step has a model that met every must-meet target, so there is no pull request to prepare.", flush=True)
        return
    if not chosen:  # Otherwise the person already asked for a pull request.
        print_section("What next?")
        print_next_steps([("p", "prepare a pull request with these model changes"), ("n", "stop")])
        if ask("Next choice: ", optional=True).strip().lower() not in {"p", "pr"}:
            print("Stopped. The report is saved. No pull request was opened.", flush=True)
            return
    if len(repos) > 1:
        _offer_each(run, repos, out_dir=out_dir, decisions_path=decisions_path)
        return
    print_section("Checking the changes")
    changes = modes._safe_changes(run, repo=repo, decisions_path=decisions_path, quiet=True)
    from model_selector import flow_screen
    from model_selector.repo_changes import RepoChanges

    part = RepoChanges(Path(repo).expanduser().resolve(), Path(repo).name, "", changes)
    if not flow_screen.offer(run, [part]):
        return
    changes = part.changes
    skipped: set[str] = set()
    print_section("Pull request")
    print("\n".join(screen_lines(changes, skipped)), flush=True)
    while True:
        current = changes.without(skipped) if skipped else changes
        _menu(changes, current.offered)
        answer = ask("Your choice: ", optional=True).strip().lower()
        if answer in {"n", "no"} or (not answer and not current.offered):
            print("Stopped. Nothing was pushed and no pull request was opened.", flush=True)
            return
        if answer in {"y", "yes"} and current.offered:
            link = modes._prepare_pull_request(
                run, repo=repo, out_dir=out_dir, decisions_path=decisions_path, changes=current, approved=True
            )
            _finish(run, out_dir=out_dir, extra_cost=float(getattr(changes, "cost_usd", 0.0) or 0.0), link=link, count=len(current.offered))
            return
        if answer == "v":
            print_section("Code changes")
            print(current.patch or "There are no code changes.", flush=True)
        elif answer.isdigit() and 1 <= int(answer) <= len(changes.steps) and changes.steps[int(answer) - 1].offered:
            skipped ^= {changes.steps[int(answer) - 1].step_id}
            print("\n".join(screen_lines(changes, skipped)), flush=True)
        else:
            print("That is not one of the choices. Type 'n' to stop.", flush=True)


def repo_screen(everything: Any, skipped: set[tuple[Path, str]]) -> tuple[list[str], dict[int, tuple[Path, Any]]]:
    """The steps under the name of their repository, and which step each number stands for."""
    lines: list[str] = []
    numbers: dict[int, tuple[Path, Any]] = {}
    for part in everything.repos:
        lines.append(f"  {part.label}")
        if not part.changes.steps:
            lines.append("  No step in this repository was tested, so nothing changes here.")
        for step in part.changes.steps:
            number = len(numbers) + 1
            numbers[number] = (part.repo, step)
            lines += _step_lines(number, step, (part.repo, step.step_id) in skipped)
    if everything.unplaced:
        lines.append("  Not in any of these repositories")
        for number, step in enumerate(everything.unplaced, start=len(numbers) + 1):
            lines += _step_lines(number, step, False)
    return lines, numbers


def _open_text(ready: list[Any], total: int) -> str:
    if len(ready) == 1:
        return f"open 1 pull request, in {ready[0].label}"
    if len(ready) == total:
        return f"open {len(ready)} pull requests, one in each repo"
    return f"open {len(ready)} pull requests, in {', '.join(part.label for part in ready[:-1])} and {ready[-1].label}"


def _offer_each(run: dict[str, Any], repos: list[Path], *, out_dir: Path, decisions_path: Path) -> None:
    """One pull request for each repository that has changes."""
    from model_selector.interactive import ask, progress_work
    from model_selector.repo_changes import prepare_all

    print_section("Checking the changes")
    with progress_work("Trying each change…"):
        everything = prepare_all(run, repos, decisions_path=decisions_path)
    from model_selector import flow_screen

    if not flow_screen.offer(run, everything.repos):
        return
    everything.cost_usd = flow_screen._test_costs(everything.repos)
    skipped: set[tuple[Path, str]] = set()
    print_section("Pull requests")
    lines, numbers = repo_screen(everything, skipped)
    print("\n" + "\n".join(lines), flush=True)
    while True:
        parts = [part.without(step_id for repo, step_id in skipped if repo == part.repo) for part in everything.repos]
        ready = [part for part in parts if part.ready]
        actions = [("y", _open_text(ready, len(parts)))] if ready else []
        if any(step.offered for _repo, step in numbers.values()):
            actions += [("number", "leave a step out, or put it back"), ("v", "view the code changes")]
        print_next_steps([*actions, ("n", "stop")])
        answer = ask("Your choice: ", optional=True).strip().lower()
        if answer in {"n", "no"} or (not answer and not ready):
            print("Stopped. Nothing was pushed and no pull request was opened.", flush=True)
            return
        if answer in {"y", "yes"} and ready:
            _open_each(run, ready, out_dir=out_dir, extra_cost=everything.cost_usd)
            return
        if answer == "v":
            print_section("Code changes")
            for part in ready:
                print(f"\n{part.label}\n\n{part.changes.patch}", flush=True)
            if not ready:
                print("There are no code changes.", flush=True)
        elif answer.isdigit() and int(answer) in numbers and numbers[int(answer)][1].offered:
            repo, step = numbers[int(answer)]
            skipped ^= {(repo, step.step_id)}
            print("\n" + "\n".join(repo_screen(everything, skipped)[0]), flush=True)
        else:
            print("That is not one of the choices. Type 'n' to stop.", flush=True)


def _open_each(run: dict[str, Any], ready: list[Any], *, out_dir: Path, extra_cost: float) -> None:
    from model_selector import modes
    from model_selector.privacy import safe_error

    done: list[tuple[Any, str | None, list[str]]] = []
    if run.get("flow_check"):
        # What every repository ends up with, as a step may have been left out since the check.
        run["flow_check"]["offered"] = {repo: {} for repo in run["flow_check"]["repos"]}
        for part in ready:
            run["flow_check"]["offered"][str(part.changes.repo)] = {step.step_id: step.new_model for step in part.changes.offered}
    for part in ready:
        print(f"\n{part.label}", flush=True)
        problems: list[str] = []
        link = None
        try:
            link = modes._prepare_pull_request(
                run,
                repo=part.repo,
                out_dir=Path(out_dir) / "repos" / part.folder,
                decisions_path=Path(out_dir) / "model-decisions.yaml",
                changes=part.changes,
                approved=True,
                problems=problems,
            )
        except Exception as exc:  # noqa: BLE001 — the other repositories still get their pull request
            problems.append(safe_error(exc))
        done.append((part, link, problems))

    opened = sum(1 for _part, link, _problems in done if link)
    print_section("Pull requests opened" if opened > 1 else "Pull request opened" if opened else "No pull request was opened")
    failed = len(done) - opened
    if failed:
        print(f"\n{opened} of {len(done)} pull requests opened. See below for the rest.\n", flush=True)
    else:
        print("\nYour request is now completed.\n", flush=True)
    width = max(len("Your report"), *(len(part.label) for part, _link, _problems in done))
    gap = " " * (width + 5)
    for part, link, problems in done:
        if link:
            count = len(part.changes.offered)
            print(f"  {part.label:<{width}} : {link}", flush=True)
            print(f"{gap}{count} {'change' if count == 1 else 'changes'}. Review it before merging.", flush=True)
        else:
            lines = [line for problem in problems or ["Something went wrong."] for line in problem.splitlines()]
            print(f"  {part.label:<{width}} : No pull request. {lines[0]}", flush=True)
            for line in lines[1:]:
                print(f"{gap}{line}", flush=True)
    report = Path(out_dir) / "report.html"
    spent = float((run.get("budget") or {}).get("spent_usd") or 0.0) + extra_cost + float(run.get("flow_spent_usd") or 0.0)
    print(f"  {'Your report':<{width}} : {report}", flush=True)
    print(f"  {'Total spent':<{width}} : ${spent:.2f}", flush=True)
    _offer_report(report)


def _finish(run: dict[str, Any], *, out_dir: Path, extra_cost: float, link: str | None = None, count: int = 0) -> None:
    report = Path(out_dir) / "report.html"
    spent = float((run.get("budget") or {}).get("spent_usd") or 0.0) + extra_cost + float(run.get("flow_spent_usd") or 0.0)
    if link:
        noun = "change" if count == 1 else "changes"
        print_section("Pull request opened")
        print("\nYour request is now completed.\n", flush=True)
        print(f"  Pull request : {link}", flush=True)
        print(f"                 {count} {noun}. Review it before merging.", flush=True)
        print(f"  Your report  : {report}", flush=True)
        print(f"  Total spent  : ${spent:.2f}", flush=True)
    else:
        print_section("Done")
        print(f"Your report: {report}", flush=True)
        print(f"Total spent: ${spent:.2f}", flush=True)
    _offer_report(report)


def _offer_report(report: Path) -> None:
    from model_selector.interactive import ask

    print_next_steps([("o", "open the report"), ("n", "finish")])
    if ask("Your choice: ", optional=True).strip().lower() in {"o", "open"}:
        opener = "open" if sys.platform == "darwin" else "xdg-open"
        try:
            if sys.platform.startswith("win"):
                import os

                os.startfile(str(report))  # type: ignore[attr-defined]  # nosec B606
            else:
                subprocess.run([opener, str(report)], check=False)  # nosec B603
        except OSError:
            print(f"It could not be opened from here. Open this file: {report}", flush=True)
