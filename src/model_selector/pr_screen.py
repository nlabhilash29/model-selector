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
        if step.step_id in left_out_by_you:
            lines.append(f"  - {number}. {step.name}: left out by you")
        elif step.offered:
            lines.append(f"  {tick()} {number}. {step.name}: {_change_text(step)}")
            if getattr(step, "question", ""):
                lines.append(f"        your code will send a {step.question} question instead of a chat message")
            if getattr(step, "tests", None):
                from model_selector.safe_pr import tests_warning

                lines.append(f"        {tests_warning(step)}")
            if step.new_routing and step.old_routing and step.new_routing != step.old_routing:
                lines.append(f"        requests will go to {step.new_routing} instead of {step.old_routing}")
        else:
            lines.append(f"  {_cross()} {number}. {step.name}: left out. {step.reason}")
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


def offer(run: dict[str, Any], *, repo: Path, out_dir: Path, decisions_path: Path, chosen: bool = False) -> None:
    from model_selector import modes
    from model_selector.interactive import ask, stdin_is_interactive

    if not stdin_is_interactive():
        return
    if not [row for row in run.get("decisions") or [] if (row.get("pick") or {}).get("model")]:
        print("No step has a model that met every must-meet target, so there is no pull request to prepare.", flush=True)
        return
    if not chosen:  # Otherwise the person already asked for a pull request.
        print_section("What next?")
        print_next_steps([("p", "prepare a pull request with these model changes"), ("n", "stop")])
        if ask("Next choice: ", optional=True).strip().lower() not in {"p", "pr"}:
            print("Stopped. The report is saved. No pull request was opened.", flush=True)
            return
    print_section("Checking the changes")
    changes = modes._safe_changes(run, repo=repo, decisions_path=decisions_path, quiet=True)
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


def _finish(run: dict[str, Any], *, out_dir: Path, extra_cost: float, link: str | None = None, count: int = 0) -> None:
    from model_selector.interactive import ask

    report = Path(out_dir) / "report.html"
    spent = float((run.get("budget") or {}).get("spent_usd") or 0.0) + extra_cost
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
