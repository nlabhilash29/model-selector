"""The whole-flow check, as the person sees it. It sits between trying each change and the pull request."""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from model_selector import flow_check as flows
from model_selector.screens import bullet, console_supports_unicode, print_next_steps, print_section, tick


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
                return _start_compose(parts, folder)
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


def _explain(title: str, say: str, example: str) -> None:
    print(f"\n{title}\n  {say}\n  Example: {example}", flush=True)


def _ask_extra(field: str) -> dict[str, Any]:
    """Fields sent with every input, typed as JSON."""
    from model_selector.interactive import ask

    _explain("Other fields every request needs", "Type them as JSON, or press Enter if there are none.", '{"customer_id": "test-1", "channel": "web"}')
    while True:
        typed = ask("Other fields: ", optional=True).strip()
        if not typed:
            return {}
        try:
            found = json.loads(typed)
        except ValueError as exc:
            print(f"That is not valid JSON ({getattr(exc, 'msg', 'it could not be read')}). Use straight double quotes, as in the example.", flush=True)
            continue
        if not isinstance(found, dict):
            print("Type names and values inside { }, as in the example.", flush=True)
        elif field in found:
            print(f"'{field}' already holds the input, so leave it out.", flush=True)
        else:
            return found


def _read_hidden(prompt: str) -> str:
    """Read one hidden line of any length. A terminal's own line reading stops at about 1,000 characters on a Mac."""
    from model_selector.interactive import ask_secret

    try:
        import termios

        if not sys.stdin.isatty():
            return ask_secret(prompt)
        fd = sys.stdin.fileno()
        before = termios.tcgetattr(fd)
    except (ImportError, OSError, ValueError):  # Windows reads hidden text a key at a time already.
        return ask_secret(prompt)
    quiet = termios.tcgetattr(fd)
    quiet[3] &= ~(termios.ECHO | termios.ICANON)
    quiet[6][termios.VMIN], quiet[6][termios.VTIME] = 1, 0
    typed = bytearray()
    try:
        termios.tcsetattr(fd, termios.TCSADRAIN, quiet)
        print(prompt, end="", flush=True)
        while True:
            key = os.read(fd, 1)
            if key in (b"", b"\n", b"\r", b"\x04"):
                break
            if key in (b"\x7f", b"\x08"):
                del typed[-1:]
            elif key == b"\x15":  # Clear the line.
                typed.clear()
            else:
                typed += key
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, before)
        print(flush=True)
    return typed.decode("utf-8", errors="replace")


def _ask_login() -> tuple[str, str] | None:
    """A header the service asks for. Its value is typed hidden and kept only while this runs."""
    from model_selector.interactive import ask, ask_secret

    _explain("Login header your service needs", "Type the header's name, or press Enter if there is none.", "Authorization")
    while True:
        name = ask("Header name: ", optional=True).strip()
        if not name:
            return None
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name.lower() in {"host", "content-length", "content-type"}:
            print("Type only the header's name, such as Authorization or X-Api-Key. Its value is asked next.", flush=True)
            continue
        _explain("Header value", "Type or paste it. It stays hidden and is not saved.", "Bearer my-test-token")
        while True:
            value = _read_hidden("Header value: ").strip()
            if not value:
                print("No value typed. Type the header's name again, or press Enter if there is none.", flush=True)
                break
            if value.isascii() and value.isprintable():
                return name, value
            print("Type the value on one line, in plain characters.", flush=True)


def _start_compose(parts: list[Any], folder: Path) -> tuple[Any, ...]:
    """Everything that can be checked for free is checked here, so a problem brings back the question."""
    from model_selector import flow_compose as compose
    from model_selector.interactive import ask

    compose.check_docker()
    repos = [part.repo for part in parts]
    file = compose.find_compose(ask("Compose file: ", optional=True), repos)
    url = compose.local_address(ask("Address to send each input to: ", optional=True))
    compose.ComposeFlow([part.changes for part in parts], file, url, "", folder, flows._SETTINGS).check_file()
    _explain("Field that holds the input", "Type its name, or press Enter to send the message as plain text.", "message")
    field = ask("Field name: ", optional=True).strip()
    extra = _ask_extra(field) if field else {}  # Plain text has no room for other fields.
    return "compose", file, url, field, extra, _ask_login()


class _CouldNotStart(flows.FlowStopped):
    """The program did not run even once, so another try is offered."""


def _check(run: dict[str, Any], parts: list[Any], folder: Path) -> bool:
    from model_selector import callguard

    written: dict[str, list[dict[str, str]]] = {}  # Inputs already paid for, kept for another try.
    while True:
        started = _start(parts, folder)
        if started is None:
            return True
        try:
            return _checked(run, parts, started, folder, written)
        except _CouldNotStart as exc:
            print(f"\n{exc}\nFix it and start the flow again, or type 's' to skip.", flush=True)


def _checked(run: dict[str, Any], parts: list[Any], started: tuple[Any, ...], folder: Path, written: dict[str, Any]) -> bool:
    from model_selector import callguard

    if started[0] == "function":
        # Only here do the repositories share one Python, where one's module could stand in for the other's.
        clash = flows.shared_names([part.repo for part in parts])
        if clash:
            named = ", ".join(f"'{name}'" for name in clash)
            raise flows.FlowStopped(f"Your repositories both have {named}, so one could be run in place of the other.")
    before, checked = callguard.spent_usd(), _test_costs(parts)
    try:
        return _run(run, parts, started, folder, written)
    finally:
        # Backup test requests are counted with the changes, so they are left out here.
        run["flow_spent_usd"] = float(run.get("flow_spent_usd") or 0.0) + callguard.spent_usd() - before - (_test_costs(parts) - checked)


def _run(run: dict[str, Any], parts: list[Any], started: tuple[Any, ...], folder: Path, written: dict[str, Any] | None = None) -> bool:
    from model_selector import callguard
    from model_selector.interactive import ask, progress_work

    changes = [part.changes for part in parts]
    if started[0] == "compose":
        from model_selector import flow_compose as compose

        _kind, file, url, field, extra, login = started
        flow: Any = compose.ComposeFlow(changes, file, url, field, folder, flows._SETTINGS, extra, login)
        function, label = "", f"{file.name} → {compose.shown_address(url)}"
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
    written = {} if written is None else written
    if about in written:
        flow.cases = written[about]
    else:
        with progress_work("Writing inputs for your flow…", done_text=f"{tick()} Inputs written"):
            flow.cases = written[about] = flows.write_inputs(about, prompts, flows._SETTINGS)
    all_up_to, per_step = flows.limits(flows._SETTINGS)
    while True:
        needed = _plan(flow, all_up_to, per_step)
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

    board = Board(flow.steps, per_step)
    flow.on_short = board.ask_for_more
    flow.on_start, flow.on_print = board.line_started, board.printed_below
    flow.running = "  This run…"
    runs = []
    for number in (1, 2):
        board.today_running()
        try:
            score = flow.evaluate({})
        except flows.FlowStopped as exc:
            if number == 1:
                raise _CouldNotStart(str(exc)) from None
            raise
        if score is None:
            raise flows.FlowStopped("The budget does not cover the check.")
        runs.append(score)
        board.today_ran(flows._added(runs[0], runs[1]) if len(runs) > 1 else score, done=number == 2)
        if number == 1 and flow.routed:
            board.note("Your current models are reached through OpenRouter for this check, as their own key is not set.")
    today = flows._added(runs[0], runs[1])
    changing = flow.steps
    flow.steps = [step for step in changing if flow.in_flow(step)]
    outside = [step for step in changing if step not in flow.steps]
    if not flow.steps:
        raise flows.FlowStopped("Your flow did not reach any step that has a change, so there is nothing to compare.")
    flow.label = label
    board.steps_are(flow.steps, every=flows.every_combination(flow.steps, all_up_to, per_step))
    outcome = flows.search(
        flow.steps, flow.evaluate, board, today,
        all_up_to=all_up_to, per_step=per_step, order=flows.ranking_order(run.get("ranking")),
    )
    board.close()
    return _results(run, parts, flow, outcome, outside)


def _letter(number: int) -> str:
    return chr(ord("A") + number) if number < 26 else f"S{number + 1}"


def _mark(step: Any, mix: dict[str, Any]) -> str:
    """What this mix uses for the step: old, NEW, or NEW 2 for a later suggestion."""
    pick = mix.get(step.id)
    if not pick:
        return "old"
    number = next((index for index, option in enumerate(step.options) if option["model"] == pick["model"]), 0)
    return "NEW" if not number else f"NEW {number + 1}"


def _marks(steps: list[Any], mix: dict[str, Any]) -> str:
    return "".join(f"{_mark(step, mix):<7}" for step in steps).rstrip()


def _steps_table(steps: list[Any], per_step: int) -> list[str]:
    width = max([24, *(len(step.name) for step in steps)]) + 2
    head = "Top recommendation" if per_step == 1 else f"Top {per_step} recommendations"
    lines = [f"  {'Step':<{width + 3}}{'Today':<20}{head}"]
    for number, step in enumerate(steps):
        new = ", ".join(_plain(option["model"]) for option in step.options[:per_step])
        lines.append(f"  {_letter(number):<3}{step.name:<{width}}{_plain(step.old_model):<20}{new}")
    return lines


def _count(number: int, one: str, many: str) -> str:
    return f"{number} {one if number == 1 else many}"


def _plan(flow: Any, all_up_to: int, per_step: int) -> float:
    """Show the steps and the test plan. Returns what the check is likely to cost."""
    from model_selector import callguard

    steps = flow.steps
    every = flows.every_combination(steps, all_up_to, per_step)
    arrow = "→" if console_supports_unicode() else "->"
    print_section("How the check will go")
    which = "top recommendation" if per_step == 1 else f"top {per_step} recommendations"
    print(f"\nThe {which} for each step {'is' if per_step == 1 else 'are'} shown below.\n", flush=True)
    print("\n".join(_steps_table(steps, per_step)), flush=True)
    print(f"\nThis is the test plan. Each run sends {_count(len(flow.cases), 'input', 'inputs')} through your flow {flows.RUNS} times.\n", flush=True)
    print("  Stage 1  Today's models, run twice", flush=True)
    print(f"           {arrow} this is the score to match or beat\n", flush=True)
    best = {step.id: step.options[0] for step in steps}
    today = 2 * flow.estimate({})
    if every:
        mixes = flows.combinations(steps, per_step)
        if len(mixes) == 1:
            print("  Stage 2  The new model, tested against today's model\n", flush=True)
        else:
            print(f"  Stage 2  The other {len(mixes)} combinations: every mix of old and new,", flush=True)
            print("           tested against today's models\n", flush=True)
            print(" " * 21 + "".join(f"{_letter(number):<7}" for number in range(len(steps))).rstrip(), flush=True)
            for number, mix in enumerate(mixes, start=2):
                print(f"             {number:<8}{_marks(steps, mix)}", flush=True)
            print("", flush=True)
        print("  Stage 3  The best ones, run once more", flush=True)
        print(f"           {arrow} to make sure it wasn't luck or an error\n", flush=True)
        finals = min(2, len(mixes))
        needed = today + sum(flow.estimate(mix) for mix in mixes) + finals * flow.estimate(best)
        runs = f"About {2 + len(mixes) + finals} runs"
        if any(len(step.options) > per_step for step in steps):
            runs += " (more if a step's second model is needed)"
    else:
        print(f"  Stage 2  All {len(steps)} new models together. If that is worse, one change", flush=True)
        print("           at a time, keeping only what does not lower the best score\n", flush=True)
        print("  Stage 3  The best one, run once more", flush=True)
        print(f"           {arrow} to make sure it wasn't luck or an error\n", flush=True)
        needed = today + 2 * flow.estimate(best)
        runs = "At least 4 runs, more if changes are tried one at a time"
    cap = callguard.spend_cap()
    budget = f" · your budget is ${cap:.2f}" if cap is not None else ""
    print(f"{runs} · likely about ${needed:.2f}{'' if every else ' or more'}{budget}", flush=True)
    return needed


def _plain(model: Any) -> str:
    from model_selector.report.render import plain_model_name

    return plain_model_name(str(model)) if model else "your model"


class Board:
    """The running list: what is done, what is running, and what is still to come.

    In a terminal it is redrawn where it is. When it cannot be (a log, or a window too small),
    each line is printed once, as it finishes.
    """

    def __init__(self, steps: list[Any], per_step: int) -> None:
        self.steps, self.per_step = steps, per_step
        self.every = True
        self.today: Any = None
        self.today_state = "waiting"
        self.rows: list[dict[str, Any]] = []  # Stage 2.
        self.again: list[dict[str, Any]] = []  # Stage 3.
        self.notes: list[str] = []
        self.started = False
        self.drawn = 0  # Lines of the last drawing that can still be gone back over.
        self.printed: set[str] = set()
        self.took: list[float] = []
        self.began: float | None = None
        self.running_stage = 1
        self.short = False  # The money ran out.

    def line_started(self) -> None:
        """A running line is about to be shown under the list."""
        if self.drawn:
            self.drawn += 1

    def printed_below(self) -> None:
        """Something else was printed, so the list is not gone back over."""
        self.drawn = 0

    # -- what the search says
    def today_running(self) -> None:
        self.today_state, self.running_stage = "running", 1
        self._draw()
        self.began = time.monotonic()

    def today_ran(self, score: Any, done: bool) -> None:
        self._timed()
        self.today, self.today_state = score, "done" if done else "running"
        if done:
            self._draw()

    def note(self, text: str) -> None:
        self.notes.append(text)

    def steps_are(self, steps: list[Any], every: bool) -> None:
        self.steps, self.every = steps, every

    def planned(self, mixes: list[dict[str, Any]]) -> None:
        self.rows = [{"key": flows.mix_key(mix), "mix": mix, "score": None, "state": "waiting"} for mix in mixes]

    def running(self, mix: dict[str, Any], stage: int) -> None:
        key = flows.mix_key(mix)
        rows = self.again if stage == 3 else self.rows
        row = next((item for item in rows if item["key"] == key), None)
        if row is None:
            row = {"key": key, "mix": mix, "score": None, "state": "waiting"}
            rows.append(row)
        row["state"], self.running_stage = "running", stage
        self._draw()
        self.began = time.monotonic()
        if any(mix[step.id]["model"] != step.options[0]["model"] for step in self.steps if step.id in mix):
            self.drawn = 0  # A later suggestion gets a test request first, which may print.

    def ran(self, mix: dict[str, Any], score: Any, stage: int) -> None:
        self._timed()
        rows = self.again if stage == 3 else self.rows
        row = next(item for item in rows if item["key"] == flows.mix_key(mix))
        row["score"], row["state"] = score, "done"

    def close(self) -> None:
        """The last drawing, with nothing left to wait for."""
        self.running_stage = 0
        for row in [*self.rows, *self.again]:
            if row["state"] in {"waiting", "running"}:
                row["state"] = "skipped"
        self._draw()

    def _timed(self) -> None:
        if self.began is not None:
            self.took.append(time.monotonic() - self.began)
            self.began = None

    # -- the drawing
    def _name(self, mix: dict[str, Any]) -> str:
        letters = [_letter(number) for number, step in enumerate(self.steps) if step.id in mix]
        reserve = any(
            mix[step.id]["model"] not in {option["model"] for option in step.options[: self.per_step]}
            for step in self.steps
            if step.id in mix
        )
        if len(letters) == len(self.steps) and len(letters) > 1:
            name = "All new"
        elif len(letters) == 1:
            name = f"Only {letters[0]}"
        else:
            name = ", ".join(letters[:-1]) + f" and {letters[-1]}"
        return name + (", reserve" if reserve else "")

    def _symbol(self, state: str) -> str:
        fancy = console_supports_unicode()
        return {"done": tick(), "running": "◐" if fancy else ">", "waiting": "·" if fancy else ".", "skipped": "-"}[state]

    def _line(self, state: str, number: str, name: str, marks: str, result: str, remark: str = "") -> str:
        width = max(21, 7 * len(self.steps))
        return f"  {self._symbol(state)}  {number:<3}{name:<24}{marks:<{width}}{result:<10}{remark}".rstrip()

    def _result(self, row: dict[str, Any]) -> str:
        if row["state"] == "running":
            return "running…"
        if row["state"] == "waiting":
            return "waiting"
        if row["state"] == "skipped":
            return "not run"
        score = row["score"]
        return f"{round(100 * score.good / score.total)}%" if score.total else "could not run"

    def _best(self) -> Any:
        """The row with the most correct answers, when it is at least as good as today."""
        done = [row for row in self.rows if row["score"] is not None and row["score"].total]
        top = max(done, key=lambda row: row["score"].good / row["score"].total, default=None)
        return top if top is not None and self.today is not None and flows.holds(top["score"], self.today) else None

    def _blocks(self) -> list[tuple[str, str]]:
        """Each line with the name it is remembered by, for printing once when it cannot be redrawn."""
        indent = 2 + 3 + 3 + 24
        width = max(21, 7 * len(self.steps))
        today = self.today
        result = "running…" if self.today_state == "running" else "waiting" if self.today_state == "waiting" else f"{round(100 * today.good / today.total)}%"
        lines = [
            ("title", "Checking your whole flow"),
            ("head1", " " * (indent + width) + "Final answers"),
            ("head2", " " * indent + "".join(f"{_letter(number):<7}" for number in range(len(self.steps))).ljust(width) + "judged good"),
            ("stage1", "  Stage 1"),
            ("today" if self.today_state == "done" else "", self._line(
                self.today_state, "1", "Today's models", "".join(f"{'old':<7}" for _ in self.steps), result,
                "score to match or beat" if self.today_state == "done" else "",
            )),
        ]
        if self.rows:
            best = self._best()
            lines.append(("stage2" if any(row["state"] != "waiting" for row in self.rows) else "", "  Stage 2"))
            for number, row in enumerate(self.rows, start=2):
                name = f"r2-{number}" if row["state"] in {"done", "skipped"} else ""
                remark = "best so far" if row is best else ""
                lines.append((name, self._line(row["state"], str(number), self._name(row["mix"]), _marks(self.steps, row["mix"]), self._result(row), remark)))
            lines.append(("stage3" if self.again or not self.running_stage else "", "  Stage 3"))
            if not self.again:
                state = "waiting" if self.running_stage else "skipped"
                remark = "waiting" if state == "waiting" else "not run" if self.short else "not needed"
                lines.append(("", self._line(state, "", "The best ones, run once more" if self.every else "The best one, run once more", "", remark)))
            for number, row in enumerate(self.again, start=1):
                name = f"r3-{number}-{row['score'].total if row['score'] else 0}" if row["state"] == "done" else ""
                lines.append((name, self._line(row["state"], "", f"{self._name(row['mix'])}, again", _marks(self.steps, row["mix"]), self._result(row))))
        lines += [(f"note{number}", f"  {text}") for number, text in enumerate(self.notes)]
        return lines

    def _status(self) -> str:
        from model_selector import callguard

        cap = callguard.spend_cap()
        money = f"${callguard.spent_usd():.2f} of ${cap:.2f} used" if cap is not None else f"${callguard.spent_usd():.2f} used"
        if not self.running_stage:
            return money
        if not self.took:
            return f"Time to finish shown after this run · {money}"
        left = sum(1 for row in self.rows if row["state"] in {"waiting", "running"})
        left += sum(1 for row in self.again if row["state"] == "running")
        if self.running_stage < 3:
            left += 2 if len(self.rows) != 1 else 1  # The runs once more at the end.
            if self.running_stage == 1:
                left += 2 if self.today is None else 1
        else:
            left += 0 if len(self.again) > 1 else 1
        minutes = max(1, round(left * sum(self.took) / len(self.took) / 60))
        return f"About {minutes} min to finish · {money}"

    def _draw(self) -> None:
        stream = sys.stdout
        blocks = self._blocks()
        lines = [line for _name, line in blocks]
        status = f"  {self._status()}"
        width, height = shutil.get_terminal_size((100, 24))
        try:
            redraw = bool(stream.isatty())
        except Exception:  # noqa: BLE001
            redraw = False
        fits = len(lines) + 4 < height and max(len(line) for line in [*lines, status]) < width
        if redraw and fits:
            if self.drawn:
                stream.write(f"\x1b[{self.drawn}F\x1b[J")  # Back to the top of the last drawing, and clear it.
            elif not self.started:
                print_section()
            else:
                print("", flush=True)
            print("\n".join([*lines, "", status]), flush=True)
            self.drawn = len(lines) + 2
        else:
            if not self.started:
                print_section()
            fresh = False
            for name, line in blocks:
                if name and name not in self.printed:
                    self.printed.add(name)
                    print(line, flush=True)
                    fresh = True
            running = next((line for _name, line in blocks if "running…" in line), "")
            if running:
                print(running, flush=True)
            if fresh or running:
                print(status, flush=True)
            self.drawn = 0
        self.started = True

    # -- the money
    def ask_for_more(self, needed: float) -> bool:
        """The budget does not cover the next run. Ask, rather than stop without saying."""
        from model_selector import callguard
        from model_selector.interactive import ask, pause_progress

        pause_progress()
        self.drawn = 0  # The question stays on screen; the list is drawn again below it.
        spent, cap = callguard.spent_usd(), callguard.spend_cap() or 0.0
        waiting = sum(1 for row in self.rows if row["state"] in {"waiting", "running"})
        least = max(spent + needed, cap) + 0.005
        print_section("Budget reached during the whole-flow check")
        print(f"\n  Spent so far     ${spent:.2f} of ${cap:.2f}", flush=True)
        if self.rows:
            done = len(self.rows) - waiting
            print(f"  Checked          {done} of {_count(len(self.rows), 'combination', 'combinations')}", flush=True)
        print(f"  To finish        at least ${needed * max(1, waiting):.2f} more\n", flush=True)
        mark = bullet()
        print(f"  {mark} Type a new total budget of at least ${least:.2f} to continue", flush=True)
        print(f"  {mark} Type 'n' to stop and keep only what was checked\n", flush=True)
        raw = ask("New budget: ", optional=True).strip().lstrip("$")
        try:
            value = float(raw)
        except ValueError:
            value = 0.0
        if not (spent + needed <= value < float("inf") and value > cap):
            self.short = True
            return False
        callguard.choose_cap(value)
        return True


def _names(step: Any, pick: dict[str, Any] | None) -> tuple[str, str]:
    old = _plain(step.old_model)
    return old, _plain(pick["model"]) if pick else old


def _share(score: Any) -> str:
    return f"{round(100 * score.good / score.total)}%" if score.total else "could not run"


def _headline(flow: Any, outcome: Any) -> list[str]:
    _all_up_to, per_step = flows.limits(flows._SETTINGS)
    models = "the top models" if per_step == 1 else f"the top {per_step} models"
    if not outcome.every:
        lines = ["Best combination tried"]
    elif outcome.skipped:
        lines = [f"Best of the combinations tried. {outcome.skipped} of {outcome.planned} were not, as the budget ran out."]
    else:
        total = outcome.planned + 1  # Today's own is one of them.
        reserve = any(
            mix[step.id]["model"] not in {option["model"] for option in step.options[:per_step]}
            for mix, _score in outcome.tried
            for step in flow.steps
            if step.id in mix
        )
        lines = [f"Best of all {total} combinations of today's and {models}" + (", with reserve models" if reserve else "")]
    if not outcome.chosen:
        if not outcome.tried:
            lines.append("The budget ran out before anything was checked.")
        elif outcome.unchecked or outcome.skipped:
            lines.append("None that was checked did as well as today's models.")
        else:
            lines.append("No combination did as well as today's models.")
    if outcome.unconfirmed:
        lines.append("The recommended changes were run once only: the budget ran out before they could be run again.")
    return lines


def result_lines(parts: list[Any], flow: Any, outcome: Any, outside: list[Any]) -> tuple[list[str], int]:
    """The results screen, and how many changes are left to offer."""
    from model_selector.current_models import is_retired

    steps = flow.steps
    changed = [step for step in steps if step.id in outcome.chosen]
    offered = len(changed) + len(outside)
    width = max(21, 7 * len(steps))
    lines = _headline(flow, outcome)
    lines += [""] + [f"  {_letter(number)}  {step.name}" for number, step in enumerate(steps)]
    lines += ["", " " * 32 + "".join(f"{_letter(number):<7}" for number in range(len(steps))).ljust(width) + "judged good"]
    rows = [("Recommended", outcome.chosen, outcome.mix)] if changed else []
    ranked = sorted(
        (item for item in outcome.tried if item[1].total and flows.mix_key(item[0]) != flows.mix_key(outcome.chosen)),
        key=flows.preference(["accuracy", "cost", "speed"]),
    )
    if ranked:
        # One lucky run does not outrank a mix that was run twice.
        twice = [item for item in ranked if item[1].total >= outcome.today.total]
        mix, score = (twice or ranked)[0]
        rows.append(("Next best" if changed else "Best with a new model", mix, score))
    rows.append(("Today's models", {}, outcome.today))
    for label, mix, score in rows:
        once = " (run once)" if mix and score.total and score.total < outcome.today.total else ""
        lines.append(f"  {label:<30}{_marks(steps, mix):<{width}}{_share(score)}{once}".rstrip())
    lines.append("")
    if changed:
        for number, step in enumerate(changed):
            old, new = _names(step, outcome.chosen[step.id])
            lines.append(f"  {'Change' if not number else '':<8}{step.name}: {old} → {new}")
            if flow.partly(step):
                lines.append("          One of this step's calls did not run in the flow.")
    kept: list[tuple[str, str, str, str]] = []
    for step in steps:
        if step.id in outcome.chosen:
            continue
        if step.id in outcome.untried:
            why = "Its new model could not be tried."
        elif step.id in outcome.unchecked:
            why = "Not checked on its own: the budget ran out."
        else:
            why = ""
        kept.append((step.name, _names(step, None)[0], why, step.old_model))
    known = {step.id for step in steps} | {step.id for step in outside}
    for step in [step for part in parts for step in part.changes.steps]:
        if step.step_id not in known:
            known.add(step.step_id)
            kept.append((step.name, _plain(step.old_model), step.reason, step.old_model))
    for number, (name, model, why, raw) in enumerate(kept):
        retired = " (retired: replace it)" if raw and is_retired(raw) else ""
        lines.append(f"  {'Keep' if not number else '':<8}{name} on {model}{retired}")
        if why:
            lines.append(f"          {why}")
    if changed:
        today, mix = outcome.today, outcome.mix
        lines += [
            "",
            f"{'After the recommended changes':<39}{'Today':<10}After",
            f"  {'Accuracy':<37}{_share(today):<10}{_share(mix)}",
            f"  {'Cost per 1,000 customer messages':<37}{f'${today.cost * 1000:.2f}':<10}${mix.cost * 1000:.2f}",
            f"  {'Median time to answer 1 message':<37}{f'{today.seconds:.1f} s':<10}{mix.seconds:.1f} s",
        ]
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
        "run_once": outcome.unconfirmed,
    }
    return True


def _test_costs(parts: list[Any]) -> float:
    """What the test requests for the changes have cost. Repositories share one list of them."""
    return sum({key: cost for part in parts for key, cost in part.changes._costs.items()}.values())
