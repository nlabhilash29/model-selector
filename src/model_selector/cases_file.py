"""Readable test-case file the user can edit between runs."""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import shutil
import subprocess  # nosec B404
import sys
from pathlib import Path
from typing import Any

from model_selector.models import EvalCase, TaskSpec


class TestCaseFileError(RuntimeError):
    """A test-case file could not be read. The message names the line."""


def write_test_cases(path: Path, tasks: list[TaskSpec], cases_by_task: dict[str, list]) -> None:
    written: list[str] = []
    lines = [
        "# Test cases",
        "",
        "Edit this file, then return to the run plan. Your edits are used when you run.",
        "",
    ]
    for task in tasks:
        lines.append(f"## {task.name or task.id}")
        lines.append("")
        for index, case in enumerate(cases_by_task.get(task.id) or [], start=1):
            lines.append(f"### Case {index}")
            lines.append(f"Step: {task.id}")
            lines.append(f"From: {_source_label(case)}")
            lines.append("Input:")
            lines.append(_block(case.input))
            lines.append("Expected:")
            lines.append(_block(case.expected))
            lines.append("")
            written.append(_fingerprint(task.id, _block(case.input), _block(case.expected)))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    from model_selector.privacy import restrict_file

    record = _record_path(path)
    record.write_text(json.dumps(sorted(set(written))), encoding="utf-8")
    restrict_file(record)


def _record_path(path: Path) -> Path:
    """Fingerprints of the cases as the tool wrote them, so a case changed by hand can be told apart."""
    return path.with_name(f".{path.stem}.written.json")


def _fingerprint(step_id: str, case_input: str, expected: str) -> str:
    # The file is read back line by line with the ends trimmed, so compare it the same way.
    parts = ["\n".join(str(text).splitlines()).strip() for text in (case_input, expected)]
    return hashlib.sha256(json.dumps([step_id, *parts]).encode("utf-8")).hexdigest()


def _written_fingerprints(path: Path) -> set[str] | None:
    try:
        return set(json.loads(_record_path(path).read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError):
        return None


def read_test_cases(path: Path, tasks: list[TaskSpec]) -> dict[str, list[EvalCase]]:
    if not path.exists():
        return {}
    by_name = {task.name: task.id for task in tasks}
    by_name.update({task.id: task.id for task in tasks})
    written = _written_fingerprints(path)
    found: dict[str, list[EvalCase]] = {task.id: [] for task in tasks}
    current_step = ""
    current: dict[str, str] = {}
    section = ""
    buf: list[str] = []
    case_line = 0
    lines = path.read_text(encoding="utf-8").splitlines()

    def flush_section() -> None:
        nonlocal buf, section
        if section:
            current[section] = "\n".join(buf).strip()
        buf = []

    def flush_case() -> None:
        flush_section()
        if not case_line:
            return
        if not current_step:
            raise TestCaseFileError(f"Line {case_line}: this case does not name a step.")
        if current_step not in found and current_step not in by_name.values():
            raise TestCaseFileError(f"Line {case_line}: I do not know the step {current_step}.")
        if not current.get("Input"):
            raise TestCaseFileError(f"Line {case_line}: this case is missing an input.")
        if "Expected" not in current or current.get("Expected") == "":
            raise TestCaseFileError(f"Line {case_line}: this case is missing an expected answer.")
        expected: Any = current.get("Expected") or ""
        if expected.startswith("{") or expected.startswith("["):
            try:
                expected = json.loads(expected)
            except json.JSONDecodeError as exc:
                raise TestCaseFileError(
                    f"Line {case_line}: the expected answer is not valid JSON."
                ) from exc
        incoming: Any = current.get("Input") or ""
        if incoming.startswith("{") or incoming.startswith("["):
            try:
                incoming = json.loads(incoming)
            except json.JSONDecodeError:
                pass
        step_id = by_name.get(current_step, current_step)
        source = _source_from_label(current.get("From") or "")
        if source == "synthetic" and written is not None:
            if _fingerprint(step_id, current.get("Input") or "", current.get("Expected") or "") not in written:
                source = "edited"  # Typed by a person, so it may hold real details.
        found.setdefault(step_id, []).append(
            EvalCase(
                id=f"{step_id}-edited-{len(found.get(step_id) or []) + 1}",
                task_id=step_id,
                input=incoming,
                expected=expected,
                source=source,
            )
        )

    for number, raw in enumerate(lines, start=1):
        if raw.startswith("## "):
            flush_case()
            current = {}
            section = ""
            case_line = 0
            title = raw[3:].strip()
            current_step = by_name.get(title, title)
            continue
        if raw.startswith("### Case"):
            flush_case()
            current = {}
            section = ""
            case_line = number
            continue
        if raw.startswith("Step: "):
            current_step = raw.split(":", 1)[1].strip() or current_step
            continue
        if raw.startswith("From: "):
            current["From"] = raw.split(":", 1)[1].strip()
            continue
        if raw.strip() in {"Input:", "Expected:"}:
            flush_section()
            section = raw.strip()[:-1]
            continue
        if section:
            buf.append(raw)
    flush_case()
    return {key: rows for key, rows in found.items() if rows}


def open_test_cases(path: Path) -> None:
    """Open the test-case file. If no opener works, print the path."""
    editor = (os.environ.get("VISUAL") or os.environ.get("EDITOR") or "").strip()
    commands: list[list[str]] = []
    if editor:
        parts = shlex.split(editor, posix=os.name != "nt")
        if parts:
            commands.append([*parts, str(path)])
    if sys.platform == "darwin":
        commands.append(["open", str(path)])
    elif os.name == "nt":
        commands.append([os.environ.get("COMSPEC") or "cmd.exe", "/c", "start", "", str(path)])
    else:
        commands.append(["xdg-open", str(path)])
    for command in commands:
        exe = command[0]
        resolved = exe if Path(exe).is_file() else shutil.which(exe)
        if not resolved:
            continue
        try:
            completed = subprocess.run(  # nosec B603
                [resolved, *command[1:]],
                check=False,
            )
        except OSError:
            continue
        if completed.returncode == 0:
            return
    print(f"Open this file to edit the test cases: {path}", flush=True)


def _source_label(case: EvalCase) -> str:
    source = str(case.source or "")
    if source in {"imported", "file", "real"}:
        return "your file"
    if source == "edited":
        return "edited"
    return "written for you"


def _source_from_label(label: str) -> str:
    if label == "your file":
        return "imported"
    if label in {"edited", ""}:
        return "edited"  # A case added by hand has no label.
    return "synthetic"


def _block(value: Any) -> str:
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, indent=2)
    return str(value if value is not None else "")
