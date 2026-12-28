"""Run git and gh with argument lists, absolute executables, and no secrets on argv."""

from __future__ import annotations

import os
import re
import shutil
import subprocess  # nosec B404
from pathlib import Path

_SAFE_REF = re.compile(r"^[A-Za-z0-9._/-]+$")
_SAFE_PATH = re.compile(r"^[A-Za-z0-9._/+:-]+$")


class UnsafeCommand(RuntimeError):
    pass


def run_repo_tests(command: str, *, cwd: Path) -> int:
    """Run a repo test command as an argument list. No shell."""
    import shlex

    parts = shlex.split(command)
    if not parts or any(part in {";", "|", "&", ">", "<"} or part.startswith("-") and parts.index(part) == 0 for part in parts):
        raise UnsafeCommand("refusing an unsafe test command")
    exe = shutil.which(parts[0])
    if not exe:
        raise UnsafeCommand(f"{parts[0]} is not installed")
    completed = subprocess.run([exe, *parts[1:]], cwd=cwd, check=False)  # nosec B603
    return int(completed.returncode)


def git_executable() -> str:
    path = shutil.which("git")
    if not path:
        raise UnsafeCommand("git is not installed")
    return path


def gh_executable() -> str:
    path = shutil.which("gh")
    if not path:
        raise UnsafeCommand("gh is not installed")
    return path


def assert_safe_ref(name: str) -> str:
    if not name or name.startswith("-") or ".." in name or not _SAFE_REF.match(name):
        raise UnsafeCommand("refusing an unsafe git ref")
    return name


def assert_safe_relpath(name: str) -> str:
    # Git and patches use forward slashes. Windows call sites may use backslashes.
    normalized = str(name or "").replace("\\", "/")
    if (
        not normalized
        or normalized.startswith("-")
        or normalized.startswith("/")
        or ".." in Path(normalized).parts
        or ":" in normalized.split("/", 1)[0]
    ):
        raise UnsafeCommand("refusing an unsafe path argument")
    if not _SAFE_PATH.match(normalized):
        raise UnsafeCommand("refusing an unsafe path argument")
    return normalized


def run_git(args: list[str], *, cwd: Path, check: bool = False) -> subprocess.CompletedProcess[str]:
    if not args or args[0].startswith("-"):
        raise UnsafeCommand("git subcommand is required")
    cmd = [git_executable(), *args]
    return subprocess.run(  # nosec B603
        cmd,
        cwd=cwd,
        check=check,
        capture_output=True,
        text=True,
        env=_clean_env(),
    )


def run_gh(args: list[str], *, cwd: Path) -> subprocess.CompletedProcess[str]:
    cmd = [gh_executable(), *args]
    return subprocess.run(  # nosec B603
        cmd,
        cwd=cwd,
        check=False,
        capture_output=True,
        text=True,
        env=_clean_env(),
    )


def _clean_env() -> dict[str, str]:
    env = os.environ.copy()
    # Keep auth tokens in the environment for gh, never on argv.
    env.pop("GIT_TRACE", None)
    env.pop("GIT_CURL_VERBOSE", None)
    return env
