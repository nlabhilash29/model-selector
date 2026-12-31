"""The changes for several repositories, one pull request each.

Every repository is planned on its own: only its own call sites, files, keys and tests are looked at,
so each pull request can be merged by itself. A test request that two repositories need is sent once.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from model_selector.repos import match_repo, repo_folders, repo_labels
from model_selector.safe_pr import SafeChanges, StepChange, _pretend, plan_tasks, read_rows

NOT_GIT = "This folder is not a git repository, so no pull request can be opened here."
NOT_FOUND = "The tool did not find the call for this step in your repositories."
UNCLEAR = "The tool could not tell which repository this step's code is in."


@dataclass
class RepoChanges:
    repo: Path
    label: str
    folder: str  # Where this repository's patch and pull request text are saved.
    changes: SafeChanges
    is_git: bool = True

    def without(self, step_ids: Iterable[str]) -> "RepoChanges":
        step_ids = set(step_ids)
        changes = self.changes.without(step_ids) if step_ids else self.changes
        return RepoChanges(self.repo, self.label, self.folder, changes, self.is_git)

    @property
    def ready(self) -> bool:
        return bool(self.changes.offered and self.changes.patch)


@dataclass
class AllChanges:
    repos: list[RepoChanges]
    unplaced: list[StepChange] = field(default_factory=list)  # Steps whose code is in none of the repositories.
    cost_usd: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        rows = [{"repo": str(part.repo), "label": part.label, "steps": [step.to_dict() for step in part.changes.steps]} for part in self.repos]
        return {"repos": rows, "unplaced": [step.to_dict() for step in self.unplaced]}


def prepare_all(run: dict[str, Any], repos: list[Path], *, decisions_path: Path | None = None, check: bool = True) -> AllChanges:
    from model_selector.netguard import network_forbidden

    repos = [Path(repo).expanduser().resolve() for repo in repos]
    tasks = read_rows(run, decisions_path)
    picks = [task["pick"] for task in tasks if (task.get("pick") or {}).get("model") and task["pick"].get("tier") != "code"]
    practice = bool(picks) and all(_pretend(pick) for pick in picks)
    offline = practice or network_forbidden()
    by_repo, homeless, unclear = _split(tasks, repos)
    labels, folders = repo_labels(repos), repo_folders(repos)
    outcomes: dict[str, Any] = {}  # Shared, so the same request is not sent for a second repository.
    costs: dict[str, float] = {}
    parts = []
    for repo in repos:
        is_git = (repo / ".git").exists()
        blocked = dict(unclear) if is_git else {str(task.get("task_id") or ""): NOT_GIT for task in by_repo[repo]}
        changes = SafeChanges(repo, by_repo[repo], offline=offline, practice=practice, blocked=blocked)
        changes._outcomes, changes._costs = outcomes, costs
        plan_tasks(changes, check=check)
        parts.append(RepoChanges(repo, labels[repo], folders[repo], changes, is_git))
    lost = SafeChanges(repos[0], homeless, offline=True, practice=practice, blocked={str(task.get("task_id") or ""): NOT_FOUND for task in homeless} | unclear)
    plan_tasks(lost, check=False)
    return AllChanges(parts, lost.steps, sum(costs.values()))


def _split(tasks: list[dict[str, Any]], repos: list[Path]) -> tuple[dict[Path, list[dict[str, Any]]], list[dict[str, Any]], dict[str, str]]:
    """Give each repository its own copy of a step, holding only the calls that are in it."""
    by_repo: dict[Path, list[dict[str, Any]]] = {repo: [] for repo in repos}
    homeless: list[dict[str, Any]] = []
    unclear: dict[str, str] = {}
    for task in _with_sites(tasks, repos):
        homes: dict[Path, list[dict[str, Any]]] = {}
        for site in (task.get("evidence") or {}).get("call_sites") or task.get("call_sites") or []:
            home, sure = _home(site, repos)
            if home is not None:
                homes.setdefault(home, []).append({**site, "repo": str(home)})
            elif not sure:
                unclear[str(task.get("task_id") or "")] = UNCLEAR
        if not homes:
            homeless.append(_copy(task, []))
        for home in repos:
            if home in homes:
                by_repo[home].append(_copy(task, homes[home]))
    return by_repo, homeless, unclear


def _copy(task: dict[str, Any], sites: list[dict[str, Any]]) -> dict[str, Any]:
    return {**task, "call_sites": sites, "evidence": {**(task.get("evidence") or {}), "call_sites": sites}}


def _home(site: dict[str, Any], repos: list[Path]) -> tuple[Path | None, bool]:
    """The repository a call is in. The second value is False when more than one could be meant."""
    stored = site.get("repo")
    if stored:
        return match_repo(stored, repos), False
    # A call listed in the config file has no repository, so look for its file.
    found = [repo for repo in repos if site.get("file") and (repo / str(site["file"])).is_file()]
    return (found[0], True) if len(found) == 1 else (None, not found)


def _with_sites(tasks: list[dict[str, Any]], repos: list[Path]) -> list[dict[str, Any]]:
    """Look for a step that has no recorded call by its name. Two equally good places are not a match."""
    missing = [task for task in tasks if not ((task.get("evidence") or {}).get("call_sites") or task.get("call_sites"))]
    if not missing:
        return tasks
    from model_selector.mapping import _sites_for_task
    from model_selector.scanners.scan import scan_repos

    used = {
        (str(site.get("repo") or ""), str(site.get("file")), int(site.get("line") or 0))
        for task in tasks
        for site in (task.get("evidence") or {}).get("call_sites") or task.get("call_sites") or []
    }
    free = [site for site in (item.to_dict() for item in scan_repos(repos)) if (str(site["repo"]), str(site["file"]), int(site["line"] or 0)) not in used]
    found = []
    for task in tasks:
        if any(task is item for item in missing):
            sites = _sites_for_task(str(task.get("task_id") or ""), free, {}, set())
            if len({site["repo"] for site in sites}) == 1:
                free = [site for site in free if site not in sites]
                task = _copy(task, sites)
        found.append(task)
    return found
