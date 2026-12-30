"""Group model call sites into kinds of work, and review that list."""

from __future__ import annotations

import shutil
import textwrap
from pathlib import Path
from typing import Any

from model_selector.scanners.scan import CallSite, scan_repo
from model_selector.screens import CHOICE_PROMPT, print_next_steps


def agent_name(site: CallSite, repos: list[Path], cfg: dict[str, Any] | None = None) -> str:
    """Name the agent from config, then the repo, package, or module."""
    cfg = cfg or {}
    overrides = cfg.get("agents") if isinstance(cfg.get("agents"), dict) else {}
    repo = Path(site.repo) if site.repo else (repos[0] if repos else None)
    keys = []
    if repo is not None:
        keys.extend([str(repo), repo.name, repo.as_posix()])
    keys.append(site.file)
    module = Path(site.file).parts[0] if site.file else ""
    if module:
        keys.append(module)
    for key in keys:
        if key in overrides and str(overrides[key]).strip():
            return str(overrides[key]).strip()
    if len(repos) > 1 and repo is not None:
        return _title(repo.name)
    if module and module not in {Path(site.file).name, ""} and not module.endswith((".py", ".ts", ".js")):
        return _title(module)
    if repo is not None:
        return _title(repo.name)
    return "This agent"


def _title(name: str) -> str:
    text = name.replace("_", " ").replace("-", " ").strip()
    return text[:1].upper() + text[1:] if text else name


def site_key(site: CallSite | dict[str, Any]) -> str:
    if isinstance(site, dict):
        function = site.get("function") or site.get("enclosing") or ""
        return f"{site.get('file')}:{function}:{site.get('line')}"
    function = site.enclosing or site.function or ""
    return f"{site.file}:{function}:{site.line}"


def group_calls(
    sites: list[CallSite],
    repos: list[Path],
    cfg: dict[str, Any] | None = None,
    drafted: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Build groups. A drafted list from the reasoning model wins when it names the calls."""
    cfg = cfg or {}
    by_key = {site_key(site): site for site in sites}
    groups: list[dict[str, Any]] = []
    used: set[str] = set()
    for row in drafted or []:
        calls = []
        for item in row.get("calls") or row.get("call_sites") or []:
            key = site_key(item) if isinstance(item, dict) else str(item)
            site = by_key.get(key)
            if site is None:
                continue
            calls.append(_call_row(site, repos, cfg))
            used.add(key)
        if not calls:
            continue
        groups.extend(_split_group(str(row.get("name") or row.get("purpose") or "Model call"), calls))
    leftovers: dict[str, list[dict[str, Any]]] = {}
    for site in sites:
        key = site_key(site)
        if key in used:
            continue
        label = _kind_name(site)
        leftovers.setdefault(label, []).append(_call_row(site, repos, cfg))
    for label, calls in leftovers.items():
        groups.extend(_split_group(label, calls))
    return groups


_PURPOSES = {
    "classify_request": "Classify the request",
    "classify": "Classify the request",
    "is_allowed": "Check the request against policy",
    "rank_playbooks": "Rank the playbooks",
    "summarise_handover": "Summarise the handover",
    "write_handover": "Summarise the handover",
    "check_access_policy": "Check the request against policy",
    "diagnose_root_cause": "Diagnose the root cause",
    "diagnose": "Diagnose the root cause",
    "anchor_extraction": "Extract the person, app and goal",
    "extract_anchors": "Extract the person, app and goal",
    "extractAnchors": "Extract the person, app and goal",
}


def _split_group(name: str, calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_job: dict[str, list[dict[str, Any]]] = {}
    for call in calls:
        job = str(call.get("function") or name)
        by_job.setdefault(job, []).append(call)
    groups = []
    for job, job_calls in by_job.items():
        groups.append(_finish_group(_sentence_name(job, name), job_calls))
    return groups


def _sentence_name(function: str, fallback: str) -> str:
    if function in _PURPOSES:
        return _PURPOSES[function]
    text = (function or fallback).replace("_", " ").replace("-", " ").strip()
    if not text:
        return "Handle this model call"
    if " " not in text:
        return f"Handle {text.lower()}"
    return text[:1].upper() + text[1:]


def _call_row(site: CallSite, repos: list[Path], cfg: dict[str, Any]) -> dict[str, Any]:
    return {
        "file": site.file,
        "function": site.enclosing or site.function or "",
        "line": site.line,
        "repo": site.repo,
        "agent": agent_name(site, repos, cfg),
        "found": True,
    }


def _kind_name(site: CallSite) -> str:
    raw = site.enclosing or site.function or site.step or Path(site.file).stem
    return _sentence_name(str(raw), str(raw))


def _finish_group(name: str, calls: list[dict[str, Any]]) -> dict[str, Any]:
    agents = []
    for call in calls:
        agent = str(call.get("agent") or "")
        if agent and agent not in agents:
            agents.append(agent)
    return {
        "name": name,
        "calls": calls,
        "agents": agents,
        "shared": len(agents) > 1,
    }


def agent_suffix(agents: list[str], *, width: int, prefix: str) -> list[str]:
    """List every agent. Never shorten the list with '+ N more'."""
    if len(agents) <= 1:
        return [prefix]
    joined = ", ".join(agents)
    inline = f"{prefix} ({joined})"
    if len(inline) <= width:
        return [inline]
    lines = [f"{prefix} ({len(agents)} agents)"]
    wrapped = textwrap.wrap(joined, width=max(20, width - 5)) or [joined]
    lines.extend("     " + part for part in wrapped)
    return lines


def review_lines(groups: list[dict[str, Any]], *, call_count: int, agent_count: int, width: int | None = None) -> list[str]:
    width = width or shutil.get_terminal_size((80, 24)).columns
    multi = agent_count > 1
    from model_selector.screens import section_lines

    lines = section_lines("Question 6 of 8: Did I find all your model calls?") + [""]
    if multi:
        lines.append(f"I found {call_count} model calls across {agent_count} agents and grouped them into {len(groups)} kinds of work.")
    else:
        lines.append(f"I found {call_count} model calls and grouped them into {len(groups)} kinds of work.")
    lines.append("")
    numbered = list(enumerate(groups, start=1))
    if multi:
        shared = [(index, group) for index, group in numbered if group.get("shared")]
        unique = [(index, group) for index, group in numbered if not group.get("shared")]
        if shared:
            lines.append("Shared by several agents")
            for index, group in shared:
                lines.extend(agent_suffix(list(group.get("agents") or []), width=width, prefix=f"  {index}. {group.get('name')}"))
            lines.append("")
        if unique:
            lines.append("Unique to one agent")
            for index, group in unique:
                agents = list(group.get("agents") or [])
                prefix = f"  {index}. {group.get('name')}"
                if len(agents) == 1:
                    lines.append(f"{prefix} ({agents[0]})")
                else:
                    lines.extend(agent_suffix(agents, width=width, prefix=prefix))
            lines.append("")
    else:
        for index, group in numbered:
            lines.append(f"  {index}. {group.get('name')}")
        lines.append("")
    return lines


def review_groups(
    groups: list[dict[str, Any]],
    sites: list[CallSite],
    repos: list[Path],
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """Show the grouped list until the user accepts it or stops."""
    from model_selector.interactive import ask

    while True:
        agents = {call.get("agent") for group in groups for call in group.get("calls") or []}
        call_count = sum(len(group.get("calls") or []) for group in groups)
        for line in review_lines(groups, call_count=call_count, agent_count=len(agents)):
            print(line, flush=True)
        print_next_steps(
            [
                ("number", "see the exact code behind that group"),
                ("a", "add a model call I missed"),
                ("m", "move a call into a different group"),
                ("y", "accept this list"),
                ("n", "stop"),
            ]
        )
        answer = ask(CHOICE_PROMPT, optional=True).strip().lower()
        if answer in {"y", "yes"}:
            return groups
        if answer in {"n", "no"}:
            raise RuntimeError("Stopped. The model-call list was not approved.")
        if answer.isdigit() and 1 <= int(answer) <= len(groups):
            group = groups[int(answer) - 1]
            print(f"{group.get('name')}:", flush=True)
            for call in group.get("calls") or []:
                for line in _code_view(call, repos):
                    print(line, flush=True)
            continue
        if answer == "a":
            groups = _add_call(groups, sites, repos, cfg)
            continue
        if answer == "m":
            groups = _move_call(groups)
            continue
        print("Type a number, a, m, y, or n.", flush=True)


def _add_call(groups, sites, repos, cfg):
    from model_selector.interactive import ask

    raw = ask("File path, function name, or a plain description: ", optional=True).strip()
    if not raw:
        return groups
    found = _rescan(raw, repos)
    agents = _ask_agents(groups, repos)
    if found:
        for site in found:
            sites.append(site)
            for agent in agents:
                row = _call_row(site, repos, cfg)
                row["agent"] = agent
                groups = _slot(groups, row)
        noun = "model call" if len(found) == 1 else "model calls"
        print(f"Added {len(found)} {noun} from a local scan.", flush=True)
        return groups
    for agent in agents:
        row = {
            "file": "",
            "function": raw,
            "line": 0,
            "repo": "",
            "agent": agent,
            "found": False,
            "description": raw,
        }
        groups = _slot(groups, row)
    print("Added a call that is not found in code.", flush=True)
    return groups


def _code_view(call: dict[str, Any], repos: list[Path]) -> list[str]:
    if not call.get("found", True):
        return [f"  Added by you, not found in code: {call.get('description') or call.get('function')}"]
    file_name = str(call.get("file") or "")
    line_no = int(call.get("line") or 0)
    path = None
    repo = Path(str(call.get("repo") or "")) if call.get("repo") else None
    candidates = []
    if repo is not None:
        candidates.append(repo / file_name)
    for item in repos:
        candidates.append(item / file_name)
    for candidate in candidates:
        if candidate.exists():
            path = candidate
            break
    lines = [f"  {file_name}"]
    if path is None or line_no <= 0:
        return lines
    source = path.read_text(encoding="utf-8").splitlines()
    start = max(1, line_no - 5)
    end = min(len(source), line_no + 5)
    for number in range(start, end + 1):
        lines.append(f"  {number:>4} | {source[number - 1]}")
    return lines


def _ask_agents(groups: list[dict[str, Any]], repos: list[Path]) -> list[str]:
    from model_selector.interactive import ask

    names = []
    for group in groups:
        for agent in group.get("agents") or []:
            if agent not in names:
                names.append(agent)
    if not names:
        names = [_title(repo.name) for repo in repos] or ["This agent"]
    print("Which agent does this call belong to?", flush=True)
    for index, name in enumerate(names, start=1):
        print(f"  {index}. {name}", flush=True)
    print(f"  {len(names) + 1}. a new agent", flush=True)
    raw = ask("Type one or more numbers, separated by commas: ", optional=True).strip()
    chosen = []
    for part in raw.split(","):
        part = part.strip()
        if part.isdigit() and 1 <= int(part) <= len(names):
            chosen.append(names[int(part) - 1])
        elif part.isdigit() and int(part) == len(names) + 1:
            fresh = ask("New agent name: ", optional=True).strip()
            if fresh:
                chosen.append(fresh)
    if not chosen:
        raise RuntimeError("Choose at least one agent for the added call.")
    return chosen


def _rescan(raw: str, repos: list[Path]) -> list[CallSite]:
    found = []
    for repo in repos:
        path = Path(raw)
        target = path if path.is_absolute() else repo / raw
        if target.exists():
            scanned = scan_repo(repo)
            found.extend(site for site in scanned if site.file == target.relative_to(repo).as_posix() or site.file.endswith(raw))
            continue
        scanned = scan_repo(repo)
        found.extend(
            site
            for site in scanned
            if raw in {site.function, site.enclosing, site.file, Path(site.file).stem}
        )
    return found


def _slot(groups: list[dict[str, Any]], row: dict[str, Any]) -> list[dict[str, Any]]:
    label = str(row.get("function") or row.get("description") or "Model call")
    for group in groups:
        if str(group.get("name") or "").lower() == label.lower():
            group["calls"].append(row)
            return [_finish_group(str(item.get("name")), list(item.get("calls") or [])) for item in groups]
    groups.append(_finish_group(_title(label), [row]))
    return groups


def _move_call(groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from model_selector.interactive import ask

    wanted = ask("Which call should move? Type file:function:line: ", optional=True).strip()
    target = ask("Move it to which group number, or type a new group name: ", optional=True).strip()
    moving = None
    for group in groups:
        kept = []
        for call in group.get("calls") or []:
            if site_key(call) == wanted and moving is None:
                moving = call
            else:
                kept.append(call)
        group["calls"] = kept
    if moving is None:
        print("That call is not in the list.", flush=True)
        return [_finish_group(str(group.get("name")), list(group.get("calls") or [])) for group in groups if group.get("calls")]
    if target.isdigit() and 1 <= int(target) <= len(groups):
        groups[int(target) - 1]["calls"].append(moving)
    else:
        groups.append(_finish_group(target or "New group", [moving]))
    return [_finish_group(str(group.get("name")), list(group.get("calls") or [])) for group in groups if group.get("calls")]


def per_agent_overrides(cases: list[Any], results: list[dict[str, Any]], group_model: str) -> list[dict[str, str]]:
    """Name an agent override when a different model scores better on that agent's cases."""
    by_agent: dict[str, list[str]] = {}
    for case in cases:
        agent = str((getattr(case, "metadata", None) or {}).get("agent") or "")
        if agent:
            by_agent.setdefault(agent, []).append(case.id)
    overrides = []
    for agent, case_ids in by_agent.items():
        best_model = group_model
        best_score = -1.0
        for row in results:
            scores = [
                float(item.get("score") or 0.0)
                for item in row.get("outputs") or []
                if item.get("case_id") in case_ids and item.get("score") is not None
            ]
            if not scores:
                continue
            score = sum(scores) / len(scores)
            model = str(row.get("model") or "")
            if score > best_score + 1e-9:
                best_score = score
                best_model = model
        if best_model and best_model != group_model:
            overrides.append({"agent": agent, "model": best_model})
    return overrides
