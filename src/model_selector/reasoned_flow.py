"""Draft an ordered step flow from scanned call sites.

Offline runs use a local mock reasoner. A live run can send scrubbed code
only after the flow-send gate. The developer then approves or edits flow.yaml
before testing starts.
"""

from __future__ import annotations

import json
import re
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Any

import yaml

from model_selector.interactive import progress_work
from model_selector.pii import scrub
from model_selector.privacy import restrict_file, safe_write_text
from model_selector.scanners.scan import CallSite
from model_selector.screens import chosen
from model_selector.secrets import redact_text

_SKIP_NAMES = {".env", ".env.local", "id_rsa", "id_ed25519"}
_SKIP_SUFFIXES = {".pem", ".key", ".p12", ".pfx", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".pdf", ".zip", ".gz", ".woff", ".exe", ".dll", ".so"}
_ROUTE = re.compile(r"""['"](/[A-Za-z0-9_./{}-]+)['"]""")
_QUEUE = re.compile(r"""(?:queue|topic|routing_key)\s*[=:]\s*['"]([^'"]+)['"]""", re.I)
_CALL = re.compile(r"""\b([A-Za-z_][A-Za-z0-9_]*)\s*\(""")


_RETRY_REPLY_TOKENS = 12000

def _planning_max_usd(model: str, provider: str, code: str, n_files: int) -> float:
    """Everything this approval leads to: reading the code (and one retry), suggesting models, writing test cases."""
    from model_selector.callguard import estimate_call_usd

    reading = 2 * estimate_call_usd(model, provider, code, 4000)
    suggesting = estimate_call_usd(model, provider, "x" * 12000, 8000)
    cases = max(1, n_files) * estimate_call_usd(model, provider, "x" * 2000, 1500)
    return round(reading + suggesting + cases, 4)


def reasoned_flow_enabled(cfg: dict[str, Any], repo_count: int, flag: bool | None = None) -> bool:
    """On by default. Off means the developer will supply explicit YAML steps."""
    del repo_count
    if flag is False:
        return False
    if flag is True:
        return True
    if "reasoned_flow" in cfg and cfg.get("reasoned_flow") is False:
        return False
    return True


YAML_ONLY = (
    "Reasoned flow is off. This run uses only the YAML steps you wrote in the design doc. "
    "No YAML steps were found, so no plan was written. Add YAML task blocks, or leave reasoned flow on."
)


def draft_design_flow(
    design_text: str,
    *,
    cfg: dict[str, Any],
    offline: bool,
    out_dir: Path,
    sites: list[CallSite] | None = None,
    repos: list[Path] | None = None,
    structured: bool = False,
) -> dict[str, Any] | None:
    """Draft a flow from a design doc. A live run stops if the reasoner cannot draft one."""
    if offline:
        print(
            "Offline test output. This is not a real plan. The design doc was not sent.",
            flush=True,
        )
        return None
    from model_selector.reasoner import ensure_reasoning_model, resolve_reasoning

    ensure_reasoning_model(cfg, offline=False, config_path=cfg.get("_config_path"))
    resolved = resolve_reasoning(cfg)
    cleaned = redact_text(scrub(design_text or ""))
    limit = int(cfg.get("flow_max_chars") or 24000)
    cleaned = cleaned[:limit]
    manifest = {
        "files": [{"file": "design doc", "chars": len(cleaned), "lines": cleaned.count("\n") + 1}],
        "chars": len(cleaned),
        "skipped": [],
    }
    _write_manifest(out_dir, manifest, name="design-send.json")
    from model_selector.gates import require

    require(
        "flow-send",
        {
            "model": resolved["model"],
            "host": resolved["provider"],
            "purpose": "reasoning",
            "design_doc": True,
            "code": bool(sites),
            "chars": len(cleaned),
            "lines": cleaned.count("\n") + 1,
            "repos": [str(path) for path in (repos or [])],
            "files": [{"file": "design doc"}],
            "path": "the design doc",
            "skipped": [],
        },
    )
    from model_selector.callguard import record_approval

    record_approval("design-send", {"model": resolved["model"], "host": resolved["provider"]})
    cfg["_out_dir"] = str(out_dir)
    drafted = _live_design_draft(cleaned, cfg, sites or [])
    if not drafted:
        raise RuntimeError("The reasoning model did not return a flow. No plan was written.")
    if structured:
        drafted["honoured_structured_tasks"] = True
    if sites:
        code_ids = [site.step or Path(site.file).stem for site in sites]
        drafted["mismatches"] = _reconcile(drafted, code_ids, cleaned)
    drafted["source"] = "reasoner"
    _write_flow(Path(out_dir) / "flow.yaml", drafted)
    return drafted


def draft_flow(
    sites: list[CallSite],
    repos: list[Path],
    *,
    cfg: dict[str, Any],
    offline: bool,
    design_text: str | None = None,
    out_dir: Path,
    approve_send: bool = False,
) -> dict[str, Any]:
    """Build a draft flow. Live code is sent only after approval."""
    context_chars = int(cfg.get("flow_context_chars") or 1200)
    max_chars = int(cfg.get("flow_max_chars") or 24000)
    send_code = bool(cfg.get("send_code", True))
    packets, manifest = _packets(sites, repos, cfg, context_chars, max_chars, send_code)
    _write_manifest(out_dir, manifest)
    source = "mock-reasoner"
    if not offline and send_code and packets:
        from model_selector.reasoner import ensure_reasoning_model

        ensure_reasoning_model(cfg, offline=False, config_path=cfg.get("_config_path"))
        summary = _send_summary(manifest, cfg)
        from model_selector.gates import require

        require("flow-send", summary)
        cfg["_out_dir"] = str(out_dir)
        from model_selector.interactive import progress_work
        from model_selector.reasoner import resolve_reasoning

        model = str(resolve_reasoning(cfg).get("model") or "the reasoning model")
        short = model.split("/")[-1]
        from model_selector.screens import tick

        with progress_work(
            "Working out your agent's steps…",
            done_text=f"{tick()} Found your agent's steps",
            hint=f"Using {short}. Next: you'll check the list of steps I found.",
        ):
            drafted = _live_draft(packets, cfg, design_text)
        if not drafted:
            raise RuntimeError("The reasoning model did not return a flow. No plan was written.")
        source = "reasoner"
    elif not offline:
        raise RuntimeError(
            "A live Audit needs to send scrubbed code to the reasoning model. "
            "Code sending is off, so no plan was written."
        )
    else:
        drafted = _mock_draft(sites, repos, design_text)
        print(
            "Offline test output. This is not a real plan. No code left this machine.",
            flush=True,
        )
    drafted["source"] = source
    drafted["send_manifest"] = manifest
    from model_selector.call_groups import group_calls

    drafted["groups"] = group_calls(sites, repos, cfg, drafted.get("groups") if isinstance(drafted.get("groups"), list) else None)
    _write_flow(out_dir / "flow.yaml", drafted)
    return drafted


def _flow_label(step_id: str) -> str:
    text = step_id.replace("_", " ").replace("-", " ").strip()
    parts = text.split()
    if parts and parts[0].lower() == "step" and len(parts) > 1 and parts[1].isdigit():
        text = " ".join(parts[2:])
    return text[:1].upper() + text[1:] if text else step_id


def approve_flow(
    out_dir: Path,
    *,
    interactive_ok: bool = True,
    previous: list[str] | None = None,
    sites: list[CallSite] | None = None,
    repos: list[Path] | None = None,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Require the developer to approve flow.yaml. An edited file is re-read."""
    path = Path(out_dir) / "flow.yaml"
    if not path.exists():
        raise RuntimeError("flow.yaml is missing. Draft the flow before approving it.")
    from model_selector.gates import require

    flow = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    current_ids = [str(step.get("id") or "") for step in flow.get("steps") or []]
    from model_selector.call_groups import group_calls, review_groups
    from model_selector.gates import current
    from model_selector.interactive import stdin_is_interactive

    same = previous is not None and previous == current_ids
    # A list accepted before is still shown, so it can be checked or changed. With no one to ask, it stands.
    if same and not (interactive_ok and stdin_is_interactive() and "flow" not in current().flags and (flow.get("groups") or sites)):
        flow["approved"] = True
        _write_flow(path, flow)
        return flow

    groups = flow.get("groups") if isinstance(flow.get("groups"), list) else None
    if not groups:
        groups = group_calls(sites or [], repos or [], cfg or {}, None)
        flow["groups"] = groups
    summary = {
        "steps": [
            {
                "id": step.get("id"),
                "name": _flow_label(str(step.get("id") or "")),
                "purpose": step.get("purpose") or step.get("task_type") or "No description.",
            }
            for step in flow.get("steps") or []
        ],
        "groups": groups,
        "file": str(path),
    }
    state = current()
    announced = False
    if interactive_ok and stdin_is_interactive() and "flow" not in state.flags and groups:
        note = "These are the same steps you accepted last time." if same else ""
        groups = review_groups(groups, list(sites or []), list(repos or []), cfg or {}, note=note)
        flow["groups"] = groups
        _write_flow(path, flow)
        state.flags.add("flow")
        summary["_reviewed"] = True
        # Answer 'y' at once; saving the approval comes after.
        chosen(f"List accepted: {len(groups)} {'kind' if len(groups) == 1 else 'kinds'} of work")
        announced = True
    with progress_work("Saving your list…") if announced else nullcontext():
        require("flow", summary)
        # Re-read in case the developer edited the file before approving.
        flow = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        flow["approved"] = True
        _write_flow(path, flow)
        ids = [str(step.get("id") or "") for step in flow.get("steps") or []]
        (Path(out_dir) / "saved-flow-ids.json").write_text(json.dumps(ids), encoding="utf-8")
    if announced:
        flow["announced"] = True
    return flow


def tasks_from_flow(flow: dict[str, Any], fallback_tasks: list[Any]) -> list[Any]:
    """Reorder and regroup fallback tasks to match the approved flow."""
    from model_selector.models import TaskSpec

    by_id = {task.id: task for task in fallback_tasks}
    ordered = []
    used = set()
    for step in flow.get("steps") or []:
        step_id = str(step.get("id") or "")
        members = [str(item) for item in (step.get("from_steps") or [step_id])]
        base = None
        sites = []
        for member in members:
            task = by_id.get(member)
            if task is None:
                continue
            used.add(member)
            if base is None:
                base = task
            sites.extend(task.call_sites or [])
        if base is None:
            continue
        task = TaskSpec.from_dict(base.to_dict()) if hasattr(base, "to_dict") else base
        task.id = step_id or base.id
        task.name = str(step.get("purpose") or task.name)
        task.description = str(step.get("purpose") or task.description)
        task.call_sites = sites or list(base.call_sites or [])
        ordered.append(task)
    for task in fallback_tasks:
        if task.id not in used:
            ordered.append(task)
    return ordered or list(fallback_tasks)


def _mock_draft(sites: list[CallSite], repos: list[Path], design_text: str | None) -> dict[str, Any]:
    steps = []
    seen = set()
    for site in sites:
        step_id = site.step or Path(site.file).stem
        if step_id in seen:
            for step in steps:
                if step["id"] == step_id:
                    step["call_sites"].append(_site_ref(site))
            continue
        seen.add(step_id)
        steps.append(
            {
                "id": step_id,
                "purpose": f"Handle the {step_id} model call.",
                "repo": site.repo,
                "from_steps": [step_id],
                "call_sites": [_site_ref(site)],
                "confidence": 0.6,
            }
        )
    links = _static_links(sites, steps)
    for index, step in enumerate(steps):
        feeds = [link["to"] for link in links if link["from"] == step["id"]]
        step["feeds"] = feeds
        if index + 1 < len(steps) and not feeds:
            step["feeds"] = []
    mismatches = _mismatches(design_text, [step["id"] for step in steps])
    return {"steps": steps, "links": links, "mismatches": mismatches}


def _static_links(sites: list[CallSite], steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    tokens: dict[str, set[str]] = {}
    for site in sites:
        step_id = site.step or Path(site.file).stem
        blob = " ".join(filter(None, [site.snippet, site.prompt, site.function, site.enclosing]))
        found = set(_ROUTE.findall(blob)) | set(_QUEUE.findall(blob))
        tokens.setdefault(step_id, set()).update(found)
    links = []
    ids = [step["id"] for step in steps]
    for left in ids:
        for right in ids:
            if left == right:
                continue
            shared = tokens.get(left, set()) & tokens.get(right, set())
            if shared and ids.index(left) < ids.index(right):
                links.append({"from": left, "to": right, "via": sorted(shared)[0], "confidence": 0.7})
    return links


def _mismatches(design_text: str | None, step_ids: list[str]) -> list[dict[str, str]]:
    if not design_text:
        return []
    found = []
    lowered = design_text.lower()
    for step_id in step_ids:
        token = step_id.replace("_", "-")
        if token not in lowered and step_id not in lowered:
            found.append({"kind": "in code but not in doc", "step": step_id})
    return found


def _packets(sites, repos, cfg, context_chars, max_chars, send_code):
    packets = []
    manifest = {"files": [], "chars": 0, "skipped": []}
    if not send_code:
        return packets, manifest
    budget = max_chars
    exclude = [str(item) for item in (cfg.get("flow_exclude") or [])]
    for site in sites:
        repo = Path(site.repo) if site.repo else (repos[0] if repos else None)
        if repo is None:
            continue
        path = repo / site.file
        if _blocked(path, repo, exclude):
            manifest["skipped"].append({"repo": str(repo), "file": site.file, "reason": "excluded"})
            continue
        window = _window(path, site.line, context_chars)
        cleaned = redact_text(scrub(window))
        if len(cleaned) > budget:
            cleaned = cleaned[:budget]
        if not cleaned:
            continue
        packets.append(
            {
                "repo": str(repo),
                "file": site.file,
                "line": site.line,
                "function": site.enclosing or site.function,
                "prompt": redact_text(scrub(site.prompt or "")),
                "window": cleaned,
                "calls": sorted(set(_CALL.findall(window)))[:20],
            }
        )
        manifest["files"].append({"repo": str(repo), "file": site.file, "chars": len(cleaned), "lines": cleaned.count("\n") + 1})
        manifest["chars"] += len(cleaned)
        budget -= len(cleaned)
        if budget <= 0:
            break
    return packets, manifest


def _blocked(path: Path, repo: Path, exclude: list[str]) -> bool:
    name = path.name
    if name in _SKIP_NAMES or name.startswith(".env") or path.suffix.lower() in _SKIP_SUFFIXES:
        return True
    rel = path.relative_to(repo).as_posix() if path.is_relative_to(repo) else path.name
    if any(rel == item or rel.startswith(item.rstrip("/") + "/") for item in exclude):
        return True
    gitignore = repo / ".gitignore"
    if gitignore.exists():
        patterns = [line.strip() for line in gitignore.read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("#")]
        if any(rel == pattern or rel.endswith("/" + pattern) or Path(rel).match(pattern) for pattern in patterns):
            return True
    try:
        raw = path.read_bytes()[:2048]
    except OSError:
        return True
    return b"\0" in raw


def _window(path: Path, line: int, limit: int) -> str:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return ""
    start = max(0, line - 8)
    end = min(len(lines), line + 8)
    text = "\n".join(lines[start:end])
    return text[:limit]


def _send_summary(manifest: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    from model_selector.reasoner import resolve_reasoning

    resolved = resolve_reasoning(cfg)
    from model_selector.callguard import estimate_call_usd

    files = manifest.get("files") or []
    path = ""
    if files and isinstance(files[0], dict):
        path = str(files[0].get("repo") or files[0].get("file") or "")
    grouped: dict[str, dict[str, Any]] = {}
    for item in files:
        if not isinstance(item, dict):
            continue
        repo = str(item.get("repo") or path or "this project")
        row = grouped.setdefault(repo, {"path": repo, "files": 0, "chars": 0})
        row["files"] += 1
        row["chars"] += int(item.get("chars") or 0)
    repos = []
    for row in grouped.values():
        chars = int(row["chars"])
        repos.append({"path": row["path"], "files": row["files"], "kb": max(1, round(chars / 1024)) if chars else 0})
    prompt_guess = "x" * int(manifest.get("chars") or 0)
    cost = estimate_call_usd(resolved["model"], resolved["provider"], prompt_guess, 4000)
    return {
        "model": resolved["model"],
        "host": resolved["provider"],
        "files": files,
        "chars": manifest.get("chars") or 0,
        "skipped": manifest.get("skipped") or [],
        "path": path or "this project",
        "repos": repos,
        "estimated_cost_usd": cost,
        "max_cost_usd": _planning_max_usd(resolved["model"], resolved["provider"], prompt_guess, len(files or [])),
    }


def _live_draft(
    packets: list[dict[str, Any]],
    cfg: dict[str, Any],
    design_text: str | None,
    out_dir: Path | None = None,
) -> dict[str, Any] | None:
    from model_selector.models import Candidate, TaskSpec
    from model_selector.providers.registry import RouterProvider

    from model_selector.reasoner import log_reasoning_call, planning_effort, resolve_reasoning

    resolved = resolve_reasoning(cfg)
    model = resolved["model"]
    provider = resolved["provider"]
    if not model or not provider:
        raise RuntimeError("A reasoning model is required. No plan was written.")
    prompt = (
        "Draft the agent flow as JSON with keys steps, links, mismatches. "
        "Each step has id, purpose, task_type, repo, from_steps, feeds, confidence. "
        "Each link has from, to, confidence. Use only the supplied call sites. "
        "Also return groups: each group is one kind of work, with name and calls as file, function, line, and agent. "
        "Name each group with a verb phrase that says the job, such as Classify the request. "
        "Mark a group shared when several agents use it.\n"
        + json.dumps({"call_sites": packets, "design": (design_text or "")[:4000]})
    )
    # 512 tokens cuts off a flow of 7 to 20 call sites. 4000 leaves room for steps and links.
    candidate = Candidate(
        id="reasoner", tier="frontier", model=model, provider=provider, max_tokens=4000, reasoning_effort=planning_effort(provider, model)
    )
    task = TaskSpec(id="flow", name="flow", task_type="extraction")
    last = "The reasoning model did not return a flow."
    raw_reply = ""
    for _attempt in range(2):
        try:
            from model_selector.callguard import call_purpose

            with call_purpose("flow drafting"):
                output = RouterProvider().complete(candidate, task, {"prompt": "flow"}, prompt)
        except Exception as exc:  # noqa: BLE001
            last = str(exc) or last
            log_reasoning_call(cfg, purpose="flow drafting", model=model, provider=provider, cost_usd=0.0, ok=False)
            continue
        log_reasoning_call(
            cfg,
            purpose="flow drafting",
            model=model,
            provider=provider,
            cost_usd=float(getattr(output, "cost_usd", 0.0) or 0.0),
            ok=not getattr(output, "error", None),
        )
        if getattr(output, "error", None):
            last = str(output.error)
            if "took longer than" in last:
                break  # Sending it again could pay twice.
            continue
        raw_reply = str(getattr(output, "text", "") or "")
        parsed = _flow_from_reply(output)
        if parsed is not None:
            return parsed
        last = "The reasoning model returned output that could not be parsed."
        # Models that think before answering can use up the limit and cut the reply off.
        candidate = replace(candidate, max_tokens=_RETRY_REPLY_TOKENS, reasoning_effort=planning_effort(provider, model, retry=True))
    _stop_unparsed_flow(last, raw_reply, cfg, out_dir)


def _site_ref(site: CallSite) -> dict[str, Any]:
    return {"repo": site.repo, "file": site.file, "line": site.line, "function": site.enclosing or site.function}


def _write_flow(path: Path, flow: dict[str, Any]) -> None:
    safe_write_text(path, yaml.safe_dump(flow, sort_keys=False), scrubbed=False)
    restrict_file(path)


def _live_design_draft(
    design_text: str,
    cfg: dict[str, Any],
    sites: list[CallSite],
    out_dir: Path | None = None,
) -> dict[str, Any] | None:
    from model_selector.models import Candidate, TaskSpec
    from model_selector.providers.registry import RouterProvider

    from model_selector.reasoner import log_reasoning_call, planning_effort, resolve_reasoning

    resolved = resolve_reasoning(cfg)
    model = resolved["model"]
    provider = resolved["provider"]
    if not model or not provider:
        raise RuntimeError("A reasoning model is required. No plan was written.")
    purpose = "design-doc reconcile" if sites else "flow drafting"
    prompt = (
        "Draft the agent flow as JSON with keys steps, links, mismatches. "
        "Each step has id, purpose, task_type, feeds, confidence, and examples [{input, expected}]. "
        "Each link has from, to, confidence. Reconcile the design doc with any call sites.\n"
        + json.dumps({"design": design_text, "call_sites": [_site_ref(site) for site in sites]})
    )
    # Same ceiling as the code-flow draft, so a reconciled design flow is not cut off.
    candidate = Candidate(
        id="reasoner", tier="frontier", model=model, provider=provider, max_tokens=4000, reasoning_effort=planning_effort(provider, model)
    )
    task = TaskSpec(id="flow", name="flow", task_type="extraction")
    last = "The reasoning model did not return a flow."
    raw_reply = ""
    for _attempt in range(2):
        try:
            from model_selector.callguard import call_purpose

            with call_purpose(purpose):
                output = RouterProvider().complete(candidate, task, {"prompt": "flow"}, prompt)
        except Exception as exc:  # noqa: BLE001
            last = str(exc) or last
            log_reasoning_call(cfg, purpose=purpose, model=model, provider=provider, cost_usd=0.0, ok=False)
            continue
        log_reasoning_call(
            cfg,
            purpose=purpose,
            model=model,
            provider=provider,
            cost_usd=float(getattr(output, "cost_usd", 0.0) or 0.0),
            ok=not getattr(output, "error", None),
        )
        if getattr(output, "error", None):
            last = str(output.error)
            if "took longer than" in last:
                break  # Sending it again could pay twice.
            continue
        raw_reply = str(getattr(output, "text", "") or "")
        parsed = _flow_from_reply(output)
        if parsed is not None:
            return parsed
        last = "The reasoning model returned output that could not be parsed."
        # Models that think before answering can use up the limit and cut the reply off.
        candidate = replace(candidate, max_tokens=_RETRY_REPLY_TOKENS, reasoning_effort=planning_effort(provider, model, retry=True))
    _stop_unparsed_flow(last, raw_reply, cfg, out_dir)


def _flow_from_reply(output: Any) -> dict[str, Any] | None:
    from model_selector.reasoner import parse_reasoning_json

    parsed = output.parsed if isinstance(getattr(output, "parsed", None), dict) else None
    if not (isinstance(parsed, dict) and parsed.get("steps")):
        parsed = parse_reasoning_json(str(getattr(output, "text", "") or ""))
    if isinstance(parsed, dict) and parsed.get("steps"):
        return parsed
    return None


def _stop_unparsed_flow(last: str, raw_reply: str, cfg: dict[str, Any], out_dir: Path | None) -> None:
    folder = out_dir or cfg.get("_out_dir")
    saved = ""
    if raw_reply and folder:
        path = Path(folder) / "flow-reply.txt"
        safe_write_text(path, redact_text(raw_reply), scrubbed=False)
        saved = str(path)
    if "could not be parsed" in last and saved:
        raise RuntimeError(
            "The reasoning model replied in a form this tool could not read.\n"
            f"Nothing was charged beyond that model call. The reply was saved to {saved}.\n"
            "Try again, or pick a different reasoning model."
        )
    raise RuntimeError(f"{last} No plan was written.")


def mock_design_flow(design_text: str, tasks: list[Any]) -> dict[str, Any]:
    """Local stand-in used by tests. It keeps parsed steps and copies examples from the doc."""
    steps = []
    for index, task in enumerate(tasks):
        nxt = tasks[index + 1].id if index + 1 < len(tasks) else None
        steps.append(
            {
                "id": task.id,
                "purpose": task.description or task.name or task.id,
                "from_steps": [task.id],
                "feeds": [nxt] if nxt else [],
                "examples": list(task.examples or []),
                "confidence": 0.6,
            }
        )
    links = []
    for index in range(len(tasks) - 1):
        links.append({"from": tasks[index].id, "to": tasks[index + 1].id, "confidence": 0.5})
    return {"steps": steps, "links": links, "mismatches": [], "source": "mock-reasoner"}


def _reconcile(flow: dict[str, Any], code_ids: list[str], design_text: str) -> list[dict[str, str]]:
    doc_ids = [str(step.get("id") or "") for step in flow.get("steps") or []]
    mismatches = []
    for step_id in doc_ids:
        if step_id and step_id not in code_ids and step_id.replace("-", "_") not in code_ids:
            mismatches.append({"kind": "in doc but not in code", "step": step_id})
    lowered = design_text.lower()
    for step_id in code_ids:
        if step_id and step_id not in doc_ids and step_id.replace("_", "-") not in lowered and step_id not in lowered:
            mismatches.append({"kind": "in code but not in doc", "step": step_id})
    return mismatches


def _write_manifest(out_dir: Path, manifest: dict[str, Any], name: str = "flow-send.json") -> None:
    path = Path(out_dir) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    # Log what would be sent, without file content.
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    restrict_file(path)
