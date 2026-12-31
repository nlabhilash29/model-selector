"""Human approval gates. There is no blanket yes."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import yaml

from model_selector.limits import MAX_YAML_BYTES, LimitExceeded, read_text_limited
from model_selector.privacy import restrict_file, safe_error
from model_selector.secrets import redact_mapping

# Ordered developer gates. calibration and plan run before any model call.
# logs is data-access. spend is the hard cap. round is the between-rounds pick.
# pr is the final reviewable pull request. Nothing auto-merges.
GATES = ("calibration", "logs", "design-send", "flow-send", "flow", "plan", "send", "spend", "judge", "lookup", "round", "write", "pr", "watch")
APPROVAL_MAX_AGE = timedelta(hours=24)


class ApprovalRequired(RuntimeError):
    pass


class DryRunComplete(RuntimeError):
    def __init__(self, summaries: list[dict[str, Any]]) -> None:
        super().__init__("dry-run: no action taken")
        self.summaries = summaries


@dataclass
class ApprovalState:
    flags: set[str] = field(default_factory=set)
    approvals_file: Path | None = None
    approver: str = "unknown"
    dry_run: bool = False
    audit_path: Path = field(default_factory=lambda: Path(".model-selector") / "approvals.jsonl")
    summaries: list[dict[str, Any]] = field(default_factory=list)
    plan_sha256: str | None = None

    def approved_in_file(self, gate: str) -> bool:
        if not self.approvals_file or not self.approvals_file.exists():
            return False
        try:
            raw = read_text_limited(self.approvals_file, MAX_YAML_BYTES)
        except (OSError, LimitExceeded):
            return False
        data = yaml.safe_load(raw) or {}
        if not isinstance(data, dict):
            return False
        if not self.plan_sha256 or data.get("plan_sha256") != self.plan_sha256:
            return False
        expires = data.get("expires_at")
        if not expires or _expired(str(expires)):
            return False
        gates = data.get("gates") or {}
        if not isinstance(gates, dict):
            return False
        entry = gates.get(gate)
        if entry is True:
            return False  # a bare true is not a reviewed approval
        if isinstance(entry, dict) and entry.get("approved") is True and entry.get("approver"):
            return True
        return False


_STATE = ApprovalState()

from model_selector.screens import print_section

def configure(
    *,
    flags: set[str] | None = None,
    approvals_file: Path | None = None,
    approver: str | None = None,
    dry_run: bool = False,
    audit_path: Path | None = None,
    plan_sha256: str | None = None,
) -> ApprovalState:
    global _STATE
    _reject_env_bypass()
    from model_selector.callguard import reset_calls

    reset_calls()
    set_preapprovals([])
    _STATE = ApprovalState(
        flags=set(flags or []),
        approvals_file=approvals_file,
        approver=approver or os.environ.get("MODEL_SELECTOR_APPROVER") or os.environ.get("USER") or "unknown",
        dry_run=dry_run,
        audit_path=audit_path or Path(".model-selector") / "approvals.jsonl",
        plan_sha256=plan_sha256,
    )
    return _STATE


def bind_plan(plan_sha256: str) -> None:
    _STATE.plan_sha256 = plan_sha256


def current() -> ApprovalState:
    return _STATE


def require(gate: str, summary: dict[str, Any]) -> None:
    if gate not in GATES:
        raise ValueError(f"unknown gate {gate}")
    state = _STATE
    record = {"gate": gate, "summary": _safe_summary(summary)}
    state.summaries.append(record)
    aliases_preview = {gate}
    if gate in {"send", "spend", "judge"} and "plan" in state.flags:
        aliases_preview.add("plan")
    already = any(item in state.flags for item in aliases_preview) or state.approved_in_file(gate) or _preapproved(gate, summary)
    if not already:
        _print_plain_approval(gate, summary)
    if state.dry_run:
        _audit(gate, "dry-run", record["summary"], state)
        return
    aliases = {gate}
    if gate in {"flow-send", "design-send"}:
        aliases.update({"flow-send", "design-send", "send"})
    if gate in {"send", "spend", "judge"} and "plan" in state.flags:
        aliases.add("plan")
    if any(item in state.flags for item in aliases) or state.approved_in_file(gate) or _preapproved(gate, record["summary"]):
        state.flags.add(gate)
        _audit(gate, "approved", record["summary"], state)
        _record_yaml(gate, "approved", record["summary"], state)
        from model_selector.callguard import record_approval

        record_approval(gate, record["summary"])
        return
    from model_selector.interactive import stdin_is_interactive

    if stdin_is_interactive():
        from model_selector.interactive import ask

        from model_selector.interactive import ask_yes_no

        from model_selector.screens import CHOICE_PROMPT, print_next_steps

        while True:
            print_next_steps(_approval_actions(gate))
            answer = ask_yes_no(CHOICE_PROMPT)
            if answer == "f" and gate in {"flow-send", "design-send"}:
                for item in summary.get("files") or []:
                    name = item.get("file") if isinstance(item, dict) else item
                    print(f"  {name}", flush=True)
            elif answer == "e" and gate == "flow":
                print(f"Edit {record['summary'].get('file')}, then accept the list.", flush=True)
            else:
                break
        if answer in {"y", "yes"}:
            state.flags.add(gate)
            _audit(gate, "approved", record["summary"], state)
            _record_yaml(gate, "approved", record["summary"], state)
            from model_selector.callguard import record_approval

            record_approval(gate, record["summary"])
            return
        _audit(gate, "denied", record["summary"], state)
        raise ApprovalRequired(f"Gate {gate} was not approved. Nothing further was done.")
    _audit(gate, "blocked", record["summary"], state)
    raise ApprovalRequired(
        "This step needs your approval before anything is sent. Re-run and approve it, or pass the matching approval flag."
    )


def _approval_actions(gate: str) -> list[tuple[str, str]]:
    if gate in {"flow-send", "design-send"}:
        return [("y", "send the code"), ("n", "stop"), ("f", "see the list of files that will be sent")]
    if gate == "flow":
        return [("y", "accept this list"), ("n", "stop")]
    if gate == "plan":
        return [("y", "run the test"), ("c", "change the models for a step"), ("n", "stop here (nothing more is spent)")]
    return [("y", "continue"), ("n", "stop")]


def _approval_prompt(gate: str) -> str:
    return "Your choice: "


def _print_plain_approval(gate: str, summary: dict[str, Any]) -> None:
    if gate in {"flow-send", "design-send"}:
        files = summary.get("files") or []
        skipped = summary.get("skipped") or []
        path = summary.get("path") or "this project"
        print_section("Question 5 of 8: Send your code for review?")
        print(
            f"To work out your agent's steps, model-selector will send your code to {summary.get('model')} through {summary.get('host')}.",
            flush=True,
        )
        chars = int(summary.get("chars") or 0)
        kb = max(1, round(chars / 1024)) if chars else 0
        repos = summary.get("repos") or []
        if repos:
            print("What's sent:", flush=True)
            for item in repos:
                print(f"  {item.get('files')} files from {item.get('path')} (about {item.get('kb')} KB)", flush=True)
        else:
            print(f"What's sent: {len(files)} files from {path} (about {kb} KB)", flush=True)
        if skipped:
            print("Left out: " + ", ".join(str(item) for item in skipped), flush=True)
        else:
            print("Left out: none", flush=True)
        cost = summary.get("estimated_cost_usd")
        print(f"Approx. max cost: ${float(summary.get('max_cost_usd') or cost or 0):.2f}", flush=True)
        if summary.get("max_cost_usd"):
            print("  Covers reading your code, suggesting models and writing test cases.", flush=True)
        print("Nothing is sent until you type y.", flush=True)
        return
    if gate == "flow":
        from model_selector.call_groups import review_lines

        if summary.get("_reviewed"):
            return
        groups = summary.get("groups") or []
        if groups:
            agents = {call.get("agent") for group in groups for call in group.get("calls") or []}
            call_count = sum(len(group.get("calls") or []) for group in groups)
            for line in review_lines(groups, call_count=call_count, agent_count=len([item for item in agents if item])):
                print(line, flush=True)
            return
        steps = summary.get("steps") or []
        if summary.get("from_design") and steps:
            # There is no code to read, so the steps themselves are what the person is approving.
            print_section("Question 6 of 8: Did I find all your steps?")
            print("\nI read these from your design document:", flush=True)
            for number, step in enumerate(steps, start=1):
                print(f"  {number}. {step.get('name') or step.get('id')}", flush=True)
            return
        print("Question 6 of 8: Did I find all your model calls?", flush=True)
        return
    if gate == "plan":
        print("Question 8 of 8: Run the test?", flush=True)
        return
    if gate == "pr":
        print_section("One last step: create a pull request?")
        requests = int(summary.get("test_requests") or 0)
        if requests:
            noun = "request" if requests == 1 else "requests"
            print(
                f"First, {requests} small test {noun} will be sent to check the changes "
                f"(under ${float(summary.get('estimated_cost_usd') or 0):.2f} in all).",
                flush=True,
            )
        return
    print("Please confirm this step.", flush=True)


_PREAPPROVALS: list[dict[str, Any]] = []


def set_preapprovals(rows: list[dict[str, Any]] | None) -> None:
    """Load saved gate approvals from config. Repeat and CI runs use these."""
    global _PREAPPROVALS
    _PREAPPROVALS = [row for row in (rows or []) if isinstance(row, dict)]


def _preapproved(gate: str, summary: dict[str, Any]) -> bool:
    for row in _PREAPPROVALS:
        if str(row.get("gate") or "") != gate:
            continue
        if not row.get("model") or not row.get("gateway") or not row.get("purpose") or row.get("cap") is None:
            continue
        model = str(summary.get("reasoning_model") or summary.get("model") or summary.get("judge_model") or "")
        gateway = str(summary.get("reasoning_provider") or summary.get("host") or summary.get("gateway") or summary.get("judge_provider") or "")
        if model and model != str(row.get("model")):
            continue
        if gateway and gateway != str(row.get("gateway")):
            continue
        cap = summary.get("cap_usd", summary.get("budget_usd", summary.get("estimated_cost_usd")))
        if cap is not None and float(cap) > float(row.get("cap")) + 1e-12:
            continue
        return True
    return False


def finish_dry_run() -> None:
    if _STATE.dry_run:
        raise DryRunComplete(_STATE.summaries)


def abort_if_dry_run() -> None:
    finish_dry_run()


def _expired(value: str) -> bool:
    try:
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return True
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    now = datetime.now(timezone.utc)
    if stamp <= now:
        return True
    if stamp - now > APPROVAL_MAX_AGE + timedelta(minutes=5):
        return True
    return False


def _reject_env_bypass() -> None:
    for key in os.environ:
        upper = key.upper()
        if upper in {"MODEL_SELECTOR_YES", "MODEL_SELECTOR_APPROVE_ALL"} or upper.startswith("MODEL_SELECTOR_APPROVE_"):
            raise ApprovalRequired(f"{key} cannot approve a gate. Use a per-gate flag or a bound approvals file.")


def _record_yaml(gate: str, decision: str, summary: dict[str, Any], state: ApprovalState) -> None:
    """Keep a reviewed approvals.yaml next to the jsonl audit log."""
    path = state.audit_path.with_suffix(".yaml")
    path.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[str, Any] = {"version": 1, "kind": "developer-approvals", "gates": []}
    if path.exists():
        try:
            loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            if isinstance(loaded, dict):
                existing = loaded
        except yaml.YAMLError:
            existing = {"version": 1, "kind": "developer-approvals", "gates": []}
    gates = existing.get("gates")
    if not isinstance(gates, list):
        gates = []
        existing["gates"] = gates
    gates.append(
        {
            "gate": gate,
            "decision": decision,
            "approver": state.approver,
            "plan_sha256": state.plan_sha256,
            "summary": summary,
        }
    )
    existing["plan_sha256"] = state.plan_sha256
    path.write_text(yaml.safe_dump(existing, sort_keys=False), encoding="utf-8")
    restrict_file(path)


def _audit(gate: str, decision: str, summary: dict[str, Any], state: ApprovalState) -> None:
    state.audit_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(state.audit_path.parent, 0o700)
    except OSError:
        pass
    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "approver": state.approver,
        "gate": gate,
        "decision": decision,
        "plan_sha256": state.plan_sha256,
        "summary": summary,
    }
    with state.audit_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")
    restrict_file(state.audit_path)


def _safe_summary(summary: dict[str, Any]) -> dict[str, Any]:
    """Drop anything that could carry record content or credentials."""
    blocked = {"input", "expected", "prompt", "content", "raw", "authorization", "api_key", "key"}
    clean: dict[str, Any] = {}
    redacted = redact_mapping(summary)
    if not isinstance(redacted, dict):
        return {}
    for key, value in redacted.items():
        if key.lower() in blocked or "secret" in key.lower() or "token" in key.lower():
            continue
        if isinstance(value, (str, int, float, bool)) or value is None:
            clean[key] = safe_error(RuntimeError(str(value))) if isinstance(value, str) else value
        elif isinstance(value, list) and all(isinstance(v, (str, int, float)) for v in value):
            clean[key] = value
        elif isinstance(value, dict):
            clean[key] = _safe_summary(value)
    return clean
