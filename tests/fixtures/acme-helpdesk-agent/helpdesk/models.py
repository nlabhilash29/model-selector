"""Ticket state passed through the ten runtime steps."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Anchors:
    person: str = ""
    app_or_device: str = ""
    access_level: str = ""
    intent: str = ""
    goal: str = ""


@dataclass
class PolicyDecision:
    verdict: str = "yes"
    risk: str = "R1"
    reason: str = ""
    source: str = "default"


@dataclass
class Ticket:
    id: str
    channel: str
    text: str
    requester_id: str
    kind: str = ""
    anchors: Anchors = field(default_factory=Anchors)
    employee: dict[str, Any] | None = None
    app: dict[str, Any] | None = None
    device: dict[str, Any] | None = None
    playbook_id: str = ""
    ranked_playbooks: list[dict[str, Any]] = field(default_factory=list)
    kb_answered: bool = False
    kb_reply: str = ""
    route: str = ""
    facts: dict[str, Any] = field(default_factory=dict)
    policy: PolicyDecision = field(default_factory=PolicyDecision)
    group: str = ""
    diagnosis: dict[str, Any] = field(default_factory=dict)
    actions: list[dict[str, Any]] = field(default_factory=list)
    errors: list[dict[str, Any]] = field(default_factory=list)
    done: bool = False
    dod_observed: dict[str, Any] = field(default_factory=dict)
    outcome: str = "open"
    handover_summary: str = ""
    reply: str = ""
    trace: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "channel": self.channel,
            "text": self.text,
            "requester_id": self.requester_id,
            "kind": self.kind,
            "anchors": self.anchors.__dict__,
            "employee_id": (self.employee or {}).get("id"),
            "app_id": (self.app or {}).get("id"),
            "device_id": (self.device or {}).get("id"),
            "playbook_id": self.playbook_id,
            "route": self.route,
            "facts": self.facts,
            "policy": self.policy.__dict__,
            "group": self.group,
            "diagnosis": self.diagnosis,
            "actions": self.actions,
            "errors": self.errors,
            "done": self.done,
            "outcome": self.outcome,
            "handover_summary": self.handover_summary,
            "reply": self.reply,
        }
