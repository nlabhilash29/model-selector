"""Build logs/production.jsonl from offline runtime traces plus a few synthetic failures."""

from __future__ import annotations

import json
import os
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

os.environ["MOCK_LLM"] = "1"

from helpdesk.runtime import run_message  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "logs" / "production.jsonl"

MESSAGES = [
    ("emp-1001", "I need Figma admin access"),
    ("emp-1001", "Please give me Figma viewer access"),
    ("emp-1003", "I need Figma editor access"),
    ("emp-1001", "VPN keeps dropping from home"),
    ("emp-1005", "VPN will not connect"),
    ("emp-1001", "I forgot my password and I am locked out"),
    ("emp-1006", "My mailbox is full and I can't receive mail"),
    ("emp-1003", "My laptop is so slow today"),
    ("emp-1001", "Wi-Fi keeps dropping in the SF office"),
    ("emp-1004", "The printer on my floor will not print"),
    ("emp-1005", "Please install Zoom on my laptop"),
    ("emp-1001", "Please install Notion on my laptop"),
    ("emp-1001", "I need Salesforce user access"),
    ("emp-1007", "Alex needs GitHub access"),
    ("emp-1008", "Alex Rivera needs Salesforce access"),
    ("emp-1012", "I need GitHub admin access"),
    ("emp-1002", "Please reset MFA for Maya Chen, she lost her phone"),
    ("emp-1002", "Offboard Riley Thompson, last day Friday"),
    ("emp-1004", "New joiner setup for a designer starting Monday"),
    ("emp-1001", "I need a Zoom license"),
    ("emp-1001", "help"),
    ("emp-1006", "Call me at +1-646-555-0160, GitHub access is missing"),
    ("emp-1001", "Email maya.chen@acme.example cannot open Figma"),
    ("emp-1005", "My phone +1-512-555-0133 is the MFA device and it is gone"),
]


def main() -> None:
    random.seed(26)
    rows = []
    start = datetime(2026, 11, 1, 8, 0, tzinfo=timezone.utc)
    for index in range(200):
        employee_id, text = MESSAGES[index % len(MESSAGES)]
        ticket = run_message(text, channel=random.choice(["slack", "teams", "cli"]), requester_id=employee_id)
        ts = start + timedelta(minutes=17 * index)
        outcome = ticket.outcome
        steps = ticket.trace
        if index % 23 == 0:
            outcome = "failed"
            steps = list(steps) + [
                {
                    "step": "match_error",
                    "input": {
                        "prompt": "match_error",
                        "categories": "[\"capacity\", \"identity\", \"endpoint\", \"transient\", \"network\", \"collaboration\", \"unknown\"]",
                        "codes": "[\"SEAT_EXHAUSTED\", \"UPSTREAM_TIMEOUT\"]",
                        "error_text": "upstream said nope 17f3",
                    },
                    "output": {"category": "unknown", "code": "", "confidence": 0.3},
                    "model": "google/gemini-flash-1.5",
                    "latency_ms": 12,
                    "tokens": {"input": 80, "output": 16},
                    "cost_usd": 0.00004,
                    "outcome": "ok",
                    "mocked": True,
                },
                {
                    "step": "diagnose_error",
                    "input": {"error_text": "upstream said nope 17f3 for maya.chen@acme.example"},
                    "output": {"diagnosis": "Uncatalogued vendor error", "action": "handover"},
                    "model": "openai/gpt-4o",
                    "latency_ms": 840,
                    "tokens": {"input": 220, "output": 60},
                    "cost_usd": 0.00115,
                    "outcome": "handover",
                    "mocked": True,
                }
            ]
        rows.append(
            {
                "ticket_id": f"hd-prod-{index:04d}",
                "ts": ts.isoformat(),
                "channel": ticket.channel,
                "requester_id": employee_id,
                "requester_email": _email(employee_id),
                "requester_phone": _phone(employee_id),
                "text": text,
                "outcome": outcome,
                "playbook_id": ticket.playbook_id,
                "steps": steps,
            }
        )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    print(f"wrote {len(rows)} traces to {OUT}")


def _email(employee_id: str) -> str:
    graph = json.loads((ROOT / "data" / "context_graph.json").read_text(encoding="utf-8"))
    for row in graph["employees"]:
        if row["id"] == employee_id:
            return row["email"]
    return "unknown@acme.example"


def _phone(employee_id: str) -> str:
    graph = json.loads((ROOT / "data" / "context_graph.json").read_text(encoding="utf-8"))
    for row in graph["employees"]:
        if row["id"] == employee_id:
            return row["phone"]
    return "+1-415-555-0100"


if __name__ == "__main__":
    main()
