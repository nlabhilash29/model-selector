"""Command-line entry point for the Acme help-desk agent."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from helpdesk.config import Config
from helpdesk.runtime import run_message
from helpdesk.webhooks import parse_slack, parse_teams


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="helpdesk", description="Acme IT help-desk agent")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run one employee message through the agent")
    run.add_argument("message", nargs="?", help="Free-text employee message")
    run.add_argument("--employee", default=None, help="Requester employee id, default emp-1001")
    run.add_argument("--channel", default="cli", choices=["cli", "slack", "teams"])
    run.add_argument("--payload", default=None, help="Path to a Slack or Teams webhook JSON stub")
    run.add_argument("--json", action="store_true", help="Print the ticket as JSON")
    run.add_argument("--live", action="store_true", help="Call the configured gateway instead of MOCK_LLM")

    args = parser.parse_args(argv)
    if args.command == "run":
        return _run(args)
    return 1


def _run(args: argparse.Namespace) -> int:
    if not args.live and "MOCK_LLM" not in os.environ:
        os.environ["MOCK_LLM"] = "1"
    if args.live:
        os.environ.pop("MOCK_LLM", None)

    text = args.message
    employee = args.employee
    channel = args.channel
    if args.payload:
        payload = json.loads(Path(args.payload).read_text(encoding="utf-8"))
        if channel == "teams":
            text, employee = parse_teams(payload)
        else:
            channel = "slack" if channel == "cli" else channel
            text, employee = parse_slack(payload) if channel == "slack" else parse_teams(payload)
    if not text:
        print("Provide a message or --payload", file=sys.stderr)
        return 2

    ticket = run_message(text, channel=channel, requester_id=employee, config=Config())
    if args.json:
        print(json.dumps({**ticket.as_dict(), "trace": ticket.trace}, indent=2))
        return 0

    print(f"ticket     {ticket.id}")
    print(f"kind       {ticket.kind}")
    print(f"playbook   {ticket.playbook_id or '-'}")
    print(f"route      {ticket.route}")
    print(f"policy     {ticket.policy.verdict} {ticket.policy.risk} ({ticket.policy.source})")
    print(f"outcome    {ticket.outcome}")
    print(f"reply      {ticket.reply}")
    models = [row["model"] for row in ticket.trace if row.get("model")]
    print(f"llm_calls  {len(models)}")
    return 0
