"""Record per-step traces in the shape used by logs/production.jsonl."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from helpdesk.llm import LLMResult
from helpdesk.models import Ticket


def record_llm(ticket: Ticket, result: LLMResult, *, input_payload: Any, output_payload: Any, outcome: str) -> None:
    ticket.trace.append(
        {
            "step": result.step,
            "input": input_payload,
            "output": output_payload,
            "model": result.model,
            "latency_ms": result.latency_ms,
            "tokens": {"input": result.input_tokens, "output": result.output_tokens},
            "cost_usd": result.cost_usd,
            "outcome": outcome,
            "mocked": result.mocked,
        }
    )


def record_code(ticket: Ticket, step: str, *, input_payload: Any, output_payload: Any, outcome: str) -> None:
    ticket.trace.append(
        {
            "step": step,
            "input": input_payload,
            "output": output_payload,
            "model": None,
            "latency_ms": 1,
            "tokens": {"input": 0, "output": 0},
            "cost_usd": 0.0,
            "outcome": outcome,
            "mocked": False,
        }
    )


def write_trace(ticket: Ticket, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "last_run.jsonl"
    row = {
        "ticket_id": ticket.id,
        "ts": datetime.now(timezone.utc).isoformat(),
        "channel": ticket.channel,
        "text": ticket.text,
        "outcome": ticket.outcome,
        "steps": ticket.trace,
    }
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    return path
