"""Shared helpers for step modules."""

from __future__ import annotations

import json
from typing import Any

from helpdesk.catalog import Catalog
from helpdesk.config import Config
from helpdesk.graph import ContextGraph
from helpdesk.llm import LLMClient
from helpdesk.models import Ticket
from helpdesk.prompts import render
from helpdesk.tracing import record_llm


class Runtime:
    def __init__(self, config: Config, graph: ContextGraph, catalog: Catalog, llm: LLMClient) -> None:
        self.config = config
        self.graph = graph
        self.catalog = catalog
        self.llm = llm

    def ask(self, ticket_obj: Ticket, step: str, prompt_name: str, **values: object) -> dict[str, Any]:
        prompt = render(self.config, prompt_name, **values)
        result = self.llm.complete(step, prompt)
        try:
            payload = result.json()
            outcome = "ok"
        except (ValueError, json.JSONDecodeError) as exc:
            payload = {"error": str(exc), "raw": result.text}
            outcome = "parse_error"
        record_llm(ticket_obj, result, input_payload={"prompt": prompt_name, **{k: _short(v) for k, v in values.items()}}, output_payload=payload, outcome=outcome)
        if outcome != "ok":
            raise ValueError(payload["error"])
        return payload


def _short(value: object) -> object:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    if text[:1] in {"{", "["}:
        try:
            json.loads(text)
            return text
        except json.JSONDecodeError:
            pass
    return text if len(text) < 500 else text[:500] + "…"
