"""Run one employee message through the ten-step help-desk runtime."""

from __future__ import annotations

import uuid

from helpdesk.catalog import Catalog
from helpdesk.config import Config
from helpdesk.graph import ContextGraph
from helpdesk.llm import LLMClient
from helpdesk.models import Ticket
from helpdesk.steps.act import act
from helpdesk.steps.anchors import extract_and_match
from helpdesk.steps.common import Runtime
from helpdesk.steps.done import verify_done
from helpdesk.steps.errors import handle_errors
from helpdesk.steps.facts import gather_facts
from helpdesk.steps.handover import hand_over
from helpdesk.steps.invoke import invoke_agents
from helpdesk.steps.playbook import pick_playbook
from helpdesk.steps.policy import decide_policy
from helpdesk.steps.request import classify
from helpdesk.tracing import write_trace


def build_runtime(config: Config | None = None) -> Runtime:
    config = config or Config()
    graph = ContextGraph(config.path("graph_path"))
    catalog = Catalog(config)
    return Runtime(config, graph, catalog, LLMClient(config))


def run_message(
    text: str,
    *,
    channel: str = "cli",
    requester_id: str | None = None,
    config: Config | None = None,
) -> Ticket:
    runtime = build_runtime(config)
    requester_id = requester_id or runtime.config.settings["default_requester_id"]
    ticket = Ticket(
        id=f"hd-{uuid.uuid4().hex[:8]}",
        channel=channel,
        text=text.strip(),
        requester_id=requester_id,
    )
    classify(runtime, ticket)
    extract_and_match(runtime, ticket)
    pick_playbook(runtime, ticket)

    if ticket.route == "clarify":
        hand_over(runtime, ticket, "Need a clearer description of the app, device, or person.")
        write_trace(ticket, runtime.config.path("trace_dir"))
        return ticket
    if ticket.route == "handover":
        hand_over(runtime, ticket, "Playbook selection asked for a human.")
        write_trace(ticket, runtime.config.path("trace_dir"))
        return ticket

    if ticket.kb_answered:
        verify_done(runtime, ticket)
        ticket.outcome = "resolved"
        ticket.reply = ticket.kb_reply
        write_trace(ticket, runtime.config.path("trace_dir"))
        return ticket

    gather_facts(runtime, ticket)
    decide_policy(runtime, ticket)
    if ticket.policy.verdict in {"block", "needs_approval"}:
        hand_over(runtime, ticket, ticket.policy.reason)
        write_trace(ticket, runtime.config.path("trace_dir"))
        return ticket

    invoke_agents(runtime, ticket)
    handle_errors(runtime, ticket)
    if ticket.route == "handover":
        hand_over(runtime, ticket, "A sub-agent error needs a human.")
        write_trace(ticket, runtime.config.path("trace_dir"))
        return ticket

    act(runtime, ticket)
    if ticket.errors:
        handle_errors(runtime, ticket)
    verify_done(runtime, ticket)
    if ticket.done:
        ticket.outcome = "resolved"
        if not ticket.reply:
            ticket.reply = f"Done. Playbook {ticket.playbook_id} met its definition of done."
    else:
        hand_over(runtime, ticket, "Definition of done failed after the playbook ran.")
    write_trace(ticket, runtime.config.path("trace_dir"))
    return ticket
