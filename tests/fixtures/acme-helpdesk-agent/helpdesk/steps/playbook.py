"""Step 3 — rank playbooks, check knowledge, and decide the route."""

from __future__ import annotations

import json

from helpdesk.models import Ticket
from helpdesk.steps.common import Runtime


def pick_playbook(runtime: Runtime, ticket: Ticket) -> None:
    ranked = runtime.ask(
        ticket,
        "rank_playbooks",
        "rank_playbooks",
        kind=ticket.kind,
        anchors=json.dumps(ticket.anchors.__dict__),
        message=ticket.text,
        playbooks=json.dumps(
            [{"id": row["id"], "title": row["title"], "kind": row["kind"], "keywords": row["keywords"]} for row in runtime.catalog.playbooks]
        ),
    )
    ticket.ranked_playbooks = list(ranked.get("ranked") or [])
    if ticket.ranked_playbooks:
        ticket.playbook_id = str(ticket.ranked_playbooks[0].get("id") or "")
    articles = runtime.catalog.articles_for(ticket.playbook_id)
    kb = runtime.ask(
        ticket,
        "knowledge_answer",
        "knowledge_answer",
        message=ticket.text,
        playbook_id=ticket.playbook_id,
        articles=json.dumps(articles),
    )
    ticket.kb_answered = bool(kb.get("answered"))
    ticket.kb_reply = str(kb.get("reply") or "")
    decision = runtime.ask(
        ticket,
        "decide_route",
        "decide_route",
        kind=ticket.kind,
        anchors=json.dumps(ticket.anchors.__dict__),
        playbook_id=ticket.playbook_id,
        kb_answered=str(ticket.kb_answered).lower(),
        message=ticket.text,
    )
    route = decision.get("decision")
    ticket.route = route if route in {"run", "clarify", "handover"} else "handover"
    if ticket.kb_answered and ticket.route == "run":
        ticket.reply = ticket.kb_reply
