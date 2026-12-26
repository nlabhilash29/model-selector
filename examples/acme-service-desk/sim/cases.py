"""Turn runtime scenarios into gold-input eval cases for plan, suggest, and loop."""

from __future__ import annotations

from typing import Any

from model_selector.models import EvalCase
from sim.agents import check_dod, collect_signals, invoke_action, scenario_fixture
from sim.decisions import DECISIONS, runtime_tasks
from sim.graph import app_by_name, device_for, facts_for, find_named, find_persons, groups_for_app, person_by_id
from sim.policy import evaluate_compiled, matching_fuzzy


def _resolve_person(bundle, scenario, text):
    """Mirror the simulator's person resolution, without any model call."""
    graph = bundle["graph"]
    persons = find_persons(graph, text)
    requester = person_by_id(graph, scenario.get("requester"))
    if requester and (not persons or requester in persons or len(persons) != 1):
        if requester in persons or not persons or not any(
            str(p.get("name") or "").lower() in text.lower() for p in persons
        ):
            persons = [requester]
    elif scenario.get("requester") and not persons:
        persons = [requester] if requester else []
    return persons, requester


def _context(bundle, scenario) -> dict[str, Any]:
    graph = bundle["graph"]
    text = str(scenario.get("text") or "")
    persons, requester = _resolve_person(bundle, scenario, text)
    person = persons[0] if len(persons) == 1 else (requester if requester in persons else None)
    apps = find_named(graph, "applications", text)
    app = apps[0] if apps else None
    device = device_for(graph, person, None)
    facts = facts_for(graph, person=person, app=app, device=device, scenario=scenario)
    return {"persons": persons, "person": person, "app": app, "facts": facts}


def _safe_facts(facts: dict[str, Any]) -> dict[str, Any]:
    keep = (
        "employment", "role", "department", "account", "device_name", "intune_compliant",
        "app_name", "seats_free", "site", "confidential", "live_system", "affected_count",
    )
    return {k: facts.get(k) for k in keep if facts.get(k) is not None}


def cases_from_runtime(bundle: dict[str, Any]) -> dict[str, list[EvalCase]]:
    """Gold-input cases. Each case carries the context the runtime step really sees."""
    playbooks = bundle.get("playbooks") or []
    playbook_ids = [p.get("id") for p in playbooks]
    graph = bundle["graph"]
    by_task: dict[str, list[EvalCase]] = {row["id"]: [] for row in DECISIONS}
    for scenario in bundle.get("scenarios") or []:
        gold = dict(scenario.get("gold") or {})
        sid = str(scenario.get("id"))
        text = str(scenario.get("text") or "")
        fixture = scenario_fixture(bundle.get("agents") or {}, sid)
        ctx = None
        for task_id, expected in gold.items():
            if task_id not in by_task:
                continue
            payload: dict[str, Any] = {
                "scenario_id": sid,
                "channel": scenario.get("channel"),
                "text": text,
                "gold_path": True,
            }
            if task_id in {"playbook-rank", "playbook-rerank"}:
                payload["options"] = playbook_ids
                payload["query"] = text
                payload["work_context"] = bundle.get("work_context") or []
            if task_id == "playbook-rerank":
                tried = (gold.get("playbook-rank") or [None])[0]
                payload["options"] = [p for p in playbook_ids if p != tried]
                payload["diagnosis"] = gold.get("dod-diagnose") or gold.get("root-cause") or ""
            if task_id in {"anchor-extract", "intent-extract"}:
                requester = person_by_id(graph, scenario.get("requester"))
                if requester:
                    dev = device_for(graph, requester, None)
                    payload["signed_in_requester"] = {
                        "name": requester.get("name"),
                        "department": requester.get("department"),
                        "device": (dev or {}).get("name"),
                    }
            if task_id == "anchor-object":
                persons, _ = _resolve_person(bundle, scenario, text)
                if len(persons) <= 1:
                    persons = find_persons(graph, text) or persons
                payload["options"] = [
                    {
                        "id": p.get("id"),
                        "name": p.get("name"),
                        "department": p.get("department"),
                        "employment": p.get("employment"),
                    }
                    for p in persons
                ]
                if scenario.get("clarify_reply"):
                    payload["clarify_reply"] = scenario.get("clarify_reply")
            if task_id in {"knowledge-enough", "knowledge-answer"}:
                payload["knowledge_articles"] = [
                    {"title": a.get("title"), "kind": a.get("kind"), "answer": a.get("answer")}
                    for a in bundle.get("knowledge") or []
                ]
            if task_id in {"policy-fuzzy", "rule-why", "access-group"}:
                ctx = ctx or _context(bundle, scenario)
                payload["facts"] = _safe_facts(ctx["facts"])
            if task_id in {"policy-fuzzy", "rule-why"}:
                fuzzy = matching_fuzzy(bundle["policies"], ctx["facts"], {"text": text})
                compiled = evaluate_compiled(bundle["policies"], ctx["facts"], {"text": text})
                if fuzzy:
                    payload["rule"] = {"id": fuzzy.get("id"), "question": fuzzy.get("question")}
                elif compiled:
                    payload["rule"] = {
                        "id": compiled.get("rule_id") or compiled.get("id"),
                        "why": compiled.get("why"),
                    }
                else:
                    payload["rule"] = {"id": "safe-default", "note": "No compiled or fuzzy rule matched this request."}
                if task_id == "rule-why" and isinstance(payload.get("rule"), dict):
                    payload["rule"] = {k: v for k, v in payload["rule"].items() if k != "why"}
                    if gold.get("policy-fuzzy"):
                        payload["outcome"] = gold.get("policy-fuzzy")
            if task_id == "access-group":
                app = ctx["app"] or app_by_name(graph, "Figma")
                groups = groups_for_app(graph, app, "admin" if "admin" in text.lower() else None)
                payload["options"] = [
                    {"id": g.get("id"), "name": g.get("name"), "grants": g.get("grants")} for g in groups
                ]
            if task_id == "root-cause":
                payload["signals"] = collect_signals(fixture)
            if task_id in {"error-category", "unknown-error"}:
                result = invoke_action(fixture, "grant")
                payload["error"] = {
                    "code": result.get("code"),
                    "message": result.get("message"),
                    "kind": result.get("kind"),
                }
            if task_id == "dod-diagnose":
                top = (gold.get("playbook-rank") or [""])[0]
                payload["playbook"] = top
                payload["dod"] = check_dod(fixture, str(top), 1)
                order = list(gold.get("playbook-rank") or [])
                if sid == "dod-fail-handover":
                    order = ["laptop-disk-cache", "laptop-network-latency"]
                payload["playbooks_tried"] = [
                    {"playbook": pb, "dod_met": bool(check_dod(fixture, str(pb), i + 1).get("met"))}
                    for i, pb in enumerate(order[:2] if sid == "dod-fail-handover" else order[:1])
                ]
            if task_id in {"handover-evidence", "handover-summary"}:
                payload["diagnosis"] = gold.get("dod-diagnose") or ""
                payload["signals"] = collect_signals(fixture)
                payload["status"] = "unresolved"
                person = person_by_id(graph, scenario.get("requester"))
                if task_id == "handover-summary" and person:
                    payload["person_id"] = person.get("id")
            by_task[task_id].append(
                EvalCase(
                    id=f"{sid}:{task_id}",
                    task_id=task_id,
                    input=payload,
                    expected=expected,
                    source="example",
                    metadata={"scenario_id": sid, "channel": scenario.get("channel")},
                )
            )
    return by_task


def tasks_and_cases(bundle: dict[str, Any]):
    return runtime_tasks(), cases_from_runtime(bundle)
