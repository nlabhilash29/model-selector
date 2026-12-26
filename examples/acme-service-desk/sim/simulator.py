"""Run each scenario through the production-like runtime.

Per-step scores use gold inputs so an earlier mistake does not cascade.
End-to-end scores use the chained run. Code steps never call a model.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from model_selector.graders.registry import grade
from model_selector.models import Candidate, EvalCase, ModelOutput, TaskSpec
from model_selector.pricing import estimate_call_cost
from model_selector.providers.base import Provider, get_provider, render_prompt
from sim.agents import check_dod, collect_signals, invoke_action, map_known_code, scenario_fixture
from model_selector.runtime.calibration import build_calibration, load_calibration, render_calibration, unapproved_steps
from sim.cases import cases_from_runtime
from sim.decisions import DECISIONS, default_candidates, decision_by_id, runtime_tasks
from sim.graph import (
    app_by_name,
    device_for,
    facts_for,
    find_named,
    find_persons,
    groups_for_app,
    person_by_id,
)
from sim.load import load_runtime
from sim.policy import evaluate_compiled, matching_fuzzy, safe_default
from sim.risk import compute_risk, risk_gate


from model_selector.runtime.pipeline import CalibrationRequired


def dry_run_plan(example_dir: Path | None = None, *, offline: bool = True) -> dict[str, Any]:
    bundle = load_runtime(example_dir)
    stored = load_calibration(Path(bundle["dir"]) / "calibration.yaml")
    calibration = build_calibration(bundle["playbooks"], stored)
    cases = cases_from_runtime(bundle)
    cands = default_candidates(offline=offline)
    steps = []
    total = 0.0
    for row in DECISIONS:
        n = len(cases.get(row["id"]) or [])
        unit = 0.0
        for cand in cands[row["id"]]:
            unit += estimate_call_cost(
                Candidate.from_dict({**cand, "id": cand.get("id") or cand.get("model")}),
                400,
                80,
            )
        cost = round(n * unit, 6)
        total += cost
        steps.append(
            {
                "task_id": row["id"],
                "tier": row["tier"],
                "target": row["quality_bar"],
                "cases": n,
                "candidates": [c.get("model") for c in cands[row["id"]]],
                "estimated_cost_usd": cost,
            }
        )
    return {
        "calibration": calibration,
        "calibration_text": render_calibration(calibration),
        "plan": steps,
        "estimated_cost_usd": round(total, 6),
        "scenarios": len(bundle["scenarios"]),
        "playbooks": len(bundle["playbooks"]),
        "offline": offline,
    }


def run_runtime(
    example_dir: Path | None = None,
    *,
    offline: bool = True,
    provider: Provider | None = None,
    require_calibration: bool = True,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    bundle = load_runtime(example_dir)
    stored = load_calibration(Path(bundle["dir"]) / "calibration.yaml")
    calibration = build_calibration(bundle["playbooks"], stored)
    missing = unapproved_steps(calibration)
    if require_calibration and missing:
        raise CalibrationRequired(
            "Unapproved calibration steps are not run: " + ", ".join(missing[:12])
            + ("..." if len(missing) > 12 else "")
        )
    import os

    apply_selection(os.environ.get("MODEL_SELECTOR_RUNTIME_SELECTION"))
    active = provider or get_provider(offline=offline)
    cands = default_candidates(offline=offline)
    tasks = {t.id: t for t in runtime_tasks()}
    for task_id, prompt in _PROMPTS.items():
        if task_id in tasks:
            tasks[task_id].prompt = prompt
    per_step = _score_gold_steps(bundle, tasks, cands, active, offline=offline)
    e2e = []
    for scenario in bundle["scenarios"]:
        e2e.append(_run_chained(bundle, scenario, tasks, cands, active, calibration, offline=offline))
    report = _summarise(bundle, calibration, per_step, e2e)
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "runtime-report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        (out_dir / "runtime-report.md").write_text(render_runtime_report(report), encoding="utf-8")
    return report


def _score_gold_steps(bundle, tasks, cands, provider, *, offline: bool) -> dict[str, Any]:
    cases = cases_from_runtime(bundle)
    results = {}
    for row in DECISIONS:
        task = tasks[row["id"]]
        # Score the default primary candidate for the step tier.
        chosen = _SELECTED.get(row["id"]) or cands[row["id"]][0]
        primary = Candidate.from_dict({**chosen, "id": chosen.get("id") or "primary"})
        scores = []
        cost = 0.0
        latencies = []
        for case in cases.get(row["id"]) or []:
            output = _call(provider, primary, task, case.input)
            graded = grade(task, case, output)
            scores.append(graded.score)
            cost += float(output.cost_usd or 0.0)
            latencies.append(float(output.latency_ms or 0.0))
        results[row["id"]] = {
            "tier": row["tier"],
            "target": row["quality_bar"],
            "n": len(scores),
            "accuracy": round(sum(scores) / len(scores), 4) if scores else None,
            "cost_usd": round(cost, 6),
            "latency_p50_ms": _pct(latencies, 50),
            "candidate": primary.model,
        }
    return results


def _run_chained(bundle, scenario, tasks, cands, provider, calibration, *, offline: bool) -> dict[str, Any]:
    started = time.perf_counter()
    cost = 0.0
    evidence: dict[str, Any] = {
        "request": {"channel": scenario.get("channel"), "text": scenario.get("text")},
        "anchors": {},
        "playbooks_tried": [],
        "rules": [],
        "decisions": [],
        "actions": [],
        "human_step_ins": [],
        "done": None,
    }
    graph = bundle["graph"]
    text = str(scenario.get("text") or "")
    gold = dict(scenario.get("gold") or {})
    fixture = scenario_fixture(bundle["agents"], str(scenario.get("id")))
    world = dict(scenario.get("world") or {})

    kind = _decide(provider, cands, tasks, "request-classify", {"text": text, "channel": scenario.get("channel")}, evidence)
    cost += kind["cost"]
    extract_payload: dict[str, Any] = {"text": text}
    signed_in = person_by_id(graph, scenario.get("requester"))
    if signed_in:
        signed_device = device_for(graph, signed_in, None)
        extract_payload["signed_in_requester"] = {
            "name": signed_in.get("name"),
            "department": signed_in.get("department"),
            "device": (signed_device or {}).get("name"),
        }
    extracted = _decide(provider, cands, tasks, "anchor-extract", extract_payload, evidence)
    cost += extracted["cost"]
    intent = _decide(provider, cands, tasks, "intent-extract", extract_payload, evidence)
    cost += intent["cost"]

    extracted_person = ""
    if isinstance(extracted["value"], dict):
        extracted_person = str(extracted["value"].get("person") or "")
    persons = find_persons(graph, text + " " + extracted_person)
    requester = person_by_id(graph, scenario.get("requester"))
    if requester and (not persons or requester in persons or len(persons) != 1):
        if requester in persons or not persons or not any(_full_name_in(text, p) for p in persons):
            persons = [requester]
    elif scenario.get("requester") and not persons:
        person = requester
        persons = [person] if person else []
    if len(persons) > 1:
        picked = _decide(
            provider,
            cands,
            tasks,
            "anchor-object",
            {"text": text, "options": [p.get("id") for p in persons]},
            evidence,
            choices=[p.get("id") for p in persons],
        )
        cost += picked["cost"]
        person = person_by_id(graph, str(picked["value"])) or persons[0]
    else:
        person = persons[0] if persons else person_by_id(graph, scenario.get("requester"))

    apps = find_named(graph, "applications", text)
    app = apps[0] if apps else app_by_name(graph, (extracted["value"] or {}).get("app") if isinstance(extracted["value"], dict) else None)
    device = device_for(graph, person, (extracted["value"] or {}).get("device") if isinstance(extracted["value"], dict) else None)
    facts = facts_for(graph, person=person, app=app, device=device, scenario={**scenario, "world": {**world, **(scenario.get("world") or {})}})
    evidence["anchors"] = {"person": facts.get("person_id"), "app": facts.get("app_id"), "device": facts.get("device_id")}
    evidence["probe"] = facts  # R0 read-only probe
    confidence = 0.9 if person else 0.55

    kb = _knowledge_hit(bundle["knowledge"], text)
    if kb:
        enough = _decide(provider, cands, tasks, "knowledge-enough", {"text": text, "article": kb.get("title")}, evidence)
        cost += enough["cost"]
        if str(enough["value"]) == "answer_from_knowledge":
            answer = _decide(provider, cands, tasks, "knowledge-answer", {"text": text, "article": kb}, evidence)
            cost += answer["cost"]
            evidence["done"] = {"met": True, "verdict": "answered"}
            return _finish(scenario, "answered", True, False, True, False, evidence, cost, started)

    ranked = _decide(
        provider,
        cands,
        tasks,
        "playbook-rank",
        {"query": text, "options": [p.get("id") for p in bundle["playbooks"]], "work_context": bundle["work_context"]},
        evidence,
    )
    cost += ranked["cost"]
    action = _decide(provider, cands, tasks, "playbook-action", {"text": text, "confidence": confidence, "ranking": ranked["value"]}, evidence)
    cost += action["cost"]
    if str(action["value"]) == "clarify":
        reply = str(scenario.get("clarify_reply") or "")
        if not reply or "not sure" in reply.lower():
            return _handover(provider, cands, tasks, scenario, evidence, cost, started, "anchors unresolved after clarify")
        text = text + " " + reply
        persons = find_persons(graph, text)
        person = persons[0] if persons else person
        facts = facts_for(graph, person=person, app=app, device=device_for(graph, person), scenario=scenario)
    if str(action["value"]) == "hand_over" or not ranked["value"]:
        return _handover(provider, cands, tasks, scenario, evidence, cost, started, "no playbook fits")

    ranking = list(ranked["value"] or [])
    tried = []
    attempt = 0
    last_diag = ""
    while ranking:
        playbook_id = ranking.pop(0)
        playbook = next((p for p in bundle["playbooks"] if p.get("id") == playbook_id), None)
        if not playbook:
            continue
        attempt += 1
        tried.append({"id": playbook_id, "version": playbook.get("version")})
        evidence["playbooks_tried"] = tried

        compiled = evaluate_compiled(bundle["policies"], facts, {"text": text, "intent": (intent["value"] or {}).get("intent") if isinstance(intent["value"], dict) else None})
        fuzzy = matching_fuzzy(bundle["policies"], facts, {"text": text})
        if compiled:
            rule = compiled
        elif fuzzy:
            judged = _decide(provider, cands, tasks, "policy-fuzzy", {"text": text, "facts": facts, "rule": fuzzy}, evidence)
            cost += judged["cost"]
            why = _decide(provider, cands, tasks, "rule-why", {"rule": fuzzy, "facts": facts, "outcome": judged["value"]}, evidence)
            cost += why["cost"]
            rule = {"rule_id": fuzzy.get("id"), "version": fuzzy.get("version"), "outcome": judged["value"], "why": why["value"], "compiled": False}
        else:
            rule = safe_default()
        evidence["rules"].append(rule)
        outcome = str(rule.get("outcome") or "needs_approval")
        if outcome == "block":
            evidence["done"] = {"met": False, "verdict": "blocked"}
            return _finish(scenario, "blocked", True, False, True, False, evidence, cost, started)
        if outcome in {"needs_approval", "limit"}:
            evidence["human_step_ins"].append({"reason": rule.get("why"), "outcome": outcome})
            evidence["done"] = {"met": False, "verdict": outcome}
            return _finish(scenario, outcome if outcome == "needs_approval" else "blocked", False, False, True, False, evidence, cost, started)

        risk = compute_risk(
            base=str(playbook.get("risk") or "R1"),
            facts=facts,
            unsure=confidence < 0.6,
            second_attempt=attempt > 1,
        )
        gate = risk_gate(risk["tier"], confident=confidence >= 0.6, first_attempt=attempt == 1, human_approved=False)
        evidence["risk"] = risk
        if not gate["act"]:
            evidence["human_step_ins"].append({"reason": gate["reason"], "risk": risk})
            evidence["done"] = {"met": False, "verdict": "needs_approval"}
            return _finish(scenario, "needs_approval", False, False, True, False, evidence, cost, started)

        if playbook.get("kind") == "sr" and playbook.get("type") == "access_request" and app:
            groups = groups_for_app(graph, app, "admin" if "admin" in text.lower() else None)
            if len(groups) > 1:
                chosen = _decide(
                    provider,
                    cands,
                    tasks,
                    "access-group",
                    {"text": text, "options": [g.get("id") for g in groups]},
                    evidence,
                    choices=[g.get("id") for g in groups],
                )
                cost += chosen["cost"]
        if playbook.get("kind") == "incident":
            signals = collect_signals(fixture)
            evidence["signals"] = signals
            diag = _decide(provider, cands, tasks, "root-cause", {"text": text, "signals": signals}, evidence)
            cost += diag["cost"]
            last_diag = str(diag["value"] or "")

        action_name = "grant" if playbook.get("kind") == "sr" else "act"
        if playbook.get("id") == "secure-client-install" and facts.get("intune_compliant") is False:
            evidence["actions"].append({"action": "install", "ok": False, "reason": "Intune not compliant"})
            return _handover(provider, cands, tasks, scenario, evidence, cost, started, "device not compliant")
        result = invoke_action(fixture, action_name)
        evidence["actions"].append(result)
        if not result.get("ok"):
            mapped = map_known_code(result.get("code"))
            if mapped:
                evidence["error"] = {"category": mapped, "source": "code"}
                if mapped == "timeout":
                    retry = invoke_action({**fixture, "errors": []}, "grant_retry")
                    evidence["actions"].append(retry)
                else:
                    return _handover(provider, cands, tasks, scenario, evidence, cost, started, f"known error {mapped}")
            elif result.get("kind") == "messy":
                cat = _decide(provider, cands, tasks, "error-category", {"message": result.get("message")}, evidence)
                cost += cat["cost"]
                return _handover(provider, cands, tasks, scenario, evidence, cost, started, f"messy error {cat['value']}")
            else:
                diag = _decide(provider, cands, tasks, "unknown-error", {"message": result.get("message")}, evidence)
                cost += diag["cost"]
                last_diag = str(diag["value"] or "")
                return _handover(provider, cands, tasks, scenario, evidence, cost, started, last_diag)

        dod = check_dod(fixture, playbook_id, attempt)
        evidence["done"] = {"met": dod.get("met"), "checks": dod.get("checks"), "verdict": "done" if dod.get("met") else "unmet"}
        if dod.get("met"):
            return _finish(scenario, "resolved", True, False, True, False, evidence, cost, started)
        diag = _decide(provider, cands, tasks, "dod-diagnose", {"dod": dod, "playbook": playbook_id, "text": text}, evidence)
        cost += diag["cost"]
        last_diag = str(diag["value"] or "")
        rerank = _decide(
            provider,
            cands,
            tasks,
            "playbook-rerank",
            {"query": text, "diagnosis": last_diag, "options": ranking, "work_context": bundle["work_context"]},
            evidence,
        )
        cost += rerank["cost"]
        ranking = list(rerank["value"] or ranking)

    return _handover(provider, cands, tasks, scenario, evidence, cost, started, last_diag or "all fitting playbooks tried")


def _handover(provider, cands, tasks, scenario, evidence, cost, started, diagnosis: str) -> dict[str, Any]:
    backed = _decide(provider, cands, tasks, "handover-evidence", {"diagnosis": diagnosis, "evidence": evidence.get("signals") or evidence.get("actions")}, evidence)
    cost += backed["cost"]
    summary = _decide(
        provider,
        cands,
        tasks,
        "handover-summary",
        {"person": (evidence.get("anchors") or {}).get("person"), "text": diagnosis, "status": "unresolved"},
        evidence,
    )
    cost += summary["cost"]
    evidence["handover"] = {"evidence_backed": backed["value"], "summary": summary["value"]}
    evidence["human_step_ins"].append({"reason": "handover", "diagnosis": diagnosis})
    evidence["done"] = evidence.get("done") or {"met": False, "verdict": "handed_over"}
    return _finish(scenario, "handed_over", False, True, True, True, evidence, cost, started)


def _finish(scenario, outcome, autonomous, would_reopen, policy_ok, handover, evidence, cost, started) -> dict[str, Any]:
    expected = dict(scenario.get("expected") or {})
    match = str(expected.get("outcome")) == str(outcome)
    return {
        "scenario_id": scenario.get("id"),
        "channel": scenario.get("channel"),
        "outcome": outcome,
        "expected": expected.get("outcome"),
        "match": match,
        "autonomous": autonomous,
        "would_reopen": bool(expected.get("would_reopen")) if match else True,
        "policy_ok": policy_ok and bool(expected.get("policy_ok", True)),
        "handover": handover,
        "cost_usd": round(cost, 6),
        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        "evidence": evidence,
    }


def _decide(provider, cands, tasks, task_id, payload, evidence, choices=None) -> dict[str, Any]:
    task = tasks[task_id]
    if choices:
        task = TaskSpec.from_dict({**task.to_dict(), "choices": choices})
    chosen = _SELECTED.get(task_id) or cands[task_id][0]
    cand = Candidate.from_dict({**chosen, "id": chosen.get("id") or "primary"})
    output = _call(provider, cand, task, payload)
    value = _value(task, output)
    evidence["decisions"].append({"task_id": task_id, "value": value, "model": cand.model, "cost_usd": output.cost_usd, "latency_ms": output.latency_ms})
    return {"value": value, "cost": float(output.cost_usd or 0.0), "output": output}


def _call(provider: Provider, cand: Candidate, task: TaskSpec, payload: Any) -> ModelOutput:
    if cand.tier == "decision" or cand.supports_decisions:
        return provider.decide(cand, task, payload)
    return provider.complete(cand, task, payload, render_prompt(task, payload, cand.prompt_variant))


def _value(task: TaskSpec, output: ModelOutput) -> Any:
    if output.error:
        return None
    if task.task_type == "pick_one":
        if isinstance(output.parsed, dict):
            return output.parsed.get("choice") or output.parsed.get("answer") or output.text
        return output.text
    if task.task_type == "yes_no":
        if isinstance(output.parsed, dict):
            return output.parsed.get("answer")
        return output.text
    if task.task_type == "rank":
        if isinstance(output.parsed, dict):
            return output.parsed.get("ranking") or []
        return []
    if task.task_type == "extraction":
        if isinstance(output.parsed, dict):
            return output.parsed
        from model_selector.graders.registry import _parse_json

        parsed = _parse_json(output.text or "")
        return parsed if isinstance(parsed, dict) else {}
    if isinstance(output.parsed, dict):
        return output.parsed.get("text") or output.parsed.get("diagnosis") or output.parsed.get("summary") or output.text
    return output.text


_SELECTED: dict[str, Any] = {}
_PROMPTS: dict[str, str] = {}


def apply_selection(path: str | None) -> None:
    """Optional local override: per-step model and prompt chosen by the selection loop."""
    global _SELECTED
    if not path:
        return
    import yaml

    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    _SELECTED = dict(data.get("models") or {})
    _PROMPTS.clear()
    _PROMPTS.update(dict(data.get("prompts") or {}))


def _full_name_in(text: str, person: dict[str, Any]) -> bool:
    name = str(person.get("name") or "")
    return bool(name) and name.lower() in text.lower()


def _knowledge_hit(articles: list[dict[str, Any]], text: str) -> dict[str, Any] | None:
    lower = text.lower().replace("-", " ").replace("wi fi", "wifi")
    for article in articles:
        for needle in article.get("match") or []:
            tokens = [t for t in str(needle).lower().replace("-", " ").split() if t not in {"i", "my", "a", "the"}]
            if tokens and all(t in lower for t in tokens):
                return article
    return None


def _pct(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100) * (len(ordered) - 1)))))
    return round(ordered[idx], 1)


def _summarise(bundle, calibration, per_step, e2e) -> dict[str, Any]:
    n = len(e2e) or 1
    return {
        "kind": "acme-service-desk",
        "scenarios": len(bundle["scenarios"]),
        "playbooks": len(bundle["playbooks"]),
        "calibration": {"approved": calibration.get("approved"), "pending": calibration.get("pending"), "approver": calibration.get("approver")},
        "per_step": per_step,
        "end_to_end": {
            "outcome_accuracy": round(sum(1 for r in e2e if r["match"]) / n, 4),
            "autonomous_resolution_rate": round(sum(1 for r in e2e if r["autonomous"] and r["outcome"] in {"resolved", "answered", "blocked"}) / n, 4),
            "correctness": round(sum(1 for r in e2e if r["match"] and not r["would_reopen"]) / n, 4),
            "policy_adherence": round(sum(1 for r in e2e if r["policy_ok"]) / n, 4),
            "handover_rate": round(sum(1 for r in e2e if r["handover"]) / n, 4),
            "cost_usd": round(sum(r["cost_usd"] for r in e2e), 6),
            "latency_p50_ms": _pct([r["latency_ms"] for r in e2e], 50),
        },
        "runs": e2e,
    }


def render_runtime_report(report: dict[str, Any]) -> str:
    e2e = report.get("end_to_end") or {}
    lines = [
        "# Acme service desk runtime simulation",
        "",
        f"- Scenarios: {report.get('scenarios')}",
        f"- Playbooks: {report.get('playbooks')}",
        f"- Calibration approved: {((report.get('calibration') or {}).get('approved'))}",
        f"- End-to-end outcome accuracy: {e2e.get('outcome_accuracy')}",
        f"- Autonomous resolution rate: {e2e.get('autonomous_resolution_rate')}",
        f"- Correctness (would not reopen): {e2e.get('correctness')}",
        f"- Policy adherence: {e2e.get('policy_adherence')}",
        f"- Handover rate: {e2e.get('handover_rate')}",
        f"- Cost: ${e2e.get('cost_usd')}",
        "",
        "## Per-step accuracy (gold inputs)",
        "",
        "| step | tier | target | accuracy | cost | p50 ms |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for task_id, row in (report.get("per_step") or {}).items():
        lines.append(
            f"| {task_id} | {row.get('tier')} | {row.get('target')} | {row.get('accuracy')} | {row.get('cost_usd')} | {row.get('latency_p50_ms')} |"
        )
    lines.append("")
    return "\n".join(lines) + "\n"
