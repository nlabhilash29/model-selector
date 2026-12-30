"""Markdown + static HTML reports."""

from __future__ import annotations

import sys

import html
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def write_report(out_dir: Path, run: dict[str, Any], *, title: str = "model-selector report") -> dict[str, str]:
    from model_selector.privacy import restrict_dir, restrict_file

    restrict_dir(out_dir)
    if any(row.get("outputs") for row in run.get("results") or []):
        run["check_cases"] = suspect_cases(run)
        for note in run["check_cases"]:
            print(f"Check this test case: {_suspect_text(note)}", file=sys.stderr)
    md = render_markdown(run, title=title)
    page = render_html(run, title=title)
    md_path = out_dir / "report.md"
    html_path = out_dir / "report.html"
    md_path.write_text(md, encoding="utf-8")
    html_path.write_text(page, encoding="utf-8")
    run_path = out_dir / "run.json"
    run_path.write_text(json.dumps(_public_run(run), indent=2, default=str), encoding="utf-8")
    restrict_file(md_path)
    restrict_file(html_path)
    restrict_file(run_path)
    return {"markdown": str(md_path), "html": str(html_path)}


_MAX_LABEL_CHARS = 60


def _answer_label(answer: Any, labels: set[str]) -> str | None:
    """The one known label an answer names, if it names exactly one."""
    text = str(answer or "").lower()
    found = [label for label in labels if re.search(rf"(?<![a-z0-9_]){re.escape(label.lower())}(?![a-z0-9_])", text)]
    return found[0] if len(found) == 1 else None


def suspect_cases(run: dict[str, Any]) -> list[dict[str, str]]:
    """Cases where every model gave the same answer and it was not the expected one.

    That usually means the expected answer is wrong. Nothing is changed or rescored.
    """
    by_step: dict[str, list[dict[str, Any]]] = {}
    for row in run.get("results") or []:
        by_step.setdefault(str(row.get("task_id") or ""), []).append(row)
    notes = []
    for step, rows in by_step.items():
        outputs = [(str(row.get("candidate_id")), item) for row in rows for item in row.get("outputs") or []]
        expected = [item.get("expected") for _, item in outputs]
        labels = {value.strip() for value in expected if isinstance(value, str) and 0 < len(value.strip()) <= _MAX_LABEL_CHARS}
        if len(labels) < 2:
            continue
        cases: dict[str, list[tuple[str, dict[str, Any]]]] = {}
        for model, item in outputs:
            cases.setdefault(str(item.get("case_id")), []).append((model, item))
        for case_id, answers in cases.items():
            want = str(answers[0][1].get("expected") or "").strip()
            said = {_answer_label(item.get("answer"), labels) for _, item in answers}
            models = {model for model, _ in answers}
            if len(models) < 2 or len(said) != 1 or any(item.get("passed") or item.get("error") for _, item in answers):
                continue
            got = next(iter(said))
            if got and want and got != want:
                notes.append({"step": step, "case": case_id, "expected": want, "answered": got, "models": str(len(models))})
    return notes


def _suspect_text(note: dict[str, str]) -> str:
    return (
        f"{note['step']}, case {note['case']}: it expects \"{note['expected']}\", "
        f"but all {note['models']} models answered \"{note['answered']}\". The expected answer may be wrong."
    )


def _target_header_md(run: dict[str, Any]) -> list[str]:
    targets = run.get("targets") or {}
    default = targets.get("default") or {}
    steps = targets.get("steps") or {}
    budget = run.get("test_budget_usd")
    if budget is None:
        budget = (run.get("budget") or {}).get("cap_usd")
    per_run = run.get("per_run_cost_limit_usd")
    lines = [
        "## Targets and cost",
        "",
        f"- Test budget: ${float(budget):.4f}" if budget is not None else "- Test budget: not set",
        (
            f"- Production cost limit per agent run: ${float(per_run):.4f}"
            if per_run is not None
            else "- Production cost limit per agent run: none"
        ),
        (
            f"- Global targets: accuracy {default.get('accuracy', 'not set')}, "
            f"speed {default.get('latency_ms', 'not set')} ms"
        ),
    ]
    if steps:
        lines.append("- Per-step overrides:")
        for step_id, row in steps.items():
            lines.append(
                f"  - {step_id}: accuracy {row.get('accuracy', default.get('accuracy'))}, "
                f"speed {row.get('latency_ms', default.get('latency_ms'))} ms"
            )
    else:
        lines.append("- Per-step overrides: none")
    run_cost = run.get("run_cost") or {}
    if run_cost.get("message"):
        lines.append(f"- Agent-run cost: {run_cost.get('message')}")
        if run_cost.get("fits") is False:
            for option in run_cost.get("closest") or []:
                lines.append(f"  - Closest combination: ${float(option.get('estimated_usd') or 0):.6f}")
    lines.append("")
    return lines


def render_markdown(run: dict[str, Any], *, title: str) -> str:
    lines = [
        f"# {title}",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
    ]
    lines += _target_header_md(run)
    budget = run.get("budget") or {}
    if budget:
        lines += [
            "## Budget",
            "",
            f"- Estimated: ${budget.get('estimated_usd', 0):.4f}",
            f"- Raw estimate: ${budget.get('raw_estimated_usd', budget.get('estimated_usd', 0)):.4f}",
            f"- Extra room added to the estimate: ${budget.get('margin_usd', 0):.4f}",
            f"- Cap: ${budget.get('cap_usd', 0):.4f}",
            f"- Spent: {_money(budget.get('spent_usd', 0))}"
            + (f" ({budget.get('cost_source')})" if budget.get("cost_source") else ""),
            f"- Planned calls: {budget.get('n_calls', 0)}",
            "",
        ]
    skipped = run.get("skipped_tasks") or []
    if skipped:
        lines += ["## Skipped steps", "", "These steps were removed from the test plan and were not run:", ""]
        for task_id in skipped:
            lines.append(f"- `{task_id}`")
        lines.append("")
    if run.get("not_tested"):
        lines += ["## Not tested", "", "This report is incomplete. These steps have no result, or only part of one:", ""]
        lines += [f"- {row['step']}: {row['reason']}." for row in run["not_tested"]]
        lines.append("")
    if run.get("check_cases"):
        lines += ["## Check these test cases", "", "Fix any wrong expected answer, then run again. The scores below still count them.", ""]
        lines += [f"- {_suspect_text(note)}" for note in run["check_cases"]]
        lines.append("")
    lines += ["## Results", ""]
    warning = few_cases_warning(run.get("decisions") or [])
    if warning:
        lines += [f"**{warning}**", ""]
    ranking = run.get("ranking") or {}
    if ranking:
        lines.append(f"Chosen priority: {ranking.get('priority')}.")
        limits = ranking.get("limits") or {}
        if isinstance(limits, dict) and limits:
            bits = []
            for key, value in limits.items():
                label = {"accuracy": "accuracy", "cost": "cost", "latency": "speed"}.get(str(key), str(key))
                need = "must meet" if str(value) in {"hard", "must_meet"} else "preferred"
                bits.append(f"{label} is {need}")
            lines.append("Targets: " + "; ".join(bits) + ".")
        lines.append(
            "Must meet: a model that misses this is ruled out. "
            "Preferred: a model that misses this can still be picked; the report flags the miss."
        )
        lines.append("")
    for task in run.get("decisions") or []:
        evidence = task.get("evidence") or {}
        lines.append(
            f"- {task.get('group_name') or task.get('task_id')}: accuracy target {evidence.get('quality_bar', task.get('accuracy_target', 'not set'))}, "
            f"speed target {evidence.get('latency_budget_ms', task.get('max_latency_ms', 'not set'))} ms"
        )
    lines.append("")
    if run.get("scenario_tables"):
        lines += _scenario_tables(run.get("scenario_tables") or [])
    else:
        lines += _results_table(run.get("decisions") or [])
    lines += ["## Decisions", ""]
    for task in run.get("decisions") or []:
        pick = task.get("pick") or {}
        fallback = task.get("fallback") or {}
        evidence = task.get("evidence") or {}
        from model_selector.call_groups import agent_suffix

        title = str(task.get("group_name") or task.get("name") or task.get("task_id"))
        agents = list(task.get("agents") or [])
        heading = agent_suffix(agents, width=80, prefix=f"### {title}") if len(agents) > 1 else [f"### {title}"]
        lines += heading + [""]
        if len(agents) > 1:
            for override in task.get("agent_overrides") or []:
                lines.append(f"- For {override.get('agent')}, {override.get('model')} scores better.")
            if task.get("agent_overrides"):
                lines.append("")
        evidence_targets = task.get("evidence") or {}
        lines += [
            f"- Accuracy target: {evidence_targets.get('quality_bar', task.get('accuracy_target', 'not set'))}",
            f"- Speed target: {evidence_targets.get('latency_budget_ms', task.get('max_latency_ms', 'not set'))} ms",
            "",
        ]
        if (task.get("evidence") or {}).get("not_tested"):
            lines.append("- **Pick:** Not tested")
        elif (task.get("evidence") or {}).get("too_few_cases"):
            lines.append("- **Pick:** Not enough test cases")
        elif not pick.get("model") and _answers_varied(task):
            lines.append("- **Pick:** Not picked: answers varied")
        elif task.get("message") == "No model meets the target yet" or not pick.get("model"):
            closest = task.get("closest") or (task.get("evidence") or {}).get("closest") or {}
            best = closest.get("quality")
            lines += [
                "- **Pick:** No model met the target",
                f"- **Best score reached:** {best if best is not None else 'none'}",
            ]
        else:
            secondary = plain_model_name(fallback.get("model")) if fallback.get("model") else "No second model met your targets"
            lines += [
                f"- **Pick:** {plain_model_name(pick.get('model'), pick.get('tier'))}",
                f"- **Secondary model:** {secondary}",
            ]
        lines += [
            f"- **Why:** {plain_report_text(task.get('why'))}",
        ]
        pick_reasons = _pick_reasons(task, pick)
        for reason in pick_reasons:
            lines.append(f"- **Suggested because:** {reason}")
        if pick.get("model"):
            lines += [
                f"- **Score:** {evidence.get('pick_quality')}",
                f"- **Cost:** {_money(evidence.get('pick_cost_usd'))}",
                f"- **Typical time:** {evidence.get('pick_latency_p50_ms')} ms",
            ]
        if evidence.get("pick_error_rate"):
            lines.append("- **Failed calls:** some calls failed.")
        if task.get("synthetic_only"):
            lines.append("- **Honesty:** scores rest only on synthetic or example data.")
        if evidence.get("constant_expected"):
            lines.append("- **Honesty:** " + str(evidence.get("score_note") or "Every case has the same expected answer. The score may not reflect model quality."))
        if task.get("code_recommended"):
            lines.append("- **Code:** this step is a candidate for a deterministic rule.")
        snippet = _plain_snippet(task.get("config_snippet") or "")
        if snippet:
            lines += ["", "```yaml", snippet, "```", ""]
        cands = evidence.get("candidates") or []
        if cands:
            lines += [
                "| Model | Score | Cases scored | Failed calls | Cost | Typical ms | Met the target |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
            for c in cands:
                scored = c.get("n_scored") or c.get("n_cases") or 0
                failed = c.get("n_errors") or 0
                note = "yes" if c.get("clears_bar") else "no"
                if c.get("pruned"):
                    note = f"no; stopped after {scored} cases"
                lines.append(
                    f"| {plain_model_name(c.get('model') or c.get('candidate_id'))} | {c.get('quality')} | {scored} | "
                    f"{failed} | {_money(c.get('cost_usd'))} | {c.get('latency_p50_ms')} | {note} |"
                )
            for c in cands:
                note = _empty_answers_note(c)
                if note:
                    lines.append(f"- {note}")
                failures = _failed_calls_note(c)
                if failures:
                    lines.append(f"- {failures}")
            lines.append("")
            lines.append("Each model's answers and scores are saved in answers.json.")
            lines.append("")
        tested = task.get("tested_with") or []
        if tested:
            lines.append("What we tested with")
            lines.append("")
            for case in tested:
                lines.append(f"- Input: {_plain_case_value(case.get('input'))}")
                lines.append(f"  Expected: {_plain_case_value(case.get('expected'))}")
                lines.append(f"  From: {case.get('from')}")
                step_title = str(task.get("group_name") or task.get("name") or "")
                for answer in case.get("answers") or []:
                    label = plain_answer_label(answer.get("model"), step_title)
                    lines.append(f"  {label}: {_plain_case_value(answer.get('answer'))}")
            lines.append("")
    return "\n".join(lines) + "\n"


_PLAIN_NAMES = {
    "openai/gpt-4o-mini": "GPT-4o mini",
    "openai/gpt-4o": "GPT-4o",
    "openai/gpt-4.1": "GPT-4.1",
    "anthropic/claude-haiku-4.5": "Claude Haiku 4.5",
    "anthropic/claude-sonnet-4.6": "Claude Sonnet 4.6",
    "liquid/d1.3": "Liquid D1.3",
    "mock-code": "Simple rules (no AI)",
    "code": "Simple rules (no AI)",
    "mock-small": "Mock small model",
    "mock-decision": "Mock decision model",
    "mock-frontier": "Mock frontier model",
}


def _money(value: Any) -> str:
    try:
        amount = float(value or 0.0)
    except (TypeError, ValueError):
        return "$0.00"
    if amount == 0:
        return "$0.00"
    if abs(amount) < 0.01:
        text = f"{amount:.8f}".rstrip("0")
        return "$" + text
    return f"${amount:.4f}"


def _plain_case_value(value: Any) -> str:
    """One line, so a heading or table inside a model's answer cannot reshape the report."""
    return " ".join(_case_text(value).split())


def _case_text(value: Any) -> str:
    if isinstance(value, dict):
        parts = []
        for key, item in value.items():
            if key == "prompt":
                continue
            parts.append(f"{key}: {_plain_case_value(item)}")
        return "; ".join(parts) if parts else json.dumps(value, ensure_ascii=False)
    if isinstance(value, list):
        return ", ".join(_plain_case_value(item) for item in value)
    return str(value if value is not None else "")


def _plain_snippet(snippet: str) -> str:
    kept = []
    for line in str(snippet or "").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.endswith(": None") or stripped.endswith(": none") or stripped.endswith(": null"):
            continue
        if stripped.startswith("handover_to_human:"):
            if stripped.endswith("true"):
                kept.append("handover: send this step to a person when no model fits")
            continue
        if stripped.startswith("model: decision-") or stripped.startswith("fallback: decision-"):
            key, value = stripped.split(":", 1)
            kept.append(f"{key}: {plain_model_name(value.strip())}")
            continue
        kept.append(line)
    return "\n".join(kept)


def plain_step_name(task_id: str) -> str:
    import re

    text = str(task_id or "")
    if re.fullmatch(r"group_\d+", text):
        return f"Step {text.split('_', 1)[1]}"
    text = text.replace("_", " ").replace("-", " ")
    parts = text.split()
    if parts and parts[0] == "step" and len(parts) > 1 and parts[1].isdigit():
        return f"Step {parts[1]}: {' '.join(parts[2:]).capitalize()}"
    return text[:1].upper() + text[1:] if text else "step"


def plain_answer_label(model: Any, step_name: str | None = None) -> str:
    display = plain_model_name(model)
    step = str(step_name or "").strip()
    if step and not re.fullmatch(r"group_\d+", step):
        return f"{step}, {display}"
    return display


def plain_model_name(model: Any, tier: Any = None, provider: Any = None) -> str:
    if tier == "code" or str(model or "") in {"code", "mock-code"}:
        return "Simple rules (no AI)"
    text = str(model or "").strip()
    if ":" in text and not text.startswith("http"):
        text = text.split(":", 1)[-1]
    if not text or text in {"None", "none"}:
        return "No model"
    from model_selector.display_names import display_name_for_model, finalize_display_name

    mapped = _PLAIN_NAMES.get(text) or _catalog_names().get(text) or _catalog_names().get(text.split(":", 1)[-1])
    if mapped:
        return finalize_display_name(mapped)
    try:
        gateway_label = display_name_for_model(text, str(provider) if provider else None, tier=tier)
        if gateway_label:
            return gateway_label
    except Exception:  # nosec B110
        pass
    if text in {"code", "mock-code"}:
        return "Simple rules (no AI)"
    if text.startswith("decision-"):
        return finalize_display_name(text.split("-", 1)[-1].replace("-", " ").title())
    return finalize_display_name(prettify_model_slug(text))


def plain_report_text(text: Any) -> str:
    raw = str(text or "")
    for slug, name in sorted(_catalog_names().items(), key=lambda item: len(item[0]), reverse=True):
        raw = raw.replace(slug, name)
    return raw


def _catalog_names() -> dict[str, str]:
    names = {
        "decision-clef": "Clef Flash",
        "cloudflare/clef-flash": "Clef Flash",
        "decision-liquid": "Liquid D1.3",
        "liquid/d1.3": "Liquid D1.3",
        "decision-mercury": "Mercury Decide",
        "inception/mercury-decide": "Mercury Decide",
    }
    try:
        from model_selector.catalog.load import load_catalog

        for row in load_catalog(live=False).get("models") or []:
            ident = str(row.get("id") or "")
            model = str(row.get("model") or "")
            label = names.get(ident) or names.get(model) or plain_model_name_fallback(model or ident)
            if ident:
                names[ident] = label
            if model:
                names[model] = label
    except Exception:
        return names
    return names


def plain_model_name_fallback(model: str) -> str:
    return prettify_model_slug(model) or "No model"


def prettify_model_slug(model: str) -> str:
    import re

    text = str(model or "").strip()
    if not text:
        return "No model"
    if ":" in text and not text.startswith("http"):
        text = text.split(":", 1)[-1]
    if "/" in text:
        text = text.split("/", 1)[1]
    date_tail = re.compile(r"-(?:\d{4}|\d{3,4})$")
    while date_tail.search(text):
        text = date_tail.sub("", text)
    tokens = re.split(r"[-_]+", text)
    titled: list[str] = []
    for raw in tokens:
        if not raw:
            continue
        low = raw.lower()
        if re.fullmatch(r"v\d+(\.\d+)*", low):
            titled.append(raw[0].upper() + raw[1:])
            continue
        if re.fullmatch(r"\d+b", low):
            titled.append(f"{raw[:-1].upper()}B")
            continue
        if re.fullmatch(r"\d+(\.\d+)*b", low):
            titled.append(raw[:-1].upper() + "B")
            continue
        if low == "deepseek":
            titled.append("DeepSeek")
            continue
        if low in {"ministral", "qwen", "mistral", "gemini", "claude", "gpt"}:
            titled.append(raw[:1].upper() + raw[1:])
            continue
        if low in {"flash", "turbo", "mini", "pro", "lite", "nano", "max"}:
            titled.append(raw.capitalize())
            continue
        if any(ch.isdigit() for ch in raw) and any(ch.isalpha() for ch in raw):
            titled.append(raw[:1].upper() + raw[1:])
            continue
        titled.append(raw[:1].upper() + raw[1:] if raw.islower() else raw)
    from model_selector.display_names import finalize_display_name

    return finalize_display_name(" ".join(titled).strip() or "No model")


def _scenario_tables(tables: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    for table in tables:
        lines += [
            f"### {table.get('scenario_type')}",
            "",
            *([f"Request under test: \"{table.get('request')}\"", ""] if table.get("request") else []),
            "| Step | Models suggested and tested | Primary model | Reason | Secondary model | Reason |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for row in table.get("steps") or []:
            decision = dict(row.get("decision") or {})
            measured = (decision.get("pick") or {})
            tested_model = bool(measured.get("model")) and measured.get("tier") != "code" and not decision.get("code_recommended")
            if row.get("handling") == "code" and tested_model:
                decision["why"] = (
                    f"{decision.get('why') or ''} This step looks like a fixed rule, so it may not need a model."
                ).strip()
                decision["task_id"] = row.get("step")
            elif row.get("handling") == "code":
                decision = {
                    "task_id": row.get("step"),
                    "pick": {"tier": "code", "model": "code"},
                    "code_recommended": True,
                    "evidence": {},
                    "why": "This step follows a fixed rule, so no model is needed.",
                }
            elif not decision:
                decision = {
                    "task_id": row.get("task_id") or row.get("step"),
                    "pick": {},
                    "evidence": {},
                    "why": "No measured decision was recorded for this step.",
                }
            else:
                decision["task_id"] = row.get("step")
                decision["group_name"] = row.get("step")
            rendered = _results_table([decision])
            lines.append(rendered[2])
        lines.append("")
    return lines


def _answers_varied(task: dict[str, Any]) -> bool:
    return "between repeats" in str(task.get("why") or "")


_FEW_CASES = 3


def few_cases_warning(decisions: list[dict[str, Any]]) -> str | None:
    """Say so when a pick rests on one or two examples."""
    # Per step, the most any model was scored on: one that is clearly failing is stopped early.
    counts = [
        most
        for task in decisions
        if not (task.get("evidence") or {}).get("too_few_cases")
        and (most := max((int(row.get("n_cases") or 0) for row in (task.get("evidence") or {}).get("candidates") or []), default=0))
    ]
    if not counts or min(counts) >= _FEW_CASES:
        return None
    fewest = min(counts)
    word = "test case" if fewest == 1 else "test cases"
    return f"Early result: some steps were scored on only {fewest} {word}. Treat those picks as a first look and run again with more."


def _results_table(decisions: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| Step | Models suggested and tested | Primary model | Reason | Secondary model | Reason |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for task in decisions:
        pick = task.get("pick") or {}
        fallback = task.get("fallback") or {}
        evidence = task.get("evidence") or {}
        tested = []
        for row in evidence.get("candidates") or []:
            model = row.get("model") or row.get("candidate_id")
            score = row.get("quality")
            label = plain_model_name(model, row.get("tier"))
            tested.append(f"{label} ({score})" if score is not None else label)
        code_step = pick.get("tier") == "code" or task.get("code_recommended")
        if code_step:
            primary = "Simple rules (no AI)"
            reason = "This step follows a fixed rule, so no model is needed."
            secondary = "None"
            secondary_reason = "There is no model decision at this step."
        elif evidence.get("not_tested"):
            primary = "Not tested"
            reason = "There are no test cases for this step."
            secondary = "None"
            secondary_reason = "Add test cases, then run again."
        elif evidence.get("too_few_cases"):
            primary = "Not enough test cases"
            reason = plain_report_text(task.get("why"))
            secondary = "None"
            secondary_reason = "Add test cases, then run again."
        elif not pick.get("model") and _answers_varied(task):
            best = (evidence.get("closest") or task.get("closest") or {}).get("quality")
            primary = "Not picked: answers varied"
            score = f"Best score {best}" if best is not None else "A model scored well"
            reason = f"{score}, but its answers changed between repeats."
            secondary = "None"
            secondary_reason = "Check the answers in answers.json before choosing."
        elif not pick.get("model"):
            closest = evidence.get("closest") or task.get("closest") or {}
            closest_name = plain_model_name(closest.get("model") or closest.get("candidate_id"))
            primary = "No model met the target"
            best = closest.get("quality")
            reason = f"Best score reached: {best}." if best is not None else "No score was recorded."
            secondary = "No second model met your targets"
            secondary_reason = "No other model met the target either."
        else:
            primary = plain_model_name(pick.get("model"), pick.get("tier"))
            reason = plain_report_text(task.get("why") or "It met the accuracy target.")
            if evidence.get("slower_than_limit") and "slower than" not in reason:
                limit = evidence.get("latency_budget_ms") or task.get("max_latency_ms")
                reason += f" It is slower than the {limit} ms limit."
            secondary = plain_model_name(fallback.get("model"), fallback.get("tier")) if fallback.get("model") else "No second model met your targets"
            secondary_reason = "Use this model if the primary model is unavailable." if fallback.get("model") else "No second model met your targets."
        lines.append(
            "| "
            + " | ".join(
                [
                    str(task.get("group_name") or task.get("name") or task.get("task_id") or ""),
                    ", ".join(tested) or "None",
                    primary,
                    reason.replace("|", "/"),
                    secondary,
                    secondary_reason.replace("|", "/"),
                ]
            )
            + " |"
        )
    lines.append("")
    return lines


def _html_results(decisions: list[dict[str, Any]]) -> str:
    targets = []
    for task in decisions:
        evidence = task.get("evidence") or {}
        targets.append(
            "<li>"
            + html.escape(str(task.get("task_id")))
            + ": accuracy target "
            + html.escape(str(evidence.get("quality_bar", task.get("accuracy_target", "not set"))))
            + ", speed target "
            + html.escape(str(evidence.get("latency_budget_ms", task.get("max_latency_ms", "not set"))))
            + " ms</li>"
        )
    rows = []
    for line in _results_table(decisions)[2:-1]:
        cells = [html.escape(cell.strip()) for cell in line.strip("|").split("|")]
        rows.append("<tr>" + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>")
    return (
        "<h2>Results</h2><ul>"
        + "".join(targets)
        + "</ul><table><thead><tr>"
        + "<th>Step</th><th>Models suggested and tested</th><th>Primary model</th><th>Reason</th>"
        + "<th>Secondary model</th><th>Reason</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )


def _tested_with_html(task: dict[str, Any]) -> str:
    tested = task.get("tested_with") or []
    if not tested:
        return ""
    rows = []
    for case in tested:
        step_title = str(task.get("group_name") or task.get("name") or "")
        answers = "".join(
            f"<li>{html.escape(plain_answer_label(answer.get('model'), step_title))}: {html.escape(str(answer.get('answer')))}</li>"
            for answer in case.get("answers") or []
        )
        rows.append(
            "<li>"
            f"<p>Input: {html.escape(_plain_case_value(case.get('input')))}</p>"
            f"<p>Expected: {html.escape(_plain_case_value(case.get('expected')))}</p>"
            f"<p>From: {html.escape(str(case.get('from')))}</p>"
            f"<ul>{answers}</ul>"
            "</li>"
        )
    return "<h3>What we tested with</h3><ul>" + "".join(rows) + "</ul>"


def _html_call_problems(candidates: list[dict[str, Any]]) -> str:
    notes = [note for row in candidates for note in (_empty_answers_note(row), _failed_calls_note(row)) if note]
    return "".join(f"<p class='why'>{html.escape(note.replace('**', ''))}</p>" for note in notes)


def _html_not_tested(run: dict[str, Any]) -> str:
    rows = run.get("not_tested") or []
    if not rows:
        return ""
    items = "".join(f"<li>{html.escape(str(row['step']))}: {html.escape(str(row['reason']))}.</li>" for row in rows)
    return f"<section class='card'><h2>Not tested: this report is incomplete</h2><ul>{items}</ul></section>"


def _html_check_cases(run: dict[str, Any]) -> str:
    notes = run.get("check_cases") or []
    if not notes:
        return ""
    items = "".join(f"<li>{html.escape(_suspect_text(note))}</li>" for note in notes)
    return f"<section class='card'><h2>Check these test cases</h2><ul>{items}</ul></section>"


def render_html(run: dict[str, Any], *, title: str) -> str:
    header = "".join(f"<p>{html.escape(line)}</p>" for line in _target_header_md(run) if line and not line.startswith("#"))
    header += (
        '<p><span title="Must meet: a model that misses this is ruled out. '
        'Preferred: a model that misses this can still be picked; the report flags the miss.">'
        "Must meet / Preferred</span></p>"
    )
    cards = []
    for task in run.get("decisions") or []:
        pick = task.get("pick") or {}
        fallback = task.get("fallback") or {}
        evidence = task.get("evidence") or {}
        flags = []
        if task.get("synthetic_only"):
            flags.append('<span class="flag">synthetic-only scores</span>')
        if task.get("code_recommended"):
            flags.append('<span class="flag code">consider code</span>')
        rows = []
        for c in evidence.get("candidates") or []:
            cls = "win" if c.get("candidate_id") == pick.get("candidate_id") else ""
            rows.append(
                "<tr class='{cls}'><td>{cid}</td><td>{q}</td><td>{pk}</td><td>{er}</td><td>{cost}</td>"
                "<td>{p50}</td><td>{p95}</td><td>{bar}</td><td>{pr}</td></tr>".format(
                    cls=cls,
                    cid=html.escape(str(c.get("candidate_id"))),
                    q=c.get("quality"),
                    pk=c.get("pass_hat_k"),
                    er=c.get("error_rate", (c.get("metrics") or {}).get("error_rate", 0)),
                    cost=c.get("cost_usd"),
                    p50=c.get("latency_p50_ms"),
                    p95=c.get("latency_p95_ms"),
                    bar=c.get("clears_bar"),
                    pr=c.get("pruned"),
                )
            )
        sweep = ""
        metrics = evidence.get("metrics") or {}
        if metrics.get("threshold_sweep"):
            sweep_rows = "".join(
                f"<tr><td>{r['threshold']}</td><td>{r['coverage']}</td>"
                f"<td>{r['accuracy_when_kept']}</td><td>{r['fallback_rate']}</td></tr>"
                for r in metrics["threshold_sweep"]
            )
            sweep = (
                "<h4>Confidence fallback sweep</h4>"
                "<table><thead><tr><th>threshold</th><th>coverage</th>"
                "<th>accuracy when kept</th><th>fallback rate</th></tr></thead>"
                f"<tbody>{sweep_rows}</tbody></table>"
            )
        cards.append(
            f"""
<section class="card">
  <h2>{html.escape(str(task.get('task_id')))} <small>{html.escape(str(task.get('task_type')))}</small></h2>
  <p class="pick">{(
      "Not tested"
      if (task.get("evidence") or {}).get("not_tested")
      else "Not enough test cases"
      if (task.get("evidence") or {}).get("too_few_cases")
      else "Not picked: answers varied"
      if _answers_varied(task) and not pick.get("model")
      else "No model meets the target yet"
      if task.get("needs_human") and not pick.get("model")
      else f"Pick <code>{html.escape(str(pick.get('model')))}</code> <span class='tier'>{html.escape(str(pick.get('tier')))}</span>"
  )}</p>
  {("<p>Closest option: <code>" + html.escape(str((task.get("closest") or {}).get("model"))) + "</code>. Flagged for a human. Targets were not relaxed.</p>") if task.get("needs_human") and not pick.get("model") else ""}
  {("<p>Fallback: <code>" + html.escape(plain_model_name(fallback.get('model'))) + "</code></p>") if fallback.get('model') else ""}
  {("<p>If no model fits, send this step to a person.</p>") if task.get('handover_to_human') else ""}
  <p class="why">{html.escape(str(task.get('why') or ''))}</p>
  {''.join(f"<p class='why'>Suggested because: {html.escape(str(reason))}</p>" for reason in _pick_reasons(task, pick))}
  <p>Quality {evidence.get('pick_quality')} · cost ${evidence.get('pick_cost_usd')} ·
     p50 {evidence.get('pick_latency_p50_ms')} ms · p95 {evidence.get('pick_latency_p95_ms')} ms</p>
  <p>{' '.join(flags)}</p>
  <table>
    <thead><tr><th>candidate</th><th>quality</th><th>pass^k</th><th>error rate</th><th>cost</th><th>p50</th><th>p95</th><th>bar</th><th>pruned</th></tr></thead>
    <tbody>{''.join(rows)}</tbody>
  </table>
  {_html_call_problems(evidence.get('candidates') or [])}
  {sweep}
  <pre>{html.escape(_plain_snippet(task.get('config_snippet') or ''))}</pre>
  {_tested_with_html(task)}
</section>
"""
        )
    budget = run.get("budget") or {}
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <title>{html.escape(title)}</title>
  <style>
    :root {{ font-family: "IBM Plex Sans", "Segoe UI", sans-serif; color: #1b1f24; background: #f4f1ea; }}
    body {{ margin: 0 auto; max-width: 980px; padding: 32px 20px 64px; }}
    h1 {{ font-weight: 650; letter-spacing: -0.02em; }}
    .meta {{ color: #5c6570; }}
    .card {{ background: #fff; border: 1px solid #e2ddd2; border-radius: 12px; padding: 20px 22px; margin: 18px 0; }}
    .pick {{ font-size: 1.15rem; }}
    .tier {{ background: #1f4d3a; color: #fff; border-radius: 999px; padding: 2px 8px; font-size: 0.8rem; }}
    .flag {{ background: #f3e0b5; border-radius: 6px; padding: 2px 8px; margin-right: 6px; font-size: 0.85rem; }}
    .flag.code {{ background: #d7e6f5; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.92rem; }}
    th, td {{ text-align: left; padding: 6px 8px; border-bottom: 1px solid #eee; }}
    tr.win {{ background: #eef6f0; font-weight: 600; }}
    pre {{ background: #1b1f24; color: #f4f1ea; padding: 12px; border-radius: 8px; overflow: auto; }}
    code {{ font-family: "IBM Plex Mono", ui-monospace, monospace; }}
  </style>
</head>
<body>
  <h1>{html.escape(title)}</h1>
  <p class="meta">Budget estimate ${budget.get('estimated_usd', 0)} (raw ${budget.get('raw_estimated_usd', budget.get('estimated_usd', 0))}, margin {budget.get('safety_margin', 1)}) · cap ${budget.get('cap_usd', 0)} · spent ${budget.get('spent_usd', 0)}</p>
  {header}
  {_html_not_tested(run)}
  {_html_check_cases(run)}
  {_html_results(run.get("decisions") or [])}
  {''.join(cards)}
</body>
</html>
"""


def _failed_calls_note(row: dict[str, Any]) -> str | None:
    metrics = row.get("metrics") or {}
    details = metrics.get("error_details") or metrics.get("error_reasons") or {}
    if not details:
        return None
    label = plain_model_name(row.get("model") or row.get("candidate_id"), row.get("tier"), row.get("provider"))
    parts = "; ".join(f"{reason}: {count}" for reason, count in sorted(details.items(), key=lambda item: (-item[1], item[0])))
    return f"**Why calls failed:** {label}: {parts}."


def _empty_answers_note(row: dict[str, Any]) -> str | None:
    metrics = row.get("metrics") or {}
    empty = int(metrics.get("empty_answers") or 0)
    if empty <= 0:
        return None
    total = int(metrics.get("n_attempts") or row.get("n_cases") or 0)
    label = plain_model_name(row.get("model") or row.get("candidate_id"), row.get("tier"), row.get("provider"))
    return f"**Empty answers:** {label} returned {empty} empty answers out of {total}."


def _pick_reasons(task: dict[str, Any], pick: dict[str, Any]) -> list[str]:
    reasons = list(task.get("suggestion_why") or (task.get("evidence") or {}).get("suggestion_why") or [])
    model = str(pick.get("model") or "")
    cand_id = str(pick.get("candidate_id") or "")
    matched = []
    for reason in reasons:
        head = str(reason).split(":", 1)[0].strip()
        if head in {model, cand_id} or (model and model in str(reason)) or (cand_id and cand_id in str(reason)):
            matched.append(reason)
    from model_selector.display_names import plain_suggestion_reason

    if matched:
        return [plain_suggestion_reason(matched[0])]
    if len(reasons) == 1:
        return [plain_suggestion_reason(reasons[0])]
    return []


def _clean(run: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in run.items() if k not in {"decision_objects", "result_objects"}}


def _public_run(run: dict[str, Any]) -> dict[str, Any]:
    """Reports keep aggregate metrics only. Case text is not written."""
    cleaned = _clean(run)
    results = []
    for row in cleaned.get("results") or []:
        results.append({k: v for k, v in row.items() if k != "outputs"})
    cleaned["results"] = results
    decisions = []
    for task in cleaned.get("decisions") or []:
        evidence = dict(task.get("evidence") or {})
        cands = []
        for cand in evidence.get("candidates") or []:
            cands.append({k: v for k, v in cand.items() if k != "outputs"})
        evidence["candidates"] = cands
        sites = []
        for site in evidence.get("call_sites") or []:
            if isinstance(site, dict):
                sites.append({k: v for k, v in site.items() if k not in {"prompt", "snippet"}})
        if sites:
            evidence["call_sites"] = sites
        task = dict(task)
        task["evidence"] = evidence
        decisions.append(task)
    cleaned["decisions"] = decisions
    return cleaned
