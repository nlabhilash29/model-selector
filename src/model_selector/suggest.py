"""Propose which candidates are worth testing, and why. Priors only."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from model_selector.catalog.load import load_catalog, models_by_class
from model_selector.config import dump_yaml
from model_selector.models import Candidate, TaskSpec, normalize_class

PRIORS_NOTICE = (
    "Catalog cost and latency are priors to be tested, not measurements. "
    "Re-run evals before treating a suggestion as a decision."
)


def suggest_for_tasks(
    tasks: list[TaskSpec],
    *,
    catalog: dict[str, Any] | None = None,
    offline: bool = False,
    live: bool = True,
) -> dict[str, Any]:
    if catalog is None and offline:
        catalog = _offline_catalog()
    catalog = catalog or load_catalog(live=live and not offline)
    if not offline:
        catalog = _merge_provider_models(catalog)
        catalog = _keep_configured_providers(catalog)
    grouped = models_by_class(catalog)
    plans = []
    for task in tasks:
        plans.append(_suggest_task(task, grouped, catalog))
    return {
        "version": 1,
        "catalog_version": catalog.get("version"),
        "catalog_updated": catalog.get("updated"),
        "priors_notice": PRIORS_NOTICE,
        "live_overlay": catalog.get("live_overlay") or {},
        "warnings": list(catalog.get("warnings") or []),
        "tasks": plans,
    }


def _suggest_task(task: TaskSpec, grouped: dict[str, list[dict]], catalog: dict[str, Any]) -> dict[str, Any]:
    constraints = {
        "volume": task.volume,
        "latency_budget_ms": task.latency_budget_ms,
        "cost_sensitivity": task.cost_sensitivity,
        "structured_output": task.structured_output,
        "reasoning_depth": task.reasoning_depth,
        "quality_bar": task.quality_bar,
    }
    suggestions: list[dict[str, Any]] = []

    from model_selector.providers.code import has_code_rule

    if (task.code_eligible or task.task_type == "code" or "code" in task.suggested_tiers) and has_code_rule(task.id):
        suggestions.append(
            _pick(
                grouped,
                "code",
                role="baseline",
                why=(
                    "The step looks like a structured rule or can be checked as one. "
                    "Test code first: if it clears the bar, no model call is needed."
                ),
                task=task,
            )
        )

    decision_task = task.task_type in {"yes_no", "pick_one", "rank"}
    hard_reasoning = task.task_type == "diagnosis" or task.reasoning_depth == "high"
    high_volume = task.volume == "high" or task.cost_sensitivity == "high"
    tight_latency = task.latency_budget_ms is not None and task.latency_budget_ms <= 500

    if decision_task:
        suggestions.extend(
            _pick_n(
                grouped,
                "decision",
                2,
                role="primary",
                why=(
                    f"{task.task_type} returns a label, rank, or probability. "
                    "A decision model is worth testing because it answers that shape directly "
                    "and is usually the low-latency option. Confirm calibration on your cases."
                ),
                task=task,
                output_mode="json",
            )
        )
        suggestions.extend(
            _pick_n(
                grouped,
                "small",
                2,
                role="primary",
                why=(
                    "Two small generative models with JSON mode check whether a cheap chat model "
                    "matches decision-model quality on this step"
                    + (" at high volume." if high_volume else ".")
                ),
                task=task,
                output_mode="json",
            )
        )
        suggestions.append(
            _pick(
                grouped,
                "mid",
                role="challenger",
                why="One mid model with JSON mode tests whether extra capacity buys accuracy the small models miss.",
                task=task,
                output_mode="json",
            )
        )
        suggestions.append(
            _pick(
                grouped,
                "frontier",
                role="ceiling",
                why=(
                    "A frontier model is a ceiling check for this classification step, not the default pick. "
                    "Use it to see how much quality is left on the table; do not adopt it unless cheaper "
                    "candidates miss the bar."
                ),
                task=task,
                reasoning_effort="low",
            )
        )
    elif hard_reasoning:
        suggestions.append(
            _pick(
                grouped,
                "small",
                role="baseline",
                why="A small model is a cheap baseline. Hard mixed-signal reasoning often misses the bar here; that result is useful.",
                task=task,
            )
        )
        suggestions.append(
            _pick(
                grouped,
                "mid",
                role="primary",
                why="Mid reasoning model with effort=medium: first serious candidate for root-cause or multi-signal diagnosis.",
                task=task,
                reasoning_effort="medium",
            )
        )
        suggestions.extend(
            _pick_n(
                grouped,
                "frontier",
                2,
                role="primary",
                why=(
                    "Frontier reasoning models with effort medium and high. "
                    "This step needs depth more than raw speed; measure whether the extra effort clears the bar."
                ),
                task=task,
                efforts=["medium", "high"],
            )
        )
    else:
        suggestions.extend(
            _pick_n(
                grouped,
                "small",
                2,
                role="primary",
                why=(
                    f"{task.task_type} is narrow writing or extraction. "
                    "Start with two small models"
                    + (" and JSON/schema output." if task.structured_output else ".")
                ),
                task=task,
                output_mode="json" if task.structured_output or task.task_type == "extraction" else "text",
            )
        )
        suggestions.append(
            _pick(
                grouped,
                "mid",
                role="challenger",
                why="One mid model checks whether the small models are leaving quality on the table.",
                task=task,
                output_mode="json" if task.structured_output else "text",
            )
        )
        suggestions.append(
            _pick(
                grouped,
                "frontier",
                role="ceiling",
                why="Frontier model as a ceiling check. Adopt it only if small and mid candidates miss the quality bar.",
                task=task,
            )
        )

    if tight_latency:
        for item in suggestions:
            if item["candidate"]["class"] == "frontier":
                item["why"] += " Latency budget is tight, so this frontier run is especially a ceiling check."

    # Drop empty picks (catalog missing a class).
    suggestions = [s for s in suggestions if s.get("candidate")]
    return {
        "task_id": task.id,
        "task_type": task.task_type,
        "constraints": constraints,
        "suggestions": suggestions,
        "priors_notice": PRIORS_NOTICE,
    }


def _pick_n(grouped, klass, n, **kwargs) -> list[dict[str, Any]]:
    efforts = kwargs.pop("efforts", None)
    models = grouped.get(klass) or []
    out = []
    for i, model in enumerate(models[:n]):
        local = dict(kwargs)
        if efforts:
            local["reasoning_effort"] = efforts[min(i, len(efforts) - 1)]
        item = _from_model(model, **local)
        if item:
            out.append(item)
    return out


def _pick(grouped, klass, **kwargs) -> dict[str, Any]:
    models = grouped.get(klass) or []
    if not models:
        return {}
    return _from_model(models[0], **kwargs)


def _from_model(
    model: dict[str, Any],
    *,
    role: str,
    why: str,
    task: TaskSpec,
    output_mode: str | None = None,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    candidate = {
        "id": f"{task.id}:{model['id']}" + (f":{reasoning_effort}" if reasoning_effort else ""),
        "catalog_id": model["id"],
        "class": model.get("class"),
        "tier": model.get("class"),
        "model": model.get("model"),
        "provider": model.get("provider") or "litellm",
        "family": model.get("family") or "unknown",
        "supports_decisions": bool(model.get("supports_decisions")),
        "decision_adapter": model.get("decision_adapter"),
        "output_mode": output_mode or model.get("output_mode") or "text",
        "reasoning_effort": reasoning_effort or model.get("reasoning_effort"),
        "temperature": 0.0,
        "max_tokens": 512 if model.get("class") != "frontier" else 1024,
        "prior_latency_ms": model.get("prior_latency_ms"),
        "prior_cost_per_request": model.get("prior_cost_per_request"),
        "input_cost_per_mtok": model.get("live_input_cost_per_mtok", model.get("input_cost_per_mtok")),
        "output_cost_per_mtok": model.get("live_output_cost_per_mtok", model.get("output_cost_per_mtok")),
        "cost_per_request": model.get("prior_cost_per_request"),
        "price_source": model.get("price_source") or "catalog-prior",
        "available": model.get("available"),
    }
    return {
        "role": role,
        "why": why,
        "priors": {
            "latency_ms": model.get("prior_latency_ms"),
            "cost_per_request": model.get("prior_cost_per_request"),
            "input_cost_per_mtok": candidate["input_cost_per_mtok"],
            "output_cost_per_mtok": candidate["output_cost_per_mtok"],
            "label": "prior-not-measured",
            "price_source": candidate["price_source"],
        },
        "candidate": candidate,
    }


def candidates_from_test_plan(plan: dict[str, Any], task_id: str | None = None) -> list[Candidate]:
    found: list[Candidate] = []
    seen = set()
    for task in plan.get("tasks") or []:
        if task_id and task.get("task_id") != task_id:
            continue
        for suggestion in task.get("suggestions") or []:
            raw = dict(suggestion.get("candidate") or {})
            raw["tier"] = normalize_class(raw.get("tier") or raw.get("class"))
            cand = Candidate.from_dict(raw)
            if cand.id not in seen:
                found.append(cand)
                seen.add(cand.id)
    return found


def write_test_plan(out_dir: Path, plan: dict[str, Any]) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    yaml_path = out_dir / "test-plan.yaml"
    md_path = out_dir / "test-plan.md"
    dump_yaml(yaml_path, plan)
    md_path.write_text(render_test_plan(plan), encoding="utf-8")
    return {"yaml": str(yaml_path), "markdown": str(md_path)}


def render_test_plan(plan: dict[str, Any]) -> str:
    lines = [
        "# Suggested test plan",
        "",
        plan.get("priors_notice") or PRIORS_NOTICE,
        "",
        f"Catalog version: {plan.get('catalog_version')} (updated {plan.get('catalog_updated')})",
        "",
        "Edit `test-plan.yaml` to add or remove models, then run `model-selector run --test-plan test-plan.yaml --evals <dir>`.",
        "",
    ]
    overlay = plan.get("live_overlay") or {}
    if overlay.get("attempted"):
        if overlay.get("updated"):
            lines.append(
                f"Live gateway overlay: updated prices for {overlay.get('updated')} catalog models "
                f"from {overlay.get('source')}. Availability flags are gateway lookups, not eval results."
            )
        else:
            lines.append(
                "Live gateway overlay was not applied"
                + (f" ({overlay.get('error')})" if overlay.get("error") else "")
                + ". Suggestions use catalog priors only."
            )
        lines.append("")
    for task in plan.get("tasks") or []:
        lines += [
            f"## {task.get('task_id')} ({task.get('task_type')})",
            "",
            f"Constraints: `{task.get('constraints')}`",
            "",
        ]
        for suggestion in task.get("suggestions") or []:
            cand = suggestion.get("candidate") or {}
            priors = suggestion.get("priors") or {}
            lines += [
                f"### {cand.get('id')} — {suggestion.get('role')}",
                "",
                f"- Model: `{cand.get('model')}` · class `{cand.get('class')}` · provider `{cand.get('provider')}`",
                f"- Config: output `{cand.get('output_mode')}`, reasoning effort `{cand.get('reasoning_effort')}`",
                f"- Why: {suggestion.get('why')}",
                (
                    f"- Priors (not measured): latency {priors.get('latency_ms')} ms, "
                    f"cost/request {priors.get('cost_per_request')}, "
                    f"tokens in/out per MTok {priors.get('input_cost_per_mtok')}/{priors.get('output_cost_per_mtok')} "
                    f"[{priors.get('label')}, source {priors.get('price_source')}]"
                ),
                "",
            ]
    return "\n".join(lines) + "\n"


def _merge_provider_models(catalog: dict[str, Any]) -> dict[str, Any]:
    """Add models listed by configured providers. Failures leave the catalog unchanged."""
    try:
        from model_selector.discover import classify_model
        from model_selector.providers.registry import discover_models

        live = discover_models()
    except Exception:
        return catalog
    known = {str(m.get("model")) for m in catalog.get("models") or []}
    models = list(catalog.get("models") or [])
    for row in live:
        model_id = row.get("id")
        if not model_id or model_id in known or row.get("error"):
            continue
        models.append(
            {
                "id": f"{row.get('provider')}-{model_id}",
                "class": classify_model(str(model_id)),
                "model": model_id,
                "provider": row.get("provider"),
                "family": row.get("provider") or "unknown",
                "supports_decisions": classify_model(str(model_id)) == "decision",
                "notes": "Discovered from a configured provider. Priors are unknown until tested.",
            }
        )
        known.add(model_id)
    catalog = dict(catalog)
    catalog["models"] = models
    return catalog


def _keep_configured_providers(catalog: dict[str, Any]) -> dict[str, Any]:
    """Drop catalog hosts the current environment cannot call."""
    import os

    openrouter = bool(os.environ.get("OPENROUTER_API_KEY"))
    litellm = bool(os.environ.get("LITELLM_BASE_URL"))
    kept = []
    for model in catalog.get("models") or []:
        provider = model.get("provider") or "litellm"
        if provider in {"code", "mock"}:
            kept.append(model)
            continue
        if provider == "groq" and not os.environ.get("GROQ_API_KEY"):
            continue
        if provider == "anthropic" and not (os.environ.get("ANTHROPIC_API_KEY") or openrouter or litellm):
            continue
        if provider in {"openrouter", "openrouter-decisions"} and not openrouter:
            continue
        if provider not in {
            "code",
            "mock",
            "groq",
            "anthropic",
            "openrouter",
            "openrouter-decisions",
            "litellm",
            "openai",
            "gemini",
            "azure",
            "bedrock",
            "vertex",
            "openai-compatible",
        }:
            from model_selector.providers.registry import get_plugin

            try:
                get_plugin(provider)
            except KeyError:
                continue
            kept.append(model)
            continue
        if provider == "litellm":
            if litellm or openrouter or os.environ.get("OPENAI_API_KEY") or os.environ.get("ANTHROPIC_API_KEY"):
                # Route chat models through OpenRouter when that is the only key.
                if openrouter and not litellm:
                    model = dict(model)
                    model["provider"] = "openrouter"
                kept.append(model)
            continue
        kept.append(model)
    catalog = dict(catalog)
    catalog["models"] = kept
    return catalog


def _offline_catalog() -> dict[str, Any]:
    """Deterministic mock catalog for offline demos. Same classes, fake model ids."""
    models = [
        {"id": "code-rule", "class": "code", "model": "mock-code", "provider": "mock", "family": "code", "prior_latency_ms": 2, "prior_cost_per_request": 0.0},
        {"id": "decision-a", "class": "decision", "model": "mock-decision", "provider": "mock", "family": "decision", "supports_decisions": True, "prior_latency_ms": 296, "prior_cost_per_request": 0.0000165},
        {"id": "decision-b", "class": "decision", "model": "mock-decision", "provider": "mock", "family": "decision", "supports_decisions": True, "prior_latency_ms": 310, "prior_cost_per_request": 0.00002},
        {"id": "small-a", "class": "small", "model": "mock-small", "provider": "mock", "family": "openai", "prior_latency_ms": 700, "prior_cost_per_request": 0.0002},
        {"id": "small-b", "class": "small", "model": "mock-small-weak", "provider": "mock", "family": "openai", "prior_latency_ms": 420, "prior_cost_per_request": 0.00005},
        {"id": "mid-a", "class": "mid", "model": "mock-mid", "provider": "mock", "family": "openai", "prior_latency_ms": 1000, "prior_cost_per_request": 0.0008},
        {"id": "frontier-a", "class": "frontier", "model": "mock-frontier", "provider": "mock", "family": "anthropic", "prior_latency_ms": 1500, "prior_cost_per_request": 0.002},
        {"id": "frontier-b", "class": "frontier", "model": "mock-frontier", "provider": "mock", "family": "openai", "prior_latency_ms": 1450, "prior_cost_per_request": 0.0018},
    ]
    return {
        "version": 1,
        "updated": "offline-mock",
        "models": models,
        "live_overlay": {"attempted": False, "updated": 0, "source": None, "error": "offline"},
    }


def load_test_plan(path: Path) -> dict[str, Any]:
    import yaml

    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict) or "tasks" not in data:
        raise ValueError(f"{path} is not a test plan")
    return data
