"""Developer-supplied test budget, optional per-run cost, and accuracy/speed targets.

The tool never invents these numbers. A non-interactive run stops when a
required value is missing. Legacy quality_bar and latency_budget_ms still load
as targets.default. Old per-step cost fields are ignored after a warning.
"""

from __future__ import annotations

import sys
from typing import Any

from model_selector.models import TaskSpec

_PRINTED_WARNINGS: set[str] = set()

_LEGACY_COST_KEYS = (
    "max_cost_usd_per_run",
    "max_cost_usd",
    "cost_limit_usd",
    "per_step_cost_usd",
    "max_cost",
)


def migrate_config(cfg: dict[str, Any], overlay: dict[str, Any] | None = None) -> list[str]:
    """Normalize targets and drop legacy per-step cost fields. Returns warnings."""
    source = overlay if overlay is not None else cfg
    warnings: list[str] = []
    warnings.extend(_legacy_cost_warnings(source))
    _drop_legacy_cost(cfg)
    targets = cfg.get("targets")
    if not isinstance(targets, dict):
        targets = {}
    default = dict(targets.get("default") or {})
    if default.get("accuracy") is None and cfg.get("quality_bar") is not None:
        default["accuracy"] = cfg.get("quality_bar")
    if default.get("latency_ms") is None and cfg.get("latency_budget_ms") is not None:
        default["latency_ms"] = cfg.get("latency_budget_ms")
    steps = targets.get("steps") or {}
    if not isinstance(steps, dict):
        steps = {}
    cleaned_steps = {}
    for step_id, raw in steps.items():
        if not isinstance(raw, dict):
            continue
        row = {k: v for k, v in raw.items() if k not in _LEGACY_COST_KEYS}
        if any(k in raw for k in _LEGACY_COST_KEYS):
            warnings.append(
                f"Ignoring legacy per-step cost on targets.steps.{step_id}. "
                "Cost is set once as an optional production limit per agent run."
            )
        cleaned_steps[str(step_id)] = row
    cfg["targets"] = {"default": default, "steps": cleaned_steps}
    if default.get("accuracy") is not None:
        cfg["quality_bar"] = default.get("accuracy")
    if default.get("latency_ms") is not None:
        cfg["latency_budget_ms"] = default.get("latency_ms")
    if cfg.get("per_run_cost_limit_usd") in {"", None}:
        cfg["per_run_cost_limit_usd"] = None
    for warning in warnings:
        if warning in _PRINTED_WARNINGS:
            continue
        _PRINTED_WARNINGS.add(warning)
        print(f"WARNING: {warning}", file=sys.stderr)
    cfg["_target_warnings"] = warnings
    return warnings


def _legacy_cost_warnings(source: dict[str, Any]) -> list[str]:
    warnings = []
    for key in _LEGACY_COST_KEYS:
        if source.get(key) is not None:
            warnings.append(
                f"Ignoring legacy field {key}. Per-step max cost is no longer used. "
                "Set budget_usd for the evaluation spend cap, and optionally per_run_cost_limit_usd "
                "for production cost per agent run."
            )
    steps = source.get("steps")
    if isinstance(steps, dict):
        for step_id, raw in steps.items():
            if isinstance(raw, dict) and any(raw.get(key) is not None for key in _LEGACY_COST_KEYS):
                warnings.append(
                    f"Ignoring legacy per-step cost on steps.{step_id}. "
                    "Cost is set once as an optional production limit per agent run."
                )
    tasks = source.get("tasks")
    if isinstance(tasks, list):
        for row in tasks:
            if isinstance(row, dict) and any(row.get(key) is not None for key in _LEGACY_COST_KEYS):
                warnings.append(
                    f"Ignoring legacy per-step cost on task {row.get('id') or row.get('task_id')}. "
                    "Cost is set once as an optional production limit per agent run."
                )
    return warnings


def _drop_legacy_cost(cfg: dict[str, Any]) -> None:
    for key in _LEGACY_COST_KEYS:
        cfg.pop(key, None)


def targets_complete(cfg: dict[str, Any]) -> bool:
    default = ((cfg.get("targets") or {}).get("default") or {})
    try:
        accuracy = float(default.get("accuracy"))
        latency = float(default.get("latency_ms"))
    except (TypeError, ValueError):
        return False
    return 0 <= accuracy <= 1 and latency > 0


def ensure_run_settings(
    cfg: dict[str, Any],
    *,
    tasks: list[TaskSpec] | None = None,
    interactive: bool | None = None,
    per_step_targets: bool = False,
    budget: float | None = None,
    per_run_cost_limit: float | None = None,
) -> dict[str, Any]:
    """Fill test budget, optional per-run cost, and targets. Never invents numbers."""
    if interactive is None:
        from model_selector.interactive import stdin_is_interactive

        interactive = stdin_is_interactive()
    if budget is not None:
        cfg["budget_usd"] = budget
    if per_run_cost_limit is not None:
        cfg["per_run_cost_limit_usd"] = per_run_cost_limit
    if cfg.get("budget_usd") is None:
        if not interactive:
            raise RuntimeError("Test budget is required. Pass --budget or set budget_usd in the config. There is no default.")
        print("Question 1 of 8: What is your test budget?", flush=True)
        from model_selector.interactive import ask
        from model_selector.screens import print_next_steps

        while True:
            print_next_steps(
                [
                    ("number", "set your budget"),
                    ("n", "stop"),
                ]
            )
            try:
                raw = ask("Type a number in US dollars, like 1 or 0.50: ").strip()
            except Exception as exc:
                if exc.__class__.__name__ == "NoInteractiveInput":
                    raise RuntimeError("A budget is required. No interactive input is available.") from exc
                raise
            if raw.lower() in {"n", "no"}:
                raise RuntimeError("Stopped. No budget was set.")
            if not raw:
                print("Type a budget in US dollars. A bare Enter does not set one.", flush=True)
                continue
            try:
                cfg["budget_usd"] = float(raw.replace("$", "").replace(",", ""))
            except ValueError:
                print("Type a number in US dollars, like 1 or 0.50.", flush=True)
                continue
            if not 0 < cfg["budget_usd"] < float("inf"):  # "nan" would switch the spending cap off.
                print("The budget must be greater than 0.", flush=True)
                continue
            break
        cfg["_budget_asked"] = True
    if interactive and not cfg.get("_setup_confirmed"):
        # The summary screen fills the remaining visible defaults after the user accepts them.
        return cfg
    if not float(cfg["budget_usd"]) > 0:
        raise RuntimeError("budget_usd must be greater than 0")
    if interactive and not cfg.get("_per_run_prompted") and per_run_cost_limit is None:
        current = cfg.get("per_run_cost_limit_usd")
        suffix = f" [{current}]" if current is not None else ""
        from model_selector.interactive import ask

        raw = ask(
            f"Optional production cost limit per agent run (USD). Press Enter to skip{suffix}: ",
            optional=True,
        ).strip()
        cfg["_per_run_prompted"] = True
        if raw:
            cfg["per_run_cost_limit_usd"] = float(raw)
        elif current is None:
            cfg["per_run_cost_limit_usd"] = None
    if cfg.get("per_run_cost_limit_usd") is not None:
        limit = float(cfg["per_run_cost_limit_usd"])
        if limit <= 0:
            raise RuntimeError("per_run_cost_limit_usd must be greater than 0 when set")
        cfg["per_run_cost_limit_usd"] = limit

    targets = cfg.setdefault("targets", {"default": {}, "steps": {}})
    default = dict(targets.get("default") or {})
    steps = dict(targets.get("steps") or {})
    need_prompt = not targets_complete({"targets": {"default": default}})
    ask_per_step = bool(per_step_targets or steps or cfg.get("_ask_per_step"))
    if interactive and not cfg.get("_same_targets_asked") and not per_step_targets:
        from model_selector.interactive import ask

        same = ask("Use the same accuracy and speed targets for every step? [Y/n] ", optional=True).strip().lower() or "y"
        cfg["_same_targets_asked"] = True
        if same in {"n", "no"}:
            ask_per_step = True
            cfg["_ask_per_step"] = True
    if need_prompt:
        if not interactive:
            raise RuntimeError(
                "Accuracy and speed targets are required. Pass them in targets.default, or answer the interactive prompts. There is no default."
            )
        default["accuracy"] = _prompt_float("Accuracy target for every step (0-1): ", required=True)
        default["latency_ms"] = _prompt_float("Speed limit for every step (ms): ", required=True)
    elif ask_per_step and interactive and tasks and not steps:
        default.setdefault("accuracy", cfg.get("quality_bar"))
        default.setdefault("latency_ms", cfg.get("latency_budget_ms"))
    if per_step_targets:
        ask_per_step = True
        cfg["_ask_per_step"] = True

    from model_selector.runstate import steps_match

    already_overridden = bool(tasks) and all(
        any(steps_match(str(key), task.id) or steps_match(str(key), task.name) for key in steps)
        for task in tasks
    )
    if ask_per_step and interactive and tasks and not already_overridden:
        for task in tasks:
            from model_selector.runstate import canonical_step_id, step_override

            current = dict(step_override({"targets": {"steps": steps}}, task.id, task.name) or {})
            acc_default = current.get("accuracy", default.get("accuracy"))
            lat_default = current.get("latency_ms", default.get("latency_ms"))
            label = canonical_step_id(task.id) or task.id
            from model_selector.firstrun import _ask_target

            acc_raw = _ask_target(f"Accuracy target for {label} [{acc_default}]: ", share=True)
            lat_raw = _ask_target(f"Speed limit for {label} in ms [{lat_default}]: ", share=False)
            for key in list(steps):
                if steps_match(str(key), task.id) or steps_match(str(key), task.name):
                    steps.pop(key, None)
            steps[label] = {
                "accuracy": float(acc_raw) if acc_raw else float(acc_default),
                "latency_ms": float(lat_raw) if lat_raw else float(lat_default),
            }
    elif ask_per_step and not interactive and per_step_targets and not steps:
        raise RuntimeError("--per-step-targets needs targets.steps in the config when the run is not interactive.")

    cfg["targets"] = {"default": default, "steps": steps}
    if not targets_complete(cfg):
        raise RuntimeError(
            "targets.default.accuracy and targets.default.latency_ms are required. There is no default."
        )
    cfg["quality_bar"] = float(default["accuracy"])
    cfg["latency_budget_ms"] = float(default["latency_ms"])
    if tasks:
        apply_targets(tasks, cfg)
    return cfg


def apply_targets(tasks: list[TaskSpec], cfg: dict[str, Any]) -> None:
    default = ((cfg.get("targets") or {}).get("default") or {})
    steps = ((cfg.get("targets") or {}).get("steps") or {})
    if default.get("accuracy") is None or default.get("latency_ms") is None:
        raise RuntimeError("targets.default.accuracy and targets.default.latency_ms are required. There is no default.")
    from model_selector.runstate import step_override

    for task in tasks:
        override = step_override(cfg, task.id, task.name)
        task.quality_bar = float(override.get("accuracy", default["accuracy"]))
        task.latency_budget_ms = float(override.get("latency_ms", default["latency_ms"]))


def target_header(cfg: dict[str, Any]) -> dict[str, Any]:
    default = ((cfg.get("targets") or {}).get("default") or {})
    steps = ((cfg.get("targets") or {}).get("steps") or {})
    return {
        "test_budget_usd": cfg.get("budget_usd"),
        "per_run_cost_limit_usd": cfg.get("per_run_cost_limit_usd"),
        "targets": {"default": default, "steps": steps},
    }


def _prompt_float(prompt: str, *, required: bool) -> float:
    from model_selector.interactive import ask

    raw = ask(prompt, optional=not required).strip()
    if not raw:
        if required:
            raise RuntimeError(prompt.strip() + " A number is required. There is no default.")
        return 0.0
    return float(raw.replace("$", "").replace(",", ""))
