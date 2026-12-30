"""Single source of truth for step identity, types, graders, and run settings.

Audit, loop, resume, flow, plan, watch, and apply resolve settings here.
Config wins over flags only when a flag is absent. Flags win over config.
Interactive prompts run only for values still missing, and only once.
Resolved settings are written beside the run and reused on resume.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from model_selector.config import dump_yaml, load_config, load_yaml
from model_selector.models import TaskSpec
from model_selector.stepmatch import (
    align_cases_to_tasks as align_cases,
    expected_field_for as expected_for_step,
    normalize_step_id as canonical_step_id,
    resolve_step_id as resolve_logged_step,
    same_step as steps_match,
    select_expected as pick_expected,
)
from model_selector.targets import apply_targets, ensure_run_settings, targets_complete
from model_selector.taskshape import approved_handling, refine_tasks

SETTINGS_NAME = "run-settings.yaml"


def settings_path(out_dir: Path) -> Path:
    return Path(out_dir) / SETTINGS_NAME


def persist_settings(out_dir: Path, cfg: dict[str, Any]) -> Path:
    path = settings_path(out_dir)
    dump_yaml(
        path,
        {
            "budget_usd": cfg.get("budget_usd"),
            "per_run_cost_limit_usd": cfg.get("per_run_cost_limit_usd"),
            "targets": cfg.get("targets"),
            "ranking": cfg.get("ranking"),
            "max_rounds": cfg.get("max_rounds"),
            "per_run_prompted": bool(cfg.get("_per_run_prompted")),
            "same_targets_asked": bool(cfg.get("_same_targets_asked")),
            "ask_per_step": bool(cfg.get("_ask_per_step")),
            "reasoning_model": cfg.get("reasoning_model"),
            "reasoning_provider": cfg.get("reasoning_provider"),
        },
    )
    return path


def load_saved_settings(out_dir: Path) -> dict[str, Any]:
    path = settings_path(out_dir)
    if not path.exists():
        return {}
    data = load_yaml(path)
    return data if isinstance(data, dict) else {}


_CASES_OVERRIDE: int | None = None


def set_cases_override(value: int | None) -> None:
    """The --cases-per-step flag. It applies to every command that loads settings."""
    global _CASES_OVERRIDE
    _CASES_OVERRIDE = max(1, int(value)) if value is not None else None


def limit_to_cases_override(cases_by_task: dict[str, list]) -> dict[str, list]:
    """Trim each step to --cases-per-step. Without the flag nothing is dropped."""
    if _CASES_OVERRIDE is None:
        return cases_by_task
    return {task_id: list(cases)[:_CASES_OVERRIDE] for task_id, cases in cases_by_task.items()}


def _reuse_last_answers(out_dir: Path, interactive: bool | None) -> dict[str, Any]:
    from model_selector.interactive import ask, stdin_is_interactive

    if interactive is False or (interactive is None and not stdin_is_interactive()):
        return {}
    last = load_saved_settings(out_dir)
    if not last or last.get("budget_usd") is None:
        return {}
    print(
        f"You answered these questions before: budget ${float(last['budget_usd']):.2f}, "
        f"model {last.get('reasoning_model') or 'not chosen'}.",
        flush=True,
    )
    answer = ask("Use the same answers? [Y/n] ", optional=True).strip().lower()
    return {} if answer in {"n", "no"} else last


def resolve_settings(
    *,
    config_path: Path | None,
    out_dir: Path | None = None,
    offline: bool = False,
    budget: float | None = None,
    per_run_cost_limit: float | None = None,
    per_step_targets: bool = False,
    interactive: bool | None = None,
    resume: bool = False,
    tasks: list[TaskSpec] | None = None,
) -> dict[str, Any]:
    """Resolve budget, per-run limit, and targets once. Resume reuses the saved file."""
    if config_path is not None and not Path(config_path).exists():
        raise FileNotFoundError(
            f"Config file is missing: {config_path}. Pass --config with an existing model-selector.yaml."
        )
    cfg = load_config(config_path, offline=offline)
    if not offline:
        require_live_credentials(cfg)
    saved = load_saved_settings(out_dir) if out_dir and resume else {}
    if not saved and out_dir and not resume and config_path is None and budget is None:
        saved = _reuse_last_answers(out_dir, interactive)
    if saved:
        # Reuse saved settings only for --continue and later stages of this same invocation.
        if saved.get("budget_usd") is not None and budget is None:
            cfg["budget_usd"] = saved["budget_usd"]
        if per_run_cost_limit is None and ("per_run_cost_limit_usd" in saved or saved.get("per_run_prompted")):
            cfg["per_run_cost_limit_usd"] = saved.get("per_run_cost_limit_usd")
        if saved.get("ranking") is not None:
            cfg["ranking"] = saved["ranking"]
        if saved.get("max_rounds") is not None:
            cfg["max_rounds"] = saved["max_rounds"]
        saved_targets = saved.get("targets") if isinstance(saved.get("targets"), dict) else {}
        if saved_targets:
            current_targets = cfg.get("targets") if isinstance(cfg.get("targets"), dict) else {}
            merged = dict(current_targets)
            if saved_targets.get("default"):
                merged["default"] = dict(saved_targets.get("default") or {})
            merged["steps"] = _merge_step_maps(
                current_targets.get("steps") if isinstance(current_targets.get("steps"), dict) else {},
                saved_targets.get("steps") if isinstance(saved_targets.get("steps"), dict) else {},
            )
            cfg["targets"] = merged
        if saved.get("per_run_prompted"):
            cfg["_per_run_prompted"] = True
        if saved.get("same_targets_asked"):
            cfg["_same_targets_asked"] = True
        if saved.get("ask_per_step"):
            cfg["_ask_per_step"] = True
        if saved.get("reasoning_model") and not cfg.get("reasoning_model"):
            cfg["reasoning_model"] = saved.get("reasoning_model")
            cfg["reasoning_provider"] = saved.get("reasoning_provider")
        if resume:
            interactive = False
    if interactive is None:
        from model_selector.interactive import stdin_is_interactive

        interactive = stdin_is_interactive()
    if budget is None and cfg.get("budget_usd") is None and interactive is False:
        raise RuntimeError(
            "Test budget is required. Pass --budget or set budget_usd in the config. There is no default. "
            "Or run the command in a terminal to be asked."
        )
    ensure_run_settings(
        cfg,
        tasks=tasks,
        interactive=interactive,
        per_step_targets=per_step_targets,
        budget=budget,
        per_run_cost_limit=per_run_cost_limit,
    )
    if out_dir and targets_complete(cfg) and cfg.get("budget_usd") is not None:
        persist_settings(out_dir, cfg)
    if _CASES_OVERRIDE is not None:
        cfg["cases_per_step"] = _CASES_OVERRIDE
    return cfg


def prepare_tasks(
    tasks: list[TaskSpec],
    cases_by_task: dict[str, list],
    cfg: dict[str, Any],
    *,
    repo: Path | None = None,
) -> dict[str, list]:
    """Apply saved targets and the shared type/grader rules, then align cases."""
    aligned = align_cases(tasks, cases_by_task)
    apply_targets(tasks, cfg)
    handling = approved_handling(repo) if repo else {}
    refine_tasks(tasks, aligned, handling=handling)
    from model_selector.logquality import split_scorable

    kept_by_task = {}
    skipped = []
    for task in tasks:
        kept, dropped = split_scorable(aligned.get(task.id) or [])
        kept_by_task[task.id] = kept
        skipped.extend(dropped)
    if skipped:
        import sys

        print(
            "Unscored cases: "
            + ", ".join(f"{row['task_id']} ({row['reason']})" for row in skipped[:12])
            + ("" if len(skipped) <= 12 else f" and {len(skipped) - 12} more"),
            file=sys.stderr,
        )
    return kept_by_task


def _merge_step_maps(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """Overlay step targets, replacing any key that names the same step."""
    merged = {str(key): dict(row) for key, row in (base or {}).items() if isinstance(row, dict)}
    for key, row in (overlay or {}).items():
        if not isinstance(row, dict):
            continue
        label = canonical_step_id(str(key)) or str(key)
        for existing in list(merged):
            if steps_match(existing, str(key)) or canonical_step_id(existing) == label:
                merged.pop(existing, None)
        merged[label] = dict(row)
    return merged


def step_override(cfg: dict[str, Any], task_id: str, task_name: str | None = None) -> dict[str, Any]:
    steps = ((cfg.get("targets") or {}).get("steps") or {})
    wanted = {canonical_step_id(task_id), canonical_step_id(task_name or "")} - {""}
    canonical_hit = None
    other_hit = None
    for key, row in steps.items():
        if not isinstance(row, dict):
            continue
        if canonical_step_id(str(key)) not in wanted and str(key) not in {task_id, task_name}:
            continue
        if canonical_step_id(str(key)) == canonical_step_id(task_id) and str(key) == (canonical_step_id(task_id) or task_id):
            canonical_hit = row
        elif other_hit is None:
            other_hit = row
    return dict(canonical_hit or other_hit or {})


def require_live_credentials(cfg: dict[str, Any]) -> None:
    """Stop a live run before any provider call when no API key is configured."""
    chosen = str(cfg.get("provider") or "").lower()
    if chosen == "mock":
        return
    from model_selector.providers.registry import list_configured

    configured = {str(row.get("name")): bool(row.get("configured")) for row in list_configured()}
    # These read one well-known key, so a key for some other provider cannot stand in.
    single_key = {"openai", "anthropic", "gemini", "openrouter", "groq"}
    if chosen in single_key:
        named = {chosen}
        for key in ("candidates", "models"):
            named |= {str(item.get("provider") or "") for item in cfg.get(key) or [] if isinstance(item, dict)}
        # A gateway the config declares itself counts too.
        named |= {str(item.get("name") or "") for item in cfg.get("providers") or [] if isinstance(item, dict)}
        if any(configured.get(name) for name in named):
            return
    elif any(configured.values()):
        return
    raise RuntimeError(
        "Live mode needs an API key. Set OPENAI_API_KEY, ANTHROPIC_API_KEY, "
        "OPENROUTER_API_KEY, or another provider key, or pass --offline."
    )
