"""Load model-selector.yaml and built-in defaults."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from model_selector.models import Candidate

DEFAULT_CONFIG: dict[str, Any] = {
    "version": 1,
    "budget_usd": None,
    "per_run_cost_limit_usd": None,
    "quality_bar": None,
    "latency_budget_ms": None,
    "targets": None,
    "weights": {"quality": 0.55, "cost": 0.25, "latency": 0.20},
    "repeats": 3,
    "early_prune": True,
    "prune_after_cases": 2,
    "confidence_threshold": 0.6,
    "synthetic_per_example": 2,
    "cases_per_step": 10,
    "max_error_rate": 0.25,
    "estimate_safety_margin": 1.2,
    "generator_family": "",
    "judge_family": "",
    "judge_model": "",
    "generator_model": "",
    "provider": "",
    # Live candidates are not hardcoded per tier. They come from the user's
    # config, the reasoning-model suggester, and the gateway model list.
    "candidates": [],
    "vision_model": "",
    "vision_provider": "",
    # Ranking is a user choice. There is no default priority or limit policy.
    "ranking": None,
    # Reasoned flow runs before Plan and Audit unless the user turns it off.
    "reasoned_flow": True,
    "send_code": True,
    "flow_context_chars": 1200,
    "flow_max_chars": 24000,
    "flow_exclude": [],
    "repos": [],
    # Saved gate approvals for repeat and CI runs. Each row names gate, model, gateway, purpose, and cap.
    "preapprovals": [],
    "offline_candidates": [
        {
            "id": "code",
            "tier": "code",
            "model": "mock-code",
            "provider": "mock",
            "family": "code",
            "cost_per_request": 0.0,
        },
        {
            "id": "decision",
            "tier": "decision",
            "model": "mock-decision",
            "provider": "mock",
            "family": "decision",
            "supports_decisions": True,
            "cost_per_request": 0.0000165,
        },
        {
            "id": "small",
            "tier": "small",
            "model": "mock-small",
            "provider": "mock",
            "family": "openai",
            "cost_per_request": 0.0002,
        },
        {
            "id": "mid",
            "tier": "mid",
            "model": "mock-mid",
            "provider": "mock",
            "family": "openai",
            "cost_per_request": 0.0008,
        },
        {
            "id": "frontier",
            "tier": "frontier",
            "model": "mock-frontier",
            "provider": "mock",
            "family": "anthropic",
            "cost_per_request": 0.002,
        },
        {
            "id": "small-weak",
            "tier": "small",
            "model": "mock-small-weak",
            "provider": "mock",
            "family": "openai",
            "cost_per_request": 0.00005,
        },
    ],
}


def load_yaml(path: Path) -> dict[str, Any]:
    from model_selector.limits import MAX_YAML_BYTES, read_text_limited

    text = read_text_limited(path, MAX_YAML_BYTES)
    try:
        data = yaml.safe_load(text) or {}
    except yaml.YAMLError as exc:
        raise RuntimeError(f"Config file is not valid YAML: {path}. {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return data


def dump_yaml(path: Path, data: Any) -> None:
    from model_selector.privacy import restrict_dir, restrict_file

    restrict_dir(path.parent)
    with path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(data, fh, sort_keys=False, allow_unicode=True)
    restrict_file(path)


def find_config(start: Path | None = None) -> Path | None:
    """Look for config in the start directory and parents, stopping at the git root."""
    cur = (start or Path.cwd()).resolve()
    for folder in [cur, *cur.parents]:
        candidate = folder / "model-selector.yaml"
        if candidate.exists():
            return candidate
        if (folder / ".git").exists():
            break
    return None


def load_config(path: Path | None = None, offline: bool = False) -> dict[str, Any]:
    cfg = deepcopy(DEFAULT_CONFIG)
    config_path = path or find_config()
    overlay = None
    if path is not None and not Path(path).exists():
        raise FileNotFoundError(f"Config file is missing: {path}")
    if config_path and config_path.exists():
        overlay = load_yaml(config_path)
        cfg = merge_dict(cfg, overlay)
        cfg["_config_path"] = str(config_path)
        if isinstance(overlay, dict) and "synthetic_per_example" in overlay:
            cfg["_synthetic_explicit"] = True
    from model_selector.targets import migrate_config

    migrate_config(cfg, overlay)
    if offline:
        cfg["provider"] = "mock"
        cfg["candidates"] = deepcopy(cfg.get("offline_candidates") or DEFAULT_CONFIG["offline_candidates"])
        cfg["judge_model"] = "mock-judge"
        cfg["generator_model"] = "mock-generator"
        cfg["judge_family"] = "anthropic"
        cfg["generator_family"] = "openai"
    validate_config(cfg)
    _apply_scrub_allowlist(cfg, config_path)
    from model_selector.gates import set_preapprovals

    set_preapprovals(cfg.get("preapprovals") or [])
    return cfg


def _apply_scrub_allowlist(cfg: dict[str, Any], config_path: Path | None) -> None:
    """Load a user-supplied scrub allowlist. The core ships no product catalog."""
    from model_selector.pii import allow_catalog_terms

    terms = list(cfg.get("scrub_allowlist") or [])
    folders = []
    if config_path:
        folders.append(Path(config_path).parent)
    for folder in folders:
        extra = folder / "allowlist.yaml"
        if extra.exists():
            data = load_yaml(extra)
            if isinstance(data, dict):
                terms.extend(data.get("terms") or [])
            elif isinstance(data, list):
                terms.extend(data)
    if terms:
        allow_catalog_terms([str(t) for t in terms])


def validate_config(cfg: dict[str, Any]) -> None:
    errors = []
    if cfg.get("budget_usd") is not None:
        try:
            budget = float(cfg.get("budget_usd"))
            if budget <= 0:
                errors.append("budget_usd must be greater than 0")
        except (TypeError, ValueError):
            errors.append("budget_usd must be a number")
    default = ((cfg.get("targets") or {}).get("default") or {})
    accuracy = default.get("accuracy", cfg.get("quality_bar"))
    latency = default.get("latency_ms", cfg.get("latency_budget_ms"))
    if accuracy is not None:
        try:
            bar = float(accuracy)
            if not 0 <= bar <= 1:
                errors.append("targets.default.accuracy must be between 0 and 1")
        except (TypeError, ValueError):
            errors.append("targets.default.accuracy must be a number")
    if latency is not None:
        try:
            if float(latency) <= 0:
                errors.append("targets.default.latency_ms must be greater than 0")
        except (TypeError, ValueError):
            errors.append("targets.default.latency_ms must be a number")
    flow = cfg.get("flow_check")
    if flow is not None:
        if not isinstance(flow, dict):
            errors.append("flow_check must be a list of settings, such as all_combinations_up_to: 3")
        else:
            for name, least, most in (("all_combinations_up_to", 0, 12), ("models_per_step", 1, 3)):
                value = flow.get(name)
                if value is not None and (isinstance(value, bool) or not isinstance(value, int) or not least <= value <= most):
                    errors.append(f"flow_check.{name} must be a whole number from {least} to {most}")
    if cfg.get("per_run_cost_limit_usd") is not None:
        try:
            if float(cfg.get("per_run_cost_limit_usd")) <= 0:
                errors.append("per_run_cost_limit_usd must be greater than 0")
        except (TypeError, ValueError):
            errors.append("per_run_cost_limit_usd must be a number")
    try:
        repeats = int(cfg.get("repeats"))
        if repeats < 1:
            errors.append("repeats must be at least 1")
    except (TypeError, ValueError):
        errors.append("repeats must be an integer")
    weights = cfg.get("weights") or {}
    if not isinstance(weights, dict):
        errors.append("weights must be a mapping")
    else:
        for key in ("quality", "cost", "latency"):
            if key not in weights:
                errors.append(f"weights.{key} is required")
    if cfg.get("candidates") is None:
        errors.append("candidates must be a list")
    if cfg.get("ranking"):
        from model_selector.ranking import RankingRequired, normalize_ranking

        try:
            normalize_ranking(cfg.get("ranking"))
        except RankingRequired as exc:
            errors.append(str(exc).split("\n", 1)[0])
    if errors:
        raise ValueError("Invalid model-selector config: " + "; ".join(errors))


def merge_dict(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    out = deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge_dict(out[key], value)
        else:
            out[key] = deepcopy(value)
    return out


def candidates_from_config(cfg: dict[str, Any]) -> list[Candidate]:
    return [Candidate.from_dict(item) for item in cfg.get("candidates") or []]


def cases_per_step(cfg: dict[str, Any] | None) -> int:
    """Default 10 test cases per step. cases_per_step in the config wins."""
    if not cfg or cfg.get("cases_per_step") is None:
        return 10
    try:
        return max(1, int(cfg.get("cases_per_step")))
    except (TypeError, ValueError):
        return 10


def synthetic_count(cfg: dict[str, Any] | None) -> int:
    """Honour an explicit 0. Missing values keep the default of 2."""
    if not cfg or "synthetic_per_example" not in cfg or cfg.get("synthetic_per_example") is None:
        return 2
    try:
        return max(0, int(cfg.get("synthetic_per_example")))
    except (TypeError, ValueError):
        return 2


def max_error_rate(cfg: dict[str, Any] | None) -> float:
    try:
        value = float((cfg or {}).get("max_error_rate", 0.25))
    except (TypeError, ValueError):
        return 0.25
    return min(1.0, max(0.0, value))


def estimate_safety_margin(cfg: dict[str, Any] | None) -> float:
    try:
        value = float((cfg or {}).get("estimate_safety_margin", 1.2))
    except (TypeError, ValueError):
        return 1.2
    return max(1.0, value)
