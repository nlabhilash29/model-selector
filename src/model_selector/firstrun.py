"""First-run setup: one budget question, then one summary screen."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

LIMIT_HELP = (
    "Must meet: a model that misses this is ruled out. "
    "Preferred: a model that misses this can still be picked; the report flags the miss."
)

# Suggested values are shown on the summary and used only after the user accepts them.
SUGGESTED_ACCURACY = 0.80
SUGGESTED_LATENCY_MS = 200
SUGGESTED_RANKING = {
    "priority": "accuracy",
    "limits": {"accuracy": "must_meet", "cost": "must_meet", "latency": "preferred"},
}

GATEWAYS = (
    ("OpenAI", "openai", ("OPENAI_API_KEY",)),
    ("Anthropic", "anthropic", ("ANTHROPIC_API_KEY",)),
    ("OpenRouter", "openrouter", ("OPENROUTER_API_KEY",)),
    ("Groq", "groq", ("GROQ_API_KEY",)),
    ("Gemini", "gemini", ("GEMINI_API_KEY", "GOOGLE_API_KEY")),
    ("Azure OpenAI", "azure", ("AZURE_OPENAI_API_KEY", "AZURE_OPENAI_AD_TOKEN")),
    ("LiteLLM", "litellm", ("LITELLM_BASE_URL",)),
    ("Bedrock", "bedrock", ("AWS_ACCESS_KEY_ID",)),
)

_KEY_LITERAL = re.compile(
    r"""(?P<name>api[_-]?key|secret|token)\s*[:=]\s*['"](?P<value>[A-Za-z0-9_\-]{16,})['"]"""
    r"""|(?P<raw>sk-[A-Za-z0-9_\-]{16,}|sk-ant-[A-Za-z0-9_\-]{16,})""",
    re.I,
)

_CODE_GATEWAY = (
    ("groq", "Groq", "GROQ_API_KEY"),
    ("anthropic", "Anthropic", "ANTHROPIC_API_KEY"),
    ("openai", "OpenAI", "OPENAI_API_KEY"),
    ("openrouter", "OpenRouter", "OPENROUTER_API_KEY"),
)


def found_gateways() -> list[dict[str, str]]:
    found = []
    for label, provider, env_names in GATEWAYS:
        present = [name for name in env_names if os.environ.get(name)]
        if present:
            found.append({"label": label, "provider": provider, "env": present[0]})
    return found


def gateway_warnings(repos: list[Path]) -> list[str]:
    blob = _repo_text(repos).lower()
    warnings = []
    for token, label, env_name in _CODE_GATEWAY:
        if token in blob and not os.environ.get(env_name):
            warnings.append(
                f"Your code calls {label}, but {env_name} is not set, so {label} models won't be tested."
            )
    return warnings


def hardcoded_key_warnings(repos: list[Path]) -> list[str]:
    warnings = []
    for repo in repos:
        if not repo or not Path(repo).exists():
            continue
        root = Path(repo)
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in {".py", ".js", ".ts", ".json", ".yaml", ".yml", ".env", ".toml"}:
                continue
            if any(part in {".git", ".venv", "node_modules"} for part in path.parts):
                continue
            try:
                lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            rel = path.relative_to(root).as_posix()
            for number, line in enumerate(lines, start=1):
                if _KEY_LITERAL.search(line):
                    warnings.append(
                        f"A key appears to be written into {rel} line {number}. "
                        "It will not be used. Move it to an environment variable."
                    )
    return warnings


_PLANNING_SHARE = 0.1
# Known to read code well and cheaply.
_GOOD_CHEAP_READER = "anthropic/claude-haiku-4.5"


def _affordable_reader(cfg: dict[str, Any], options: list[dict[str, Any]], limit: float) -> dict[str, Any] | None:
    if any(row.get("provider") == "openrouter" for row in options):
        row = {"model": _GOOD_CHEAP_READER, "provider": "openrouter", **_planning_estimate_fields(_GOOD_CHEAP_READER, "openrouter")}
        if 0 < float(row["planning_cost_usd"]) <= limit and not row.get("planning_price_unknown"):
            return row
    fits = [row for row in options if float(row.get("planning_cost_usd") or 0.0) <= limit]
    return max(fits, key=lambda row: float(row.get("planning_cost_usd") or 0.0)) if fits else None


def reasoning_options(cfg: dict[str, Any], *, offline: bool) -> list[dict[str, Any]]:
    """Three visible choices from gateways the user can actually call."""
    if offline:
        return [
            {"role": "strongest", "model": "mock-frontier", "provider": "mock", "planning_cost_usd": 0.0},
            {"role": "balanced", "model": "mock-small", "provider": "mock", "planning_cost_usd": 0.0},
            {"role": "cheapest", "model": "mock-decision", "provider": "mock", "planning_cost_usd": 0.0},
        ]
    from model_selector.reasoner import resolve_reasoning

    resolved = resolve_reasoning(cfg)
    pool = reachable_models(cfg)
    if not pool and not (resolved["model"] and resolved["provider"]):
        raise RuntimeError(
            "No API key was found, so there is no model to read your code. Set OPENROUTER_API_KEY "
            "(or another provider's key) and run again. No plan was written."
        )
    if not pool:
        return [
            {
                "role": "configured",
                "model": resolved["model"],
                "provider": resolved["provider"],
                **_planning_estimate_fields(resolved["model"], resolved["provider"]),
            }
        ]
    ranked = sorted(pool, key=lambda row: float(row.get("planning_cost_usd") or 0.0))
    cheapest = ranked[0]
    strongest = max(pool, key=_strength)
    balanced = ranked[len(ranked) // 2]
    options = []
    seen = set()
    for role, row in (("strongest", strongest), ("balanced", balanced), ("cheapest", cheapest)):
        key = (row["model"], row["provider"])
        if key in seen:
            continue
        seen.add(key)
        options.append({**row, "role": role})
    if resolved["model"] and resolved["provider"]:
        for row in options:
            if row["model"] == resolved["model"] and row["provider"] == resolved["provider"]:
                row["role"] = "configured"
        if not any(row["model"] == resolved["model"] for row in options):
            options.insert(
                0,
                {
                    "role": "configured",
                    "model": resolved["model"],
                    "provider": resolved["provider"],
                    **_planning_estimate_fields(resolved["model"], resolved["provider"]),
                },
            )
    return options


def reachable_models(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    from model_selector.catalog.load import load_catalog
    from model_selector.providers.model_ids import own_host

    gateways = {row["provider"] for row in found_gateways()}
    if cfg.get("provider"):
        gateways.add(str(cfg.get("provider")))
    catalog = load_catalog(live=False)
    rows = []
    if "openrouter" in gateways:
        try:
            from model_selector.catalog.load import openrouter_chat_models
            from model_selector.live_catalog import short_catalog

            live_rows = []
            for item in openrouter_chat_models():
                live_rows.append(
                    {
                        "model": item.get("id"),
                        "provider": "openrouter",
                        "class": "frontier" if float(item.get("completion") or 0) > 0.000005 else "small",
                        "context_window": item.get("context_length"),
                        "live_output_cost_per_mtok": None if item.get("completion") is None else float(item["completion"]) * 1_000_000,
                        "live_input_cost_per_mtok": None if item.get("prompt") is None else float(item["prompt"]) * 1_000_000,
                    }
                )
            for item in short_catalog({"models": live_rows}, limit=30):
                rows.append(
                    {
                        "model": item["id"],
                        "provider": "openrouter",
                        "class": "small",
                        **_planning_estimate_fields(str(item["id"]), "openrouter", {"live_output_cost_per_mtok": item.get("price")}),
                    }
                )
        except Exception:
            rows = []
    for model in catalog.get("models") or []:
        provider = str(model.get("provider") or "")
        if provider not in gateways and "openrouter" not in gateways:
            direct = own_host(str(model.get("model") or ""), gateways)
            if not direct:
                continue
            provider = direct
        elif provider not in gateways:
            try:
                from model_selector.catalog.load import openrouter_price

                listed = openrouter_price(str(model.get("model") or ""))
            except Exception:
                listed = None
            if not listed:
                continue
            provider = "openrouter"
        rows.append(
            {
                "model": model.get("model"),
                "provider": provider,
                "class": model.get("class"),
                **_planning_estimate_fields(str(model.get("model") or ""), provider, model),
            }
        )
    return rows


def summary_lines(cfg: dict[str, Any], *, repos: list[Path], offline: bool, design: str | None) -> list[str]:
    gateways = found_gateways()
    shown = []
    for row in gateways:
        label = row["label"]
        if row["provider"] in {"azure", "gemini"}:
            label = f"{label} (Experimental, not yet tested with a live account)"
        elif row["provider"] == "bedrock":
            label = f"{label} (Coming next, not used in this release)"
        shown.append(f"{label} via {row['env']}")
    gateway_text = ", ".join(shown) or "none"
    options = cfg.get("_reasoning_options") or reasoning_options(cfg, offline=offline)
    chosen = next((row for row in options if row.get("role") in {"configured", "strongest"}), options[0])
    targets = ((cfg.get("targets") or {}).get("default") or {})
    accuracy = targets.get("accuracy", SUGGESTED_ACCURACY)
    latency = targets.get("latency_ms", SUGGESTED_LATENCY_MS)
    ranking = cfg.get("ranking") or SUGGESTED_RANKING
    limits = ranking.get("limits") or SUGGESTED_RANKING["limits"]
    limit_text = ", ".join(f"{name} {_limit_label(value)}" for name, value in limits.items())
    lines = [
        f"1. Gateways found in your environment: {gateway_text}",
    ]
    for warning in gateway_warnings(repos) + hardcoded_key_warnings(repos):
        lines.append(f"   Warning: {warning}")
    lines.extend(
        [
            (
                f"2. Reasoning model: {chosen['model']} via {chosen['provider']} "
                f"({chosen['role']}, {_planning_cost_text(chosen)})"
            ),
            "   Options: "
            + "; ".join(
                f"{row['role']}: {row['model']} via {row['provider']} ({_planning_cost_text(row)})"
                for row in options
            ),
            f"3. Design doc: {design or 'none'}",
            (
                "4. Production cost limit per agent run: "
                + (
                    f"${float(cfg['per_run_cost_limit_usd']):.4f}"
                    if cfg.get("per_run_cost_limit_usd") is not None
                    else "none"
                )
            ),
            f"5. Same accuracy and speed targets for every step: accuracy {accuracy}, speed {latency} ms",
            f"6. Ranking: {ranking.get('priority') or 'accuracy'} first, limits {limit_text}",
            f"   {LIMIT_HELP}",
        ]
    )
    return lines


def confirm_setup(
    cfg: dict[str, Any],
    *,
    repos: list[Path] | None = None,
    offline: bool = False,
    design: str | None = None,
    interactive: bool,
    config_path: Path | None = None,
) -> dict[str, Any]:
    """Ask the budget, then show one summary. Saved config skips the summary."""
    repos = [Path(item) for item in (repos or []) if item]
    if config_path and not cfg.get("_config_announced"):
        _announce_config(cfg, Path(config_path))
        cfg["_config_announced"] = True
    if _setup_saved(cfg):
        cfg["_setup_confirmed"] = True
        return cfg
    if not interactive:
        missing = _missing_setup(cfg, offline=offline)
        if missing:
            raise RuntimeError(
                "This run is missing " + ", ".join(missing) + ". "
                "Set them in the config. Suggested values are not used unless you accept the summary screen."
            )
        return cfg
    from model_selector.interactive import ask

    if cfg.get("budget_usd") is None:
        from model_selector.screens import chosen as show_chosen, print_next_steps, print_section

        print_section("Question 1 of 8: What is your test budget?")
        print_next_steps([("number", "set your budget"), ("n", "stop")])
        while True:
            raw = ask("Type a number in US dollars, like 1 or 0.50: ").strip()
            if raw.lower() in {"n", "no"}:
                raise RuntimeError("Stopped. No budget was set.")
            if not raw:
                print("Type a budget in US dollars. A bare Enter does not set one.", flush=True)
                print_next_steps([("number", "set your budget"), ("n", "stop")])
                continue
            try:
                cfg["budget_usd"] = _parse_budget(raw)
            except RuntimeError:
                print("Type a number in US dollars, like 1 or 0.50.", flush=True)
                continue
            cfg["_budget_source"] = "answer given this run"
            show_chosen(f"Budget: ${cfg['budget_usd']:.2f}")
            break
    if float(cfg["budget_usd"]) <= 0:
        raise RuntimeError("budget_usd must be greater than 0")
    if not offline:
        _connections_screen(repos)
    cfg["_reasoning_options"] = reasoning_options(cfg, offline=offline)
    if not cfg.get("reasoning_model"):
        chosen = next(
            (row for row in cfg["_reasoning_options"] if row.get("role") in {"configured", "strongest"}),
            cfg["_reasoning_options"][0],
        )
        cfg["reasoning_model"] = chosen["model"]
        cfg["reasoning_provider"] = chosen["provider"]
        cfg["_reasoning_model_source"] = "suggested default"
        cfg["_reasoning_provider_source"] = "suggested default"
    if not ((cfg.get("targets") or {}).get("default") or {}).get("accuracy"):
        cfg.setdefault("targets", {"default": {}, "steps": {}})
        cfg["targets"]["default"] = {"accuracy": SUGGESTED_ACCURACY, "latency_ms": SUGGESTED_LATENCY_MS}
        cfg["_targets_source"] = "suggested default"
    if not cfg.get("ranking"):
        cfg["ranking"] = {
            "priority": "accuracy",
            "limits": dict(SUGGESTED_RANKING["limits"]),
        }
        cfg["_ranking_source"] = "suggested default"
    options = cfg.get("_reasoning_options") or []
    chosen = next((row for row in options if row.get("role") in {"configured", "strongest"}), options[0] if options else None)
    budget = float(cfg.get("budget_usd") or 0.0)
    label = "Strongest"
    if chosen and chosen.get("role") != "configured" and budget and float(chosen.get("planning_cost_usd") or 0.0) > budget * _PLANNING_SHARE:
        # Reading the code should leave nearly all of the budget for testing.
        good = _affordable_reader(cfg, options, budget * _PLANNING_SHARE)
        if good:
            chosen, label = good, "Fits your budget"
            cfg["reasoning_model"] = chosen["model"]
            cfg["reasoning_provider"] = chosen["provider"]
    if chosen and label != "Fits your budget" and float(chosen.get("planning_cost_usd") or 0.0) > budget:
        fits = [row for row in options if float(row.get("planning_cost_usd") or 0.0) <= budget / 2]
        if fits:
            chosen = max(fits, key=lambda row: float(row.get("planning_cost_usd") or 0.0))
            label = "Fits your budget"
            cfg["reasoning_model"] = chosen["model"]
            cfg["reasoning_provider"] = chosen["provider"]
        else:
            label = "Costs more than your budget"
    if chosen:
        from model_selector.screens import print_section

        print_section("Question 2 of 8: Which model should read your code?")
        print(
            f"{label}: {chosen['model']} through {chosen['provider']}, about ${float(chosen.get('planning_cost_usd') or 0):.2f}. Press Enter or type 'y' to keep it.",
            flush=True,
        )
        from model_selector.screens import print_next_steps

        print_next_steps([("y", "keep this model"), ("c", "type another model name"), ("n", "stop")])
        answer = ask("Your choice: ", optional=True).strip().lower()
        if answer in {"", "y", "yes"}:
            answer = "y"
        if answer in {"n", "no"}:
            raise RuntimeError("Stopped. No reasoning model was chosen.")
        if answer in {"c", "change"}:
            typed = ask("Model name: ", optional=True).strip()
            if typed:
                cfg["reasoning_model"] = typed
                cfg["reasoning_provider"] = chosen["provider"]
    if chosen:
        from model_selector.screens import chosen as show_chosen

        show_chosen(f"Reading model: {cfg.get('reasoning_model')}")
    _ask_targets(cfg)
    _ask_ranking(cfg)
    cfg["_setup_confirmed"] = True
    cfg["_per_run_prompted"] = True
    cfg["_same_targets_asked"] = True
    _save_setup(config_path or cfg.get("_config_path"), cfg)
    return cfg


def _edit_line(cfg: dict[str, Any], number: int, *, offline: bool) -> None:
    from model_selector.interactive import ask

    if number == 2:
        raw = ask("Reasoning model and gateway, as model via gateway: ").strip()
        if " via " in raw:
            model, provider = raw.split(" via ", 1)
            cfg["reasoning_model"] = model.strip()
            cfg["reasoning_provider"] = provider.strip()
            cfg["_reasoning_model_source"] = "answer given this run"
            cfg["_reasoning_provider_source"] = "answer given this run"
        return
    if number == 3:
        cfg["_design_path"] = ask("Design doc path, or none: ").strip() or None
        if cfg["_design_path"] == "none":
            cfg["_design_path"] = None
        return
    if number == 4:
        raw = ask("Production cost limit per agent run, or none: ").strip()
        cfg["per_run_cost_limit_usd"] = None if raw in {"", "none"} else float(raw)
        return
    if number == 5:
        same = ask("Use the same accuracy and speed targets for every step? [Y/n] ", optional=True).strip().lower() or "y"
        accuracy = ask("Accuracy target: ").strip()
        latency = ask("Speed limit in ms: ").strip()
        cfg.setdefault("targets", {"default": {}, "steps": {}})
        if accuracy:
            cfg["targets"]["default"]["accuracy"] = float(accuracy)
        if latency:
            cfg["targets"]["default"]["latency_ms"] = float(latency)
        if same in {"n", "no"}:
            cfg["_ask_per_step"] = True
        return
    if number == 6:
        print(LIMIT_HELP, flush=True)
        priority = ask("Ranking priority (accuracy, speed, cost, custom): ").strip().lower() or "accuracy"
        limits = {}
        for name in ("accuracy", "cost", "latency"):
            limits[name] = ask(f"{name} limit (Must meet or Preferred): ").strip() or "Must meet"
        cfg["ranking"] = {"priority": priority, "limits": limits}
        return
    print("That line is not editable here.", flush=True)


def _announce_config(cfg: dict[str, Any], config_path: Path) -> None:
    print(f"Using settings from {config_path.name}", flush=True)
    targets = ((cfg.get("targets") or {}).get("default") or {})
    ranking = cfg.get("ranking") or {}
    rows = [
        ("budget", cfg.get("budget_usd")),
        ("provider", cfg.get("provider") or "not set"),
        ("accuracy", targets.get("accuracy")),
        ("speed", f"{targets.get('latency_ms')} ms" if targets.get("latency_ms") is not None else None),
        ("ranking", ranking.get("priority")),
        ("reasoning model", cfg.get("reasoning_model")),
    ]
    for label, value in rows:
        if value is not None and value != "":
            print(f"  {label}: {value}", flush=True)


def reject_mock_provider(cfg: dict[str, Any], *, offline: bool) -> None:
    if offline:
        return
    if str(cfg.get("provider") or "") == "mock":
        raise RuntimeError(
            "provider: mock is a test-only setting. It was not used. "
            "Pass --mock for a test run, or remove provider: mock from the config."
        )


def _setup_saved(cfg: dict[str, Any]) -> bool:
    targets = ((cfg.get("targets") or {}).get("default") or {})
    return bool(
        cfg.get("budget_usd") is not None
        and targets.get("accuracy") is not None
        and targets.get("latency_ms") is not None
        and cfg.get("ranking")
        and (cfg.get("reasoning_model") or cfg.get("judge_model"))
    )


def _missing_setup(cfg: dict[str, Any], *, offline: bool) -> list[str]:
    missing = []
    if cfg.get("budget_usd") is None:
        missing.append("budget_usd")
    targets = ((cfg.get("targets") or {}).get("default") or {})
    if targets.get("accuracy") is None or targets.get("latency_ms") is None:
        missing.append("targets")
    if not cfg.get("ranking"):
        missing.append("ranking")
    if not offline and not (cfg.get("reasoning_model") or cfg.get("judge_model")):
        missing.append("reasoning_model")
    return missing


def _save_setup(config_path: Any, cfg: dict[str, Any]) -> None:
    if not config_path:
        return
    path = Path(config_path)
    from model_selector.config import dump_yaml, load_yaml

    data = load_yaml(path) if path.exists() else {}
    if not isinstance(data, dict):
        data = {}
    for key in ("budget_usd", "per_run_cost_limit_usd", "targets", "ranking", "reasoning_model", "reasoning_provider"):
        if cfg.get(key) is not None:
            data[key] = cfg.get(key)
    dump_yaml(path, data)


def planning_estimate_usd(model: str, provider: str) -> float:
    """Flow drafting plus one candidate-suggestion call, before the run plan."""
    from model_selector.callguard import estimate_call_usd

    flow = estimate_call_usd(model, provider, "x" * (2500 * 4), 4000)
    suggestion = estimate_call_usd(model, provider, "x" * (3000 * 4), 1200)
    return round(flow + suggestion, 6)


def _planning_estimate_fields(model: str, provider: str, row: dict[str, Any] | None = None) -> dict[str, Any]:
    fields = _planning_cost_fields(model, row)
    fields["planning_cost_usd"] = planning_estimate_usd(model, provider)
    if str(model).startswith("mock-"):
        fields["planning_cost_usd"] = 0.0
        fields["planning_price_unknown"] = False
        fields["planning_cost_note"] = ""
    return fields


def _planning_cost_fields(model: str, row: dict[str, Any] | None = None) -> dict[str, Any]:
    row = dict(row or {})
    price = row.get("live_output_cost_per_mtok", row.get("output_cost_per_mtok"))
    if price is None and not str(model).startswith("mock-"):
        try:
            from model_selector.catalog.load import openrouter_price

            live = openrouter_price(str(model))
        except Exception:
            live = None
        if live and live.get("completion") is not None:
            price = float(live["completion"]) * 1_000_000
    if price is None and not str(model).startswith("mock-"):
        return {
            "planning_cost_usd": 0.01,
            "planning_price_unknown": True,
            "planning_cost_note": "price unknown; counted as the $0.01 planning assumption",
        }
    # Reading the code and suggesting models and cases writes about 8,000 tokens.
    cost = 0.0 if price is None else round(float(price) * 0.008, 6)
    return {"planning_cost_usd": cost, "planning_price_unknown": False, "planning_cost_note": ""}


def _strength(row: dict[str, Any]) -> tuple:
    name = str(row.get("model") or "").lower()
    flagship = 0
    for token, score in (("sonnet-5", 5), ("gpt-5", 5), ("opus", 4), ("sonnet-4.6", 3), ("gpt-4.1", 2)):
        if token in name:
            flagship = max(flagship, score)
    del flagship
    flagships = (
        "anthropic/claude-sonnet-5.6",
        "anthropic/claude-opus-4.6",
        "openai/gpt-5.6",
        "google/gemini-3-pro",
        "anthropic/claude-sonnet-4.6",
    )
    model = str(row.get("model") or "")
    try:
        rank = flagships.index(model)
    except ValueError:
        rank = len(flagships) + 1
    context = int(row.get("context_window") or row.get("context") or 0)
    price = float(row.get("planning_cost_usd") or 0.0)
    return (-rank, context, -price)


def _parse_budget(raw: str) -> float:
    text = raw.strip().replace("$", "").replace(",", "")
    try:
        value = float(text)
    except ValueError as exc:
        raise RuntimeError("Enter a budget in US dollars, e.g. 1 or $1.") from exc
    if not 0 < value < float("inf"):  # Also refuses "nan", which no spending check would stop.
        raise RuntimeError("Enter a budget above 0 in US dollars, e.g. 1 or $1.")
    return value


def _ask_target(prompt: str, *, share: bool) -> float | None:
    """A typed target, asked again until it can be used. Enter keeps the suggested number."""
    from model_selector.interactive import ask

    while True:
        raw = ask(prompt, optional=True).strip().lower()
        if not raw:
            return None
        try:
            value = float(raw.removesuffix("%" if share else "ms").strip())
        except ValueError:
            value = 0.0
        if share and 1 < value <= 100:
            value /= 100  # 80 and 80% both mean 0.8.
        if 0 < value <= (1 if share else 1e9):
            return value
        print("Type a number, like 0.8 or 80%." if share else "Type a number of milliseconds, like 200.", flush=True)


def _ask_missing_keys(repos: list[Path]) -> None:
    from model_selector.interactive import ask_secret

    if not found_gateways():
        key = ask_secret("No key was found. Paste your OpenRouter key. It stays hidden and is not saved: ").strip()
        if not key:
            raise RuntimeError("A key is required before any code is sent.")
        os.environ["OPENROUTER_API_KEY"] = key
    blob = _repo_text(repos).lower()
    needed = (
        ("groq", "GROQ_API_KEY", "Groq"),
        ("anthropic", "ANTHROPIC_API_KEY", "Anthropic"),
        ("openai", "OPENAI_API_KEY", "OpenAI"),
    )
    for token, env_name, label in needed:
        if token in blob and not os.environ.get(env_name):
            from model_selector.screens import print_next_steps

            print(f"One more thing before question 2: {label} key", flush=True)
            print(f"Your code calls {label}, but no {label} key is set.", flush=True)
            via_openrouter = bool(os.environ.get("OPENROUTER_API_KEY"))
            if via_openrouter:
                skip = f"skip; {label} models will be tested through OpenRouter instead"
            else:
                skip = f"skip; {label} models will not be tested"
            print_next_steps([("paste", f"your {label} key (hidden as you type)"), ("enter", skip), ("n", "stop")])
            key = ask_secret(f"Paste your {label} key, or press Enter to skip: ").strip()
            if key.lower() in {"n", "no"}:
                raise RuntimeError("Stopped. No plan was written.")
            if key:
                os.environ[env_name] = key


def _ask_targets(cfg: dict[str, Any]) -> None:
    from model_selector.interactive import ask
    from model_selector.screens import chosen as show_chosen, print_next_steps, print_section

    print_section("Question 3 of 8: Use the suggested accuracy and speed targets?")
    print(f"At least {int(SUGGESTED_ACCURACY * 100)}% of answers must be correct (required).", flush=True)
    print(f"Answers within {SUGGESTED_LATENCY_MS} ms (preferred: a slower model can still be picked, and is flagged).", flush=True)
    print_next_steps(
        [
            ("y", f"keep accuracy {SUGGESTED_ACCURACY:.2f} and {SUGGESTED_LATENCY_MS} ms"),
            ("c", "type new numbers"),
            ("n", "stop"),
        ]
    )
    answer = ask("Your choice: ", optional=True).strip().lower()
    if answer in {"n", "no"}:
        raise RuntimeError("Stopped. The targets were not accepted.")
    if answer in {"c", "change"}:
        accuracy = _ask_target("Accuracy target (for example 0.8): ", share=True)
        latency = _ask_target("Speed target in ms (for example 200): ", share=False)
        cfg.setdefault("targets", {"default": {}, "steps": {}})
        if accuracy:
            cfg["targets"]["default"]["accuracy"] = accuracy
        if latency:
            cfg["targets"]["default"]["latency_ms"] = latency
    default = (cfg.get("targets") or {}).get("default") or {}
    show_chosen(f"Targets: {float(default.get('accuracy') or 0) * 100:.0f}% accuracy, {float(default.get('latency_ms') or 0):.0f} ms")


_RANKINGS = {
    "1": ["accuracy", "cost", "speed"],
    "2": ["speed", "accuracy", "cost"],
    "3": ["cost", "accuracy", "speed"],
}


def _parse_order(text: str) -> list[str] | None:
    """"speed, cost, accuracy" -> that order. One word takes the usual order behind it."""
    words = [word for word in re.split(r"[\s,>]+", text.strip().lower()) if word]
    if not words or len(words) != len(set(words)) or any(word not in {"accuracy", "speed", "cost"} for word in words):
        return None
    if len(words) == 1:
        return next(order for order in _RANKINGS.values() if order[0] == words[0])
    return words + [word for word in ("accuracy", "cost", "speed") if word not in words]


def _ask_ranking(cfg: dict[str, Any]) -> None:
    from model_selector.interactive import ask
    from model_selector.screens import chosen as show_chosen, print_next_steps, print_section

    accuracy = float(((cfg.get("targets") or {}).get("default") or {}).get("accuracy") or SUGGESTED_ACCURACY)
    print_section("Question 4 of 8: How should we rank the models?")
    print(f"You asked for at least {accuracy * 100:.0f}% accuracy, so only models that reach it are ranked.", flush=True)
    print("Which matters most to you? The same ranking is used for every step.", flush=True)
    print_next_steps(
        [
            ("1", "rank accuracy first, then cost, then speed (default)"),
            ("2", "rank speed first, then accuracy, then cost"),
            ("3", "rank cost first, then accuracy, then speed"),
            ("4", "type your own order, such as speed, cost, accuracy"),
            ("n", "stop"),
        ]
    )
    order = None
    while order is None:
        answer = ask("Your choice: ", optional=True).strip().lower()
        if answer in {"n", "no"}:
            raise RuntimeError("Stopped. The ranking was not accepted.")
        if answer in {"", "y", "yes"}:
            order = _RANKINGS["1"]
        elif answer in _RANKINGS:
            order = _RANKINGS[answer]
        elif answer in {"4", "c", "change"}:
            order = _parse_order(ask("Your order: ", optional=True))
            if order is None:
                print("Use the words accuracy, speed and cost, each once.", flush=True)
        else:
            order = _parse_order(answer)
            if order is None:
                print("Type 1, 2, 3, 4 or n.", flush=True)
    usual = order in _RANKINGS.values()
    cfg["ranking"] = {"priority": order[0] if usual else "custom", "limits": dict(SUGGESTED_RANKING["limits"])}
    if not usual:
        cfg["ranking"]["order"] = list(order)
    show_chosen("Ranking: " + ", ".join(f"{index}. {name}" for index, name in enumerate(order, start=1)))


_CONNECTIONS = (
    ("4", "OpenRouter", "openrouter", "OPENROUTER_API_KEY", "an OpenRouter key"),
    ("1", "Anthropic", "anthropic", "ANTHROPIC_API_KEY", "an Anthropic key"),
    ("2", "OpenAI", "openai", "OPENAI_API_KEY", "an OpenAI key"),
    ("3", "LiteLLM proxy", "litellm", "LITELLM_BASE_URL", "a LiteLLM proxy"),
)


def _show_connections(repos: list[Path], notes: list[Any] | None = None) -> list[tuple]:
    notes = notes or []
    wanted = {note.provider for note in notes if note.provider}
    from model_selector.screens import console_supports_unicode, print_next_steps

    yes, no = ("✓", "✗") if console_supports_unicode() else ("*", "x")
    rows = list(_CONNECTIONS)
    if "groq" in wanted or "groq" in _repo_text(repos).lower() or os.environ.get("GROQ_API_KEY"):
        rows.append(("5", "Groq", "groq", "GROQ_API_KEY", "a Groq key"))
    listed = {provider for _key, _label, provider, _env, _what in rows}
    for _key, label, provider, env, _what in rows:
        print(f"  {yes if os.environ.get(env) else no} {label:<16} {'connected' if os.environ.get(env) else 'not connected'}", flush=True)
    for row in found_gateways():
        if row["provider"] not in listed:
            print(f"  {yes} {row['label']:<16} connected", flush=True)
    missing = sorted((row for row in rows if not os.environ.get(row[3])), key=lambda row: row[0])
    if notes:
        print("", flush=True)
        for note in notes:
            print(_wrapped(note.text), flush=True)
    actions = [(key, f"add {what} (recommended)") for key, _label, provider, _env, what in missing if provider in wanted]
    if found_gateways():
        actions.append(("y", "continue without comparing" if wanted else "continue with what is connected"))
    actions += [(key, f"add {what}") for key, _label, provider, _env, what in missing if provider not in wanted]
    print_next_steps(actions + [("n", "stop")])
    return missing


def _wrapped(text: str) -> str:
    import textwrap

    return textwrap.fill(text, 80, break_long_words=False, break_on_hyphens=False)


def _model_notices(repos: list[Path]) -> list[Any]:
    from model_selector.current_models import notices

    return notices(repos, {row["provider"] for row in found_gateways()})


def _connections_screen(repos: list[Path]) -> None:
    """Show what is connected and offer to add more. Every connection with a key is used."""
    from model_selector.interactive import ask, ask_secret
    from model_selector.screens import chosen as show_chosen, print_section

    print_section("Models")
    print("All connected services are used together to find models to test.", flush=True)
    print("Keys are used for this run only and are not saved.", flush=True)
    missing = _show_connections(repos, _model_notices(repos))
    tries = 0
    while True:
        answer = ask("Your choice: ", optional=True).strip().lower()
        if answer in {"n", "no"}:
            raise RuntimeError("Stopped. No plan was written.")
        if answer in {"", "y", "yes"}:
            if found_gateways():
                return
            tries += 1
            if tries >= 3:
                raise RuntimeError("No API key was found. A key is required before any code is sent.")
            print("Connect at least one service first.", flush=True)
            continue
        row = next((item for item in missing if item[0] == answer), None)
        if row is None:
            print("That is not one of the choices.", flush=True)
            continue
        _key, label, provider, env, _what = row
        if provider == "litellm":
            address = ask("LiteLLM proxy address (for example http://localhost:4000): ", optional=True).strip()
            if not address:
                continue
            os.environ[env] = address
            secret = ask_secret("Proxy key, or press Enter if it has none: ").strip()
            if secret:
                os.environ["LITELLM_API_KEY"] = secret
        else:
            secret = ask_secret(f"Paste your {label} key (hidden as you type): ").strip()
            if not secret:
                continue
            os.environ[env] = secret
        show_chosen(f"{label} added")
        print("", flush=True)
        missing = _show_connections(repos, _model_notices(repos))


def _planning_cost_text(row: dict[str, Any]) -> str:
    cost = float(row.get("planning_cost_usd") or 0.0)
    note = str(row.get("planning_cost_note") or "")
    if note:
        return f"about ${cost:.2f}; {note}"
    return f"about ${cost:.2f}"


def _limit_label(value: Any) -> str:
    text = str(value or "").strip().lower().replace(" ", "_")
    if text in {"hard", "must_meet", "must-meet"}:
        return "Must meet"
    if text in {"soft", "preferred"}:
        return "Preferred"
    return str(value)


def _repo_text(repos: list[Path]) -> str:
    chunks = []
    for repo in repos:
        root = Path(repo)
        if not root.exists():
            continue
        for path in list(root.rglob("*.py"))[:40]:
            try:
                chunks.append(path.read_text(encoding="utf-8", errors="replace")[:4000])
            except OSError:
                continue
    return "\n".join(chunks)
