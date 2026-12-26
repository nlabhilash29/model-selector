from __future__ import annotations

from typing import Any

import yaml

from model_selector.adapters.base import OutputAdapter


class LiteLLMAdapter(OutputAdapter):
    name = "litellm"

    def render(self, decisions: dict[str, Any]) -> str:
        model_list = []
        fallbacks = []
        seen = set()
        routes = {}
        for task in decisions.get("tasks") or []:
            task_id = task.get("task_id")
            pick = task.get("pick") or {}
            fallback = task.get("fallback") or {}
            alias = f"task-{task_id}"
            model = pick.get("model") or ""
            if pick.get("tier") == "code":
                routes[task_id] = {"tier": "code", "note": "Run the deterministic rule; do not call a model."}
                continue
            if alias not in seen:
                entry = {
                    "model_name": alias,
                    "litellm_params": {"model": model},
                }
                if pick.get("temperature") is not None:
                    entry["litellm_params"]["temperature"] = pick["temperature"]
                if pick.get("max_tokens") is not None:
                    entry["litellm_params"]["max_tokens"] = pick["max_tokens"]
                model_list.append(entry)
                seen.add(alias)
            fb_model = fallback.get("model")
            if fb_model and fallback.get("tier") != "human":
                fb_alias = f"{alias}-fallback"
                if fb_alias not in seen:
                    model_list.append({"model_name": fb_alias, "litellm_params": {"model": fb_model}})
                    seen.add(fb_alias)
                fallbacks.append({alias: [fb_alias]})
            routes[task_id] = {
                "model_name": alias,
                "tier": pick.get("tier"),
                "confidence_threshold": (fallback.get("when") or {}).get("confidence_below")
                if isinstance(fallback.get("when"), dict)
                else fallback.get("confidence_threshold"),
                "fallback": fallback,
            }
        doc = {
            "model_list": model_list,
            "router_settings": {"fallbacks": fallbacks} if fallbacks else {},
            "model_selector_routes": routes,
        }
        return yaml.safe_dump(doc, sort_keys=False)
