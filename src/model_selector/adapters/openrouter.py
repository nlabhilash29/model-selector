from __future__ import annotations

import json
from typing import Any

from model_selector.adapters.base import OutputAdapter


class OpenRouterAdapter(OutputAdapter):
    name = "openrouter"

    def render(self, decisions: dict[str, Any]) -> str:
        allowed = []
        routes = {}
        for task in decisions.get("tasks") or []:
            pick = task.get("pick") or {}
            fallback = task.get("fallback") or {}
            model = pick.get("model")
            if model and model not in allowed and pick.get("tier") != "code":
                allowed.append(model)
            fb = fallback.get("model")
            if fb and fb not in allowed and fallback.get("tier") != "human":
                allowed.append(fb)
            routes[task.get("task_id")] = {
                "model": model,
                "tier": pick.get("tier"),
                "provider_pin": pick.get("provider_pin"),
                "fallback": fallback,
            }
        doc = {
            "allowed_models": allowed,
            "routes": routes,
            "note": "Optional OpenRouter allow-list derived from model-decisions.yaml. The neutral file remains the source of truth.",
        }
        return json.dumps(doc, indent=2) + "\n"
