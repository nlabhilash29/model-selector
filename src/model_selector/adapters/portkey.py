"""Write model decisions into a Portkey gateway config.

Schema follows Portkey's documented config object:
https://portkey.ai/docs/api-reference/inference-api/config-object

- `strategy.mode` is `conditional` so each task can route separately.
- Each task target uses `strategy.mode` `fallback` with the picked model first
  and the fallback model second.
- Models are written as `@provider/model` when the decision stores a
  `provider/model` slug. Replace the slug with the Portkey provider slug
  from the Model Catalog if it differs.
"""

from __future__ import annotations

import json
from typing import Any

from model_selector.adapters.base import OutputAdapter


class PortkeyAdapter(OutputAdapter):
    name = "portkey"

    def render(self, decisions: dict[str, Any]) -> str:
        targets: list[dict[str, Any]] = []
        conditions: list[dict[str, Any]] = []
        code_tasks: list[str] = []
        default_name = None

        for task in decisions.get("tasks") or []:
            task_id = str(task.get("task_id") or "")
            pick = task.get("pick") or {}
            fallback = task.get("fallback") or {}
            if pick.get("tier") == "code" or not pick.get("model"):
                code_tasks.append(task_id)
                continue
            route_targets = [_target(pick)]
            fb_model = fallback.get("model")
            if fb_model and fallback.get("tier") != "human":
                route_targets.append(_target(fallback))
            route: dict[str, Any] = {"name": task_id}
            if len(route_targets) == 1:
                route.update(route_targets[0])
            else:
                route["strategy"] = {"mode": "fallback", "on_status_codes": [429, 500, 502, 503, 504]}
                route["targets"] = route_targets
            targets.append(route)
            conditions.append(
                {
                    "query": {"metadata.task_id": {"$eq": task_id}},
                    "then": task_id,
                }
            )
            if default_name is None:
                default_name = task_id

        if not targets:
            config: dict[str, Any] = {
                "strategy": {"mode": "single"},
                "passthrough": True,
            }
        else:
            config = {
                "strategy": {
                    "mode": "conditional",
                    "conditions": conditions,
                    "default": default_name,
                },
                "targets": targets,
                "retry": {"attempts": 2, "on_status_codes": [429, 500, 502, 503]},
            }

        doc = {
            "portkey_config": config,
            "model_selector": {
                "source": "model-decisions.yaml",
                "route_on": "metadata.task_id",
                "code_tasks": code_tasks,
                "note": (
                    "Send metadata.task_id on the Portkey request so the conditional "
                    "strategy selects the task route. Code tasks are listed separately "
                    "and should not call a model. Confidence fallback is an application "
                    "check; Portkey fallback here covers provider errors."
                ),
            },
        }
        return json.dumps(doc, indent=2) + "\n"


def _target(spec: dict[str, Any]) -> dict[str, Any]:
    model = str(spec.get("model") or "")
    target: dict[str, Any] = {"override_params": {"model": _portkey_model(model)}}
    if spec.get("temperature") is not None:
        target["override_params"]["temperature"] = spec["temperature"]
    if spec.get("max_tokens") is not None:
        target["override_params"]["max_tokens"] = spec["max_tokens"]
    return target


def _portkey_model(model: str) -> str:
    if not model or model.startswith("@"):
        return model
    if "/" in model:
        return "@" + model
    return model
