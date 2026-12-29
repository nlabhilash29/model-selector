"""Generic runtime plugin interface.

The core loads a user pipeline or an example plugin. It does not import any
product-specific architecture. A repo plugin.py executes code, so it loads
only after an explicit opt-in.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any, Protocol

from model_selector.models import EvalCase, TaskSpec

_ALLOW_PLUGIN = False


def set_allow_plugin(allowed: bool) -> None:
    global _ALLOW_PLUGIN
    _ALLOW_PLUGIN = bool(allowed)


def plugin_allowed() -> bool:
    return _ALLOW_PLUGIN


class RuntimePlugin(Protocol):
    def units(self) -> list[dict[str, Any]]: ...
    def tasks(self) -> list[TaskSpec]: ...
    def cases(self) -> dict[str, list[EvalCase]]: ...
    def dry_run(self, *, offline: bool) -> dict[str, Any]: ...
    def run(self, *, offline: bool, out_dir: Path | None, require_calibration: bool) -> dict[str, Any]: ...


def load_plugin(
    example_dir: Path,
    *,
    allow_plugin: bool | None = None,
    cases_path: Path | None = None,
) -> RuntimePlugin:
    root = Path(example_dir)
    plugin_path = root / "plugin.py"
    if plugin_path.exists():
        allowed = _ALLOW_PLUGIN if allow_plugin is None else bool(allow_plugin)
        if not allowed:
            raise RuntimeError(
                f"{plugin_path} executes code from the scanned repository. "
                "Review it, then re-run with --allow-plugin."
            )
        print(
            f"WARNING: loading {plugin_path} executes repository code in this process.",
            file=sys.stderr,
        )
        spec = importlib.util.spec_from_file_location(f"runtime_plugin_{root.name}", plugin_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Cannot load plugin from {plugin_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        factory = getattr(module, "create_plugin", None)
        if factory is None:
            raise RuntimeError(f"{plugin_path} must define create_plugin()")
        return factory(root)
    if (root / "pipeline.yaml").exists():
        from model_selector.runtime.pipeline import GenericPipeline

        return GenericPipeline(root, cases_path=cases_path)
    raise RuntimeError(f"{root} has neither plugin.py nor pipeline.yaml")


def is_caseless_draft(path: Path, declared_ids: list[str] | None = None) -> bool:
    """A pipeline.yaml this tool drafted from a code scan, with nothing to test it on.

    With declared_ids, only a draft that is also missing one of those steps counts.
    """
    root = Path(path)
    if root.is_file():
        root = root.parent
    pipeline = root / "pipeline.yaml"
    if (root / "plugin.py").exists() or not pipeline.exists():
        return False
    import yaml

    try:
        doc = yaml.safe_load(pipeline.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return False
    if not (isinstance(doc, dict) and doc.get("draft") and not doc.get("cases")):
        return False
    if declared_ids is None:
        return True
    from model_selector.runstate import steps_match

    listed = [str(step.get("id") or "") for unit in doc.get("units") or [] for step in unit.get("steps") or []]
    return any(not any(steps_match(have, want) for have in listed) for want in declared_ids)


def example_has_runtime(path: Path) -> bool:
    root = Path(path)
    if root.is_file():
        root = root.parent
    return (root / "plugin.py").exists() or (root / "pipeline.yaml").exists()
