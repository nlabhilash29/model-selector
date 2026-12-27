"""Optional vision extraction for raster architecture diagrams."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any, Callable

from model_selector.gates import require
from model_selector.models import Candidate, TaskSpec
from model_selector.providers.base import get_provider

VisionFn = Callable[[Path, dict[str, Any]], str]

_OVERRIDE: VisionFn | None = None

PROMPT = (
    "Read this architecture diagram. Return markdown only. "
    "List each step as a ### heading with task_type, and say whether the step "
    "is a code rule or a model decision. Do not invent steps that are not in the image."
)


def set_vision_override(fn: VisionFn | None) -> None:
    global _OVERRIDE
    _OVERRIDE = fn


def extract_design_with_vision(path: Path, cfg: dict[str, Any], *, offline: bool = False) -> str:
    """Send a raster image to the user's vision model after the send gate."""
    require(
        "send",
        {
            "purpose": "vision extraction of an architecture diagram",
            "file": path.name,
            "model": cfg.get("vision_model") or "",
            "host": cfg.get("vision_provider") or cfg.get("provider") or "",
        },
    )
    if _OVERRIDE is not None:
        return _OVERRIDE(path, cfg)
    if offline:
        raise RuntimeError("Vision extraction needs a configured vision model. Offline runs cannot call a gateway.")
    model = str(cfg.get("vision_model") or "")
    if not model:
        raise RuntimeError("Set vision_model in config before sending a diagram to a vision model.")
    provider_name = str(cfg.get("vision_provider") or cfg.get("provider") or "")
    if not provider_name:
        raise RuntimeError("Set vision_provider or provider before sending a diagram. Nothing is chosen for you.")
    provider = get_provider(provider_name, offline=False)
    raw = path.read_bytes()
    mime = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp", ".gif": "image/gif"}.get(
        path.suffix.lower(), "application/octet-stream"
    )
    data_url = f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")
    candidate = Candidate(id="vision", tier="frontier", model=model, provider=provider_name, family="vision")
    task = TaskSpec(id="vision-extract", name="vision-extract", task_type="writing")
    # Providers send text prompts. The image is attached by the vision helper when the host supports it.
    if not hasattr(provider, "complete_vision"):
        raise RuntimeError("The configured gateway provider cannot send images. Set vision_provider to a vision-capable host.")
    output = provider.complete_vision(candidate, task, PROMPT, data_url)
    if output.error:
        raise RuntimeError(output.error)
    return output.text or ""
