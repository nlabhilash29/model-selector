"""Load prompt templates from the prompts/ folder."""

from __future__ import annotations

from string import Template

from helpdesk.config import Config


def render(config: Config, name: str, **values: object) -> str:
    path = config.path("prompts_dir") / f"{name}.txt"
    text = path.read_text(encoding="utf-8")
    safe = {key: "" if value is None else str(value) for key, value in values.items()}
    return Template(text).safe_substitute(safe)
