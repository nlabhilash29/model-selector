"""Load playbooks, policy, knowledge articles, and the error catalog."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from helpdesk.config import Config


class Catalog:
    def __init__(self, config: Config) -> None:
        self.playbooks = json.loads(config.path("playbooks_path").read_text(encoding="utf-8"))["playbooks"]
        self.policy = json.loads(config.path("policy_path").read_text(encoding="utf-8"))
        self.articles = json.loads(config.path("knowledge_path").read_text(encoding="utf-8"))["articles"]
        self.errors = json.loads(config.path("error_catalog_path").read_text(encoding="utf-8"))

    def playbook(self, playbook_id: str) -> dict[str, Any] | None:
        for row in self.playbooks:
            if row["id"] == playbook_id:
                return row
        return None

    def articles_for(self, playbook_id: str) -> list[dict[str, Any]]:
        return [row for row in self.articles if playbook_id in row.get("playbooks", [])]
