"""Small in-memory context graph of employees, devices, and apps."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class ContextGraph:
    def __init__(self, path: Path) -> None:
        data = json.loads(path.read_text(encoding="utf-8"))
        self.employees = {row["id"]: row for row in data["employees"]}
        self.devices = {row["id"]: row for row in data["devices"]}
        self.apps = {row["id"]: row for row in data["apps"]}
        self.network = data["network"]

    def employee(self, employee_id: str) -> dict[str, Any] | None:
        return self.employees.get(employee_id)

    def device_for(self, employee: dict[str, Any] | None) -> dict[str, Any] | None:
        if not employee:
            return None
        return self.devices.get(employee.get("device_id", ""))

    def find_employees(self, query: str) -> list[dict[str, Any]]:
        needle = query.strip().lower()
        if not needle or needle in {"me", "i", "myself"}:
            return []
        hits = []
        for row in self.employees.values():
            hay = f"{row['name']} {row['email']} {row['id']}".lower()
            if needle in hay or any(part and part in hay for part in needle.split()):
                hits.append(row)
        # Prefer exact first-name collisions to stay visible for the pick-one step.
        exact = [row for row in hits if needle == row["name"].split()[0].lower() or needle == row["name"].lower()]
        return exact or hits

    def find_apps(self, query: str) -> list[dict[str, Any]]:
        needle = query.strip().lower()
        if not needle:
            return []
        hits = []
        for row in self.apps.values():
            names = [row["name"].lower(), row["id"].lower(), *[alias.lower() for alias in row.get("aliases", [])]]
            if any(needle == name or needle in name or name in needle for name in names):
                hits.append(row)
        return hits

    def find_devices(self, query: str) -> list[dict[str, Any]]:
        needle = query.strip().lower()
        if not needle:
            return []
        hits = []
        for row in self.devices.values():
            hay = f"{row['hostname']} {row['id']} {row['os']}".lower()
            if needle in hay or any(token in hay for token in ("laptop", "mac", "windows") if token in needle):
                hits.append(row)
        return hits

    def network_for(self, employee: dict[str, Any] | None) -> dict[str, Any]:
        location = (employee or {}).get("location", "Remote")
        key = {
            "San Francisco": "sf-office",
            "Austin": "austin-office",
            "New York": "nyc-office",
            "Seattle": "seattle-office",
        }.get(location, "remote")
        return {"site": key, **self.network[key]}

    def seats_available(self, app: dict[str, Any] | None) -> int:
        if not app:
            return -1
        if app.get("license") == "site":
            return 999
        return max(0, int(app["seats_total"]) - int(app["seats_used"]))
