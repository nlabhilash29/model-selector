"""Context-graph lookups. Name matching is code; ambiguous picks stay with decision model."""

from __future__ import annotations

from typing import Any


def index_graph(graph: dict[str, Any]) -> dict[str, dict[str, dict[str, Any]]]:
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for kind in ("persons", "devices", "applications", "groups", "sites", "services", "accounts"):
        out[kind] = {str(row["id"]): row for row in graph.get(kind) or [] if row.get("id")}
    return out


def _mentioned(text: str, name: str) -> bool:
    import re

    if not name:
        return False
    return re.search(r"(?<![a-z0-9])" + re.escape(name.lower()) + r"(?![a-z0-9])", text.lower()) is not None


def find_persons(graph: dict[str, Any], text: str) -> list[dict[str, Any]]:
    hits = []
    for person in graph.get("persons") or []:
        name = str(person.get("name") or "")
        aliases = [name] + list(person.get("aliases") or [])
        if any(_mentioned(text, alias) for alias in aliases if alias):
            hits.append(person)
    if hits:
        return hits
    # A bare first name is ambiguous on purpose: "Jordan" matches Hale and Hall.
    lower = text.lower()
    first_hits = []
    for person in graph.get("persons") or []:
        first = str(person.get("name") or "").split(" ")[0]
        if first and _mentioned(lower, first):
            first_hits.append(person)
    return first_hits


def find_named(graph: dict[str, Any], kind: str, text: str) -> list[dict[str, Any]]:
    lower = text.lower()
    hits = []
    for row in graph.get(kind) or []:
        names = [str(row.get("name") or ""), str(row.get("id") or "")] + list(row.get("aliases") or [])
        if any(name and _mentioned(text, name) for name in names):
            hits.append(row)
    return hits


def person_by_id(graph: dict[str, Any], person_id: str | None) -> dict[str, Any] | None:
    if not person_id:
        return None
    for person in graph.get("persons") or []:
        if person.get("id") == person_id:
            return person
    return None


def device_for(graph: dict[str, Any], person: dict[str, Any] | None, hint: str | None = None) -> dict[str, Any] | None:
    devices = list(graph.get("devices") or [])
    owned = [d for d in devices if person and d.get("owner") == person.get("id")]
    pool = owned or devices
    if hint and hint.lower() not in {"laptop", "unknown-device", "device"}:
        for device in pool:
            blob = f"{device.get('id')} {device.get('name')} {device.get('hostname')}".lower()
            if hint.lower() in blob:
                return device
    if owned:
        return owned[0]
    if hint:
        for device in devices:
            blob = f"{device.get('id')} {device.get('name')} {device.get('hostname')}".lower()
            if hint.lower() in blob:
                return device
    return None


def app_by_name(graph: dict[str, Any], name: str | None) -> dict[str, Any] | None:
    if not name:
        return None
    lower = name.lower()
    for app in graph.get("applications") or []:
        names = [str(app.get("name") or ""), str(app.get("id") or "")] + list(app.get("aliases") or [])
        if any(n.lower() == lower or n.lower() in lower or lower in n.lower() for n in names if n):
            return app
    return None


def groups_for_app(graph: dict[str, Any], app: dict[str, Any] | None, access: str | None = None) -> list[dict[str, Any]]:
    if not app:
        return []
    wanted = set(app.get("groups") or [])
    rows = [g for g in graph.get("groups") or [] if g.get("id") in wanted or g.get("app") == app.get("id")]
    if access:
        preferred = [g for g in rows if access.lower() in str(g.get("grants") or g.get("name") or "").lower()]
        return preferred or rows
    return rows


def facts_for(
    graph: dict[str, Any],
    *,
    person: dict[str, Any] | None,
    app: dict[str, Any] | None,
    device: dict[str, Any] | None,
    scenario: dict[str, Any],
) -> dict[str, Any]:
    world = dict(scenario.get("world") or {})
    site = None
    if person:
        site = next((s for s in graph.get("sites") or [] if s.get("id") == person.get("site")), None)
    seats = None
    if app:
        seats = world.get("seats_free", app.get("seats_free"))
    return {
        "person_id": person.get("id") if person else None,
        "person_name": person.get("name") if person else None,
        "employment": (person or {}).get("employment"),
        "role": (person or {}).get("role"),
        "department": (person or {}).get("department"),
        "account": (person or {}).get("account"),
        "device_id": (device or {}).get("id"),
        "device_name": (device or {}).get("name"),
        "intune_compliant": world.get("intune_compliant", (device or {}).get("intune_compliant")),
        "app_id": (app or {}).get("id"),
        "app_name": (app or {}).get("name"),
        "app_version": world.get("app_version", (app or {}).get("version")),
        "seats_free": seats,
        "site": (site or {}).get("name") or (person or {}).get("site"),
        "network": world.get("network") or (site or {}).get("network"),
        "confidential": bool(world.get("confidential") or (app or {}).get("confidential")),
        "live_system": bool(world.get("live_system")),
        "affected_count": int(world.get("affected_count") or 1),
    }


def catalog_names(graph: dict[str, Any]) -> list[str]:
    names = []
    for kind in ("applications", "groups", "sites", "services", "devices"):
        for row in graph.get(kind) or []:
            if row.get("name"):
                names.append(str(row["name"]))
    return names
