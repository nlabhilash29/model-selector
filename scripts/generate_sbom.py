#!/usr/bin/env python3
"""Write a CycloneDX-like SBOM from a hash-pinned requirements lockfile."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path


def parse_lock(path: Path) -> list[dict]:
    components = []
    current = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("--hash="):
            if current is not None:
                current.setdefault("hashes", []).append(line.split("=", 1)[1].rstrip(" \\"))
            continue
        name = line.split("==", 1)[0].split("[", 1)[0].strip()
        version = ""
        if "==" in line:
            version = line.split("==", 1)[1].split(" ", 1)[0].split("\\", 1)[0].strip()
        current = {"type": "library", "name": name, "version": version}
        components.append(current)
    return components


def main() -> int:
    lock = Path(sys.argv[1] if len(sys.argv) > 1 else "requirements.lock")
    dest = Path(sys.argv[2] if len(sys.argv) > 2 else "sbom.json")
    doc = {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "metadata": {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "component": {"type": "application", "name": "model-selector"},
        },
        "components": parse_lock(lock),
    }
    dest.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
