#!/usr/bin/env python3
"""Fail CI when CodeQL SARIF contains findings. Used when GitHub code scanning is off."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "codeql-results")
    files = sorted(root.glob("*.sarif")) if root.is_dir() else [root]
    if not files:
        print(f"no CodeQL SARIF files in {root}")
        return 1
    findings = []
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        for run in data.get("runs") or []:
            for result in run.get("results") or []:
                level = str(result.get("level") or "warning")
                if level not in {"error", "warning"}:
                    continue
                rule = result.get("ruleId") or "unknown"
                message = ((result.get("message") or {}).get("text") or "").splitlines()[0]
                location = ""
                locs = result.get("locations") or []
                if locs:
                    physical = locs[0].get("physicalLocation") or {}
                    uri = (physical.get("artifactLocation") or {}).get("uri") or ""
                    line = (physical.get("region") or {}).get("startLine") or ""
                    location = f"{uri}:{line} "
                findings.append(f"{location}{rule}: {message}")
    if findings:
        print("CodeQL findings:")
        print("\n".join(findings[:50]))
        return 1
    print("CodeQL SARIF clean")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
