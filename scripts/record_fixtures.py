#!/usr/bin/env python3
"""Record gateway replies for the offline replay test.

Default spend cap is $0.20. Keys and headers are stripped before anything is written.
This script makes live calls. Do not run it in CI.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tests" / "fixtures" / "recorded"


def main() -> int:
    parser = argparse.ArgumentParser(description="Record OpenRouter replies under a spend cap.")
    parser.add_argument("--budget", type=float, default=0.20)
    args = parser.parse_args()
    if args.budget > 0.20:
        raise SystemExit("Recording stops above $0.20.")
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise SystemExit("Set OPENROUTER_API_KEY to record. The key is not written to disk.")
    from model_selector.catalog.load import public_openrouter_models

    models = public_openrouter_models()
    OUT.mkdir(parents=True, exist_ok=True)
    safe = {
        "data": [
            {
                "id": model_id,
                "context_length": row.get("context_length"),
                "architecture": {"modality": row.get("modality")},
                "pricing": {"prompt": row.get("prompt"), "completion": row.get("completion")},
            }
            for model_id, row in models.items()
        ]
    }
    (OUT / "models.json").write_text(json.dumps(safe, indent=2), encoding="utf-8")
    print(f"Wrote model list under a ${args.budget:.2f} cap. Chat replies are recorded by the live smoke test.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
