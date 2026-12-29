"""Local privacy helpers. Raw records stay on disk with restricted permissions."""

from __future__ import annotations

import os
import re
import shutil
import time
from pathlib import Path
from typing import Any

from model_selector.pii import scrub
from model_selector.secrets import redact_text

DATA_DIR = Path(".model-selector") / "data"
DEFAULT_RETENTION_HOURS = 24


def scrub_record(value: Any, *, allow_unscrubbed: bool = False) -> Any:
    if allow_unscrubbed:
        return value
    return scrub(value)


def scrub_stats(values: list[Any]) -> dict[str, int]:
    """Counts only. Never returns sample text."""
    scrubbed = [scrub(v) for v in values]
    changed = sum(1 for before, after in zip(values, scrubbed) if before != after)
    return {"records": len(values), "records_changed_by_scrub": changed}


def restrict_dir(path: Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass
    return path


def restrict_file(path: Path) -> Path:
    path = Path(path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return path


def safe_write_text(path: Path, text: str, *, scrubbed: bool = True) -> Path:
    path = Path(path)
    restrict_dir(path.parent)
    payload = scrub(text) if scrubbed else text
    if not isinstance(payload, str):
        payload = str(payload)
    path.write_text(payload, encoding="utf-8")
    restrict_file(path)
    return path


def data_dir() -> Path:
    parent = restrict_dir(DATA_DIR.parent)
    restrict_dir(parent)
    return restrict_dir(DATA_DIR)


def store_pulled(name: str, payload: str) -> Path:
    if "/" in name or "\\" in name or name.startswith("."):
        raise RuntimeError("refusing an unsafe pulled-data file name")
    path = data_dir() / name
    # Pulled payloads are count-only metadata from callers; still scrub.
    return safe_write_text(path, payload if isinstance(payload, str) else str(payload), scrubbed=True)


def cleanup_data() -> int:
    if not DATA_DIR.exists():
        return 0
    count = sum(1 for item in DATA_DIR.rglob("*") if item.is_file())
    shutil.rmtree(DATA_DIR)
    return count


def enforce_retention(root: Path | None = None, max_age_hours: int | None = None) -> int:
    """Delete restricted run data older than the retention window."""
    hours = max_age_hours
    if hours is None:
        try:
            hours = int(os.environ.get("MODEL_SELECTOR_RETENTION_HOURS") or DEFAULT_RETENTION_HOURS)
        except ValueError:
            hours = DEFAULT_RETENTION_HOURS
    base = Path(root) if root else DATA_DIR
    if not base.exists():
        return 0
    cutoff = time.time() - max(1, hours) * 3600
    removed = 0
    for item in list(base.rglob("*")):
        if item.is_file() and item.stat().st_mtime < cutoff:
            item.unlink()
            removed += 1
    return removed


def _looks_like_secret(text: str) -> bool:
    import re

    patterns = (
        r"(?i)\bbearer\s+[A-Za-z0-9._\-+/=]{8,}",
        r"(?i)\bapi-key\b\s*[:=]",
        r"\b(?:sk-|rk-|sk-ant-|sk-or-)[A-Za-z0-9_\-]{8,}",
        r"\bAKIA[0-9A-Z]{16}\b",
        r"(?i)\bauthorization\b\s*[:=]",
    )
    return any(re.search(pattern, text) for pattern in patterns)


_PATH_TOKEN = re.compile(r"(?:[A-Za-z]:)?[\\/][^\s'\",:]+")


def _scrub_keeping_paths(text: str) -> str:
    """Scrub text, leaving paths that exist on this machine readable.

    A folder named with digits is not a phone number.
    """
    kept: list[str] = []

    def hold(match: re.Match[str]) -> str:
        token = match.group(0).rstrip(".)]")
        try:
            real = len(token) > 1 and Path(token).exists()
        except (OSError, ValueError):
            real = False
        if not real:
            return match.group(0)
        kept.append(token)
        return f"\x00{len(kept) - 1}\x00" + match.group(0)[len(token) :]

    cleaned = scrub(_PATH_TOKEN.sub(hold, text))
    return re.sub("\x00(\\d+)\x00", lambda m: kept[int(m.group(1))], cleaned)


def safe_error(exc: BaseException) -> str:
    text = redact_text(str(exc))
    text = _scrub_keeping_paths(text) if isinstance(text, str) else str(text)
    lowered = text.lower()
    if _looks_like_secret(text):
        return "request failed; details withheld because they may contain a credential"
    if len(text) > 300:
        return text[:300] + "…"
    return text
