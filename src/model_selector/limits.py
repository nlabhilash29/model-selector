"""Hard limits that keep untrusted files and responses from exhausting the process."""

from __future__ import annotations

from pathlib import Path

MAX_SOURCE_BYTES = 2 * 1024 * 1024
MAX_LOG_BYTES = 20 * 1024 * 1024
MAX_YAML_BYTES = 1 * 1024 * 1024
MAX_JSON_BYTES = 20 * 1024 * 1024
MAX_PDF_BYTES = 10 * 1024 * 1024
MAX_PDF_PAGES = 80
MAX_HTTP_BYTES = 8 * 1024 * 1024
MAX_LINE_CHARS = 8_000
MAX_SCRUB_CHARS = 200_000
MAX_JUDGE_CHARS = 20_000
MAX_REGEX_CHARS = 32_000
MAX_YAML_ALIASES = 50


class LimitExceeded(RuntimeError):
    pass


def read_text_limited(path: Path, max_bytes: int, *, encoding: str = "utf-8") -> str:
    path = Path(path)
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise LimitExceeded(f"cannot stat {path.name}") from exc
    if size > max_bytes:
        raise LimitExceeded(f"{path.name} is larger than the {max_bytes} byte limit")
    data = path.read_bytes()
    if len(data) > max_bytes:
        raise LimitExceeded(f"{path.name} is larger than the {max_bytes} byte limit")
    return data.decode(encoding)


def clip(text: str, max_chars: int) -> str:
    if text is None:
        return ""
    if len(text) <= max_chars:
        return text
    return text[:max_chars]
