"""Parse a design doc (markdown, text, or PDF) into planned model-call tasks."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

from model_selector.infer import infer_task_type, slugify, suggested_grader
from model_selector.models import TaskSpec


def read_design(path: Path) -> str:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _read_pdf(path)
    if suffix in {".png", ".jpg", ".jpeg", ".webp", ".gif", ".svg"}:
        return _read_image(path)
    from model_selector.limits import MAX_SOURCE_BYTES, read_text_limited

    return read_text_limited(path, MAX_SOURCE_BYTES)


def _read_image(path: Path) -> str:
    """Derive design text from an uploaded diagram or screenshot.

    SVG text nodes and PNG text chunks are read directly. Other images use
    OCR when tesseract is installed. The extracted text is then parsed like
    any other design doc.
    """
    suffix = path.suffix.lower()
    if suffix == ".svg":
        raw = path.read_text(encoding="utf-8", errors="replace")
        texts = re.findall(r">([^<>]{2,400})<", raw)
        return "\n".join(t.strip() for t in texts if t.strip())
    if suffix == ".png":
        embedded = _png_text(path)
        if embedded.strip():
            return embedded
    raise ValueError(
        f"Could not read steps from {path.name} on the free path. "
        "SVG text and PNG text chunks are read locally. A raster screenshot needs --vision."
    )


def image_needs_vision(path: Path) -> bool:
    path = Path(path)
    if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp", ".gif"}:
        return False
    try:
        text = read_design(path)
    except ValueError:
        return True
    return not text.strip()


def _png_text(path: Path) -> str:
    data = path.read_bytes()
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ""
    chunks = []
    offset = 8
    while offset + 8 <= len(data):
        length = int.from_bytes(data[offset : offset + 4], "big")
        kind = data[offset + 4 : offset + 8]
        start = offset + 8
        end = start + length
        if end > len(data):
            break
        payload = data[start:end]
        if kind == b"tEXt" and b"\x00" in payload:
            chunks.append(payload.split(b"\x00", 1)[1].decode("latin-1", errors="replace"))
        elif kind == b"iTXt" and b"\x00" in payload:
            chunks.append(payload.split(b"\x00")[-1].decode("utf-8", errors="replace"))
        offset = end + 4
    return "\n".join(chunks)




def _read_pdf(path: Path) -> str:
    from pypdf import PdfReader

    from model_selector.limits import MAX_PDF_BYTES, MAX_PDF_PAGES, LimitExceeded

    if path.stat().st_size > MAX_PDF_BYTES:
        raise LimitExceeded("PDF is larger than the size limit")
    reader = PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages):
        if i >= MAX_PDF_PAGES:
            break
        pages.append(page.extract_text() or "")
    return "\n".join(pages)


def parse_design(text: str) -> list[TaskSpec]:
    tasks = _parse_yaml_blocks(text)
    if tasks:
        return tasks
    tasks = _parse_task_sections(text)
    if tasks:
        return tasks
    return []


def parse_design_file(path: Path) -> list[TaskSpec]:
    return parse_design(read_design(path))


def _parse_yaml_blocks(text: str) -> list[TaskSpec]:
    tasks: list[TaskSpec] = []
    for match in re.finditer(r"```ya?ml\n(.*?)```", text, re.S | re.I):
        try:
            data = yaml.safe_load(match.group(1))
        except Exception:  # nosec B112
            continue
        tasks.extend(_tasks_from_yaml(data))
    # Front-matter
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            try:
                data = yaml.safe_load(text[3:end])
                tasks.extend(_tasks_from_yaml(data))
            except Exception:  # nosec B110
                pass
    return tasks


def _tasks_from_yaml(data: Any) -> list[TaskSpec]:
    if isinstance(data, dict) and "tasks" in data:
        data = data["tasks"]
    if isinstance(data, dict) and data.get("id"):
        data = [data]
    if not isinstance(data, list):
        return []
    tasks = []
    for item in data:
        if isinstance(item, dict) and (item.get("id") or item.get("name")):
            if not item.get("id"):
                item = {**item, "id": slugify(str(item.get("name")))}
            if not item.get("name"):
                item = {**item, "name": item["id"]}
            if not item.get("task_type"):
                item = {**item, "task_type": infer_task_type(str(item))}
            tasks.append(TaskSpec.from_dict(item))
    return tasks


_SECTION = re.compile(r"^###\s+(.+)$", re.M)


def _parse_task_sections(text: str) -> list[TaskSpec]:
    matches = list(_SECTION.finditer(text))
    if not matches:
        return []
    tasks = []
    for i, match in enumerate(matches):
        title = match.group(1).strip()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end]
        fields = _kv_fields(body)
        task_id = fields.get("id") or slugify(title)
        task_type = fields.get("task_type") or infer_task_type(title + "\n" + body)
        examples = _parse_examples(body)
        choices = _split_list(fields.get("choices") or "")
        rubric = _split_list(fields.get("rubric") or "")
        field_names = _split_list(fields.get("fields") or "")
        code_eligible = str(fields.get("code_eligible") or "").lower() in {"true", "yes", "1"}
        if "this should be code" in body.lower() or task_type == "code":
            code_eligible = True
        suggested = _split_list(fields.get("suggested_tiers") or "")
        tasks.append(
            TaskSpec(
                id=task_id,
                name=fields.get("name") or title,
                task_type=task_type,
                description=fields.get("description") or body.strip()[:400],
                question=fields.get("question") or "",
                choices=choices,
                rubric=rubric,
                fields=field_names,
                quality_bar=float(fields.get("quality_bar") or 0.85),
                confidence_threshold=float(fields.get("confidence_threshold") or 0.6),
                fallback=fields.get("fallback") or "frontier",
                code_eligible=code_eligible,
                suggested_tiers=suggested,
                grader=fields.get("grader") or suggested_grader(task_type),
                prompt=fields.get("prompt") or "",
                examples=examples,
                volume=fields.get("volume") or "medium",
                latency_budget_ms=float(fields["latency_budget_ms"]) if fields.get("latency_budget_ms") else None,
                cost_sensitivity=fields.get("cost_sensitivity") or "medium",
                structured_output=str(fields.get("structured_output") or "").lower() in {"true", "yes", "1"},
                reasoning_depth=fields.get("reasoning_depth") or "medium",
            )
        )
    return tasks


def _kv_fields(body: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    for line in body.splitlines():
        match = re.match(r"\s*[-*]?\s*([A-Za-z0-9_]+)\s*:\s*(.+)$", line)
        if match:
            fields[match.group(1).strip()] = match.group(2).strip()
    return fields


def _split_list(value: str) -> list[str]:
    if not value:
        return []
    return [part.strip() for part in re.split(r"[,|]", value) if part.strip()]


def _parse_examples(body: str) -> list[dict[str, Any]]:
    examples = []
    current: dict[str, Any] | None = None
    for line in body.splitlines():
        start = re.match(r"\s*[-*]\s*input\s*:\s*(.+)$", line, re.I)
        if start:
            if current:
                examples.append(current)
            current = {"input": _maybe_json(start.group(1).strip())}
            continue
        if current is not None:
            exp = re.match(r"\s*expected\s*:\s*(.+)$", line, re.I)
            if exp:
                current["expected"] = _maybe_json(exp.group(1).strip())
    if current:
        examples.append(current)
    return examples


def _maybe_json(value: str) -> Any:
    import json

    if value.startswith("{") or value.startswith("["):
        try:
            return json.loads(value)
        except Exception:
            return value
    if (value.startswith('"') and value.endswith('"')) or (value.startswith("'") and value.endswith("'")):
        return value[1:-1]
    return value


def _parse_headings(text: str) -> list[TaskSpec]:
    tasks = []
    for match in re.finditer(r"^##\s+(.+)$", text, re.M):
        title = match.group(1).strip()
        if title.lower() in {"tasks", "overview", "examples", "notes"}:
            continue
        task_type = infer_task_type(title)
        tasks.append(
            TaskSpec(
                id=slugify(title),
                name=title,
                task_type=task_type,
                description=title,
                code_eligible=task_type == "code",
            )
        )
    return tasks
