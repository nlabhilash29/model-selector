"""The core derives steps from a repo scan, a design doc, a PDF, or an image."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

from model_selector.design import parse_design_file
from model_selector.runtime.pipeline import GenericPipeline
from model_selector.runtime.plugin import load_plugin
from model_selector.scanners.scan import scan_repo

ROOT = Path(__file__).resolve().parents[1]
BOT = ROOT / "examples" / "support-ticket-bot"

DESIGN = """# Support ticket bot

### classify-ticket
- id: classify-ticket
- task_type: pick_one
- choices: billing, bug, how_to
- question: Classify the ticket

### draft-reply
- id: draft-reply
- task_type: writing
- question: Write a short reply
"""


def test_core_runs_support_ticket_bot_without_a_context_graph(tmp_path: Path):
    plugin = load_plugin(BOT)
    assert isinstance(plugin, GenericPipeline)
    units = plugin.units()
    assert units[0]["id"] == "support-ticket-bot"
    step_ids = [s["id"] for s in units[0]["steps"]]
    assert step_ids == ["classify-ticket", "lookup-account", "draft-reply"]
    assert not (BOT / "context-graph.yaml").exists()
    plan = plugin.dry_run(offline=True)
    assert plan["calibration_text"].startswith("Step calibration")
    report = plugin.run(offline=True, out_dir=tmp_path, require_calibration=False)
    assert "classify-ticket" in report["per_step"]
    assert "lookup-account" in report["code_steps"]


def test_code_scan_derives_steps_from_a_repo(tmp_path: Path):
    repo = tmp_path / "ticket-bot"
    repo.mkdir()
    (repo / "classify.py").write_text(
        "from openai import OpenAI\n"
        "client = OpenAI()\n"
        "def classify_ticket(text):\n"
        "    return client.chat.completions.create(model='openai/gpt-4o-mini', messages=[{'role':'user','content': text}])\n",
        encoding="utf-8",
    )
    sites = scan_repo(repo)
    assert sites
    assert any(site.model == "openai/gpt-4o-mini" for site in sites)


def test_pdf_design_derives_steps(tmp_path: Path):
    pdf = tmp_path / "design.pdf"
    _write_text_pdf(pdf, DESIGN)
    tasks = parse_design_file(pdf)
    ids = [t.id for t in tasks]
    assert "classify-ticket" in ids
    assert "draft-reply" in ids


def test_image_design_derives_steps(tmp_path: Path):
    image = tmp_path / "architecture.png"
    _write_png_with_text(image, DESIGN)
    tasks = parse_design_file(image)
    ids = [t.id for t in tasks]
    assert "classify-ticket" in ids
    assert "draft-reply" in ids


def test_raster_diagram_uses_mocked_vision_after_send_gate(tmp_path: Path):
    from model_selector.gates import ApprovalRequired, configure
    from model_selector.modes import plan
    from model_selector.vision import set_vision_override

    image = tmp_path / "screenshot.png"
    _write_png_without_text(image)
    seen = {}

    def fake_vision(path, cfg):
        seen["file"] = path.name
        return DESIGN

    set_vision_override(fake_vision)
    try:
        configure(flags=set(), approver="test", audit_path=tmp_path / "approvals.jsonl")
        try:
            plan(image, out_dir=tmp_path / "blocked", offline=True, vision=True, config_path=ROOT / "examples" / "support-ticket-bot" / "model-selector.yaml")
            assert False, "send gate should block the vision call"
        except ApprovalRequired:
            assert "file" not in seen
        configure(flags={"send"}, approver="test", audit_path=tmp_path / "approvals.jsonl")
        result = plan(image, out_dir=tmp_path / "vision", offline=True, vision=True, config_path=ROOT / "examples" / "support-ticket-bot" / "model-selector.yaml")
        assert result["status"] == "awaiting_step_confirmation"
        assert "classify-ticket" in result["tasks"]
        assert "draft-reply" in result["tasks"]
        assert (tmp_path / "vision" / "derived-steps.md").read_text(encoding="utf-8").startswith("# Support ticket bot")
    finally:
        set_vision_override(None)


def test_live_config_has_no_hardcoded_tier_models():
    from model_selector.config import load_config

    cfg = load_config(Path(__file__).resolve().parents[1] / "examples" / "acme-itsm" / "model-selector.yaml", offline=False)
    assert cfg["candidates"] == []
    text = Path(__file__).resolve().parents[1].joinpath("src/model_selector/config.py").read_text(encoding="utf-8")
    assert "cloudflare/clef-flash" not in text


def _write_text_pdf(path: Path, text: str) -> None:
    # Minimal one-page PDF with a text stream. pypdf can extract it.
    lines = text.splitlines()
    content = ["BT", "/F1 10 Tf", "40 760 Td"]
    for i, line in enumerate(lines):
        safe = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        if i:
            content.append("0 -12 Td")
        content.append(f"({safe}) Tj")
    content.append("ET")
    stream = "\n".join(content).encode("latin-1", errors="replace")
    objects = []
    objects.append(b"1 0 obj<< /Type /Catalog /Pages 2 0 R >>endobj\n")
    objects.append(b"2 0 obj<< /Type /Pages /Kids [3 0 R] /Count 1 >>endobj\n")
    objects.append(b"3 0 obj<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>endobj\n")
    objects.append(b"4 0 obj<< /Length " + str(len(stream)).encode() + b" >>stream\n" + stream + b"\nendstream\nendobj\n")
    objects.append(b"5 0 obj<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>endobj\n")
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)
    xref = len(out)
    out.extend(f"xref\n0 {len(objects)+1}\n".encode())
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode())
    out.extend(f"trailer<< /Size {len(objects)+1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    path.write_bytes(out)


def _write_png_without_text(path: Path) -> None:
    def chunk(kind: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)

    raw = b"\x00" + b"\x00\x00\x00"
    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")
    path.write_bytes(png)


def _write_png_with_text(path: Path, text: str) -> None:
    def chunk(kind: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)

    raw = b"\x00" + b"\x00\x00\x00"  # one black pixel, filter 0
    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw)
    text_chunk = b"design\x00" + text.encode("latin-1", errors="replace")
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"tEXt", text_chunk) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")
    path.write_bytes(png)
