from pathlib import Path

from model_selector.datasources.files import JsonlSource
from model_selector.datasources.otel import OtelGenAISource
from model_selector.importers.braintrust import BraintrustImporter
from model_selector.importers.base import import_evals
from model_selector.pii import scrub_text

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "acme-itsm"


def test_promptfoo_import():
    cases = import_evals(EXAMPLE / "evals" / "gateway.promptfoo.yaml", task_id="gateway-classify")
    assert len(cases) == 2
    assert cases[0].expected == "Service Request"
    assert cases[0].source == "imported"


def test_jsonl_logs():
    rows = JsonlSource().fetch(path=EXAMPLE / "logs" / "requests.jsonl")
    assert rows
    assert rows[0]["task_id"] == "gateway-classify"


def test_pii_scrub():
    text = "Email jordan.hale@examplecorp.com or call 415-555-0100. Ask Jordan Hale."
    cleaned = scrub_text(text)
    assert "jordan.hale@examplecorp.com" not in cleaned
    assert "[EMAIL]" in cleaned
    assert "[PHONE]" in cleaned
    assert "[NAME]" in cleaned


def test_otel_export(tmp_path: Path):
    path = tmp_path / "traces.json"
    path.write_text(
        """
        {"resourceSpans":[{"scopeSpans":[{"spans":[{"name":"chat","attributes":[
          {"key":"gen_ai.request.model","value":{"stringValue":"gpt-4o-mini"}},
          {"key":"gen_ai.prompt","value":{"stringValue":"I need Figma admin"}}
        ]}]}]}]}
        """,
        encoding="utf-8",
    )
    rows = OtelGenAISource().fetch(path=path)
    assert rows[0]["model"] == "gpt-4o-mini"
    assert "Figma" in rows[0]["input"]


def test_braintrust_import(tmp_path: Path):
    path = tmp_path / "export.braintrust.json"
    path.write_text('[{"input": "hi", "expected": "Incident", "metadata": {}}]', encoding="utf-8")
    cases = BraintrustImporter().load(path, task_id="gateway")
    assert cases[0].expected == "Incident"
