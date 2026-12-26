from pathlib import Path

from model_selector.scanners.scan import scan_js, scan_python, scan_repo

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "examples" / "acme-itsm" / "sample-repo"


def test_scan_python_openai_and_model():
    source = '''
from openai import OpenAI
client = OpenAI()
client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "Pick one ticket type"}],
)
'''
    sites = scan_python(source, "gateway.py")
    assert len(sites) == 1
    assert sites[0].sdk == "openai"
    assert sites[0].model == "gpt-4o"
    assert "Pick one" in (sites[0].prompt or "")


def test_scan_python_concatenated_prompt():
    source = '''
from openai import OpenAI
client = OpenAI()
client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "Pick one ticket type. " + text}],
)
'''
    sites = scan_python(source, "gateway.py")
    assert sites and "Pick one" in (sites[0].prompt or "")
    assert sites[0].line >= 4


def test_scan_python_anthropic_litellm_langchain():
    source = '''
import anthropic
import litellm
from langchain_openai import ChatOpenAI

anthropic.Anthropic().messages.create(model="claude-sonnet-4", max_tokens=10, messages=[{"role":"user","content":"Yes/No policy"}])
litellm.completion(model="openai/gpt-4o-mini", messages=[{"role":"user","content":"Rank playbooks"}])
ChatOpenAI(model="gpt-4o").invoke("Write a handover summary")
'''
    sites = scan_python(source, "mixed.py")
    sdks = {s.sdk for s in sites}
    assert "anthropic" in sdks
    assert "litellm" in sdks
    assert "langchain" in sdks


def test_scan_js_openrouter():
    source = '''
await fetch("https://openrouter.ai/api/v1/chat/completions", {
  method: "POST",
  body: JSON.stringify({
    model: "openai/gpt-4o",
    messages: [{ role: "user", content: "Extract anchors" }],
  }),
});
'''
    sites = scan_js(source, "anchors.ts")
    assert sites
    assert sites[0].sdk == "openrouter"
    assert sites[0].model == "openai/gpt-4o"


def test_scan_sample_repo_finds_six_call_sites():
    sites = scan_repo(SAMPLE)
    files = {s.file for s in sites}
    assert "gateway_classify.py" in files
    assert "policy_check.py" in files
    assert "playbook_rank.py" in files
    assert "anchor_extraction.ts" in files
    assert "handover_summary.py" in files
    assert "root_cause.py" in files
    assert len(sites) >= 6
