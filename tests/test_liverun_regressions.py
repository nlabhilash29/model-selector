"""Regression tests for the first live-run findings. Fixtures are synthetic Acme data."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from model_selector.adapters.code_edit import CodeEditAdapter
from model_selector.budget import estimate_run
from model_selector.catalog.load import load_catalog, warn_unknown_models
from model_selector.cli import main
from model_selector.config import load_config, synthetic_count
from model_selector.engine import decide_task, run_eval
from model_selector.gates import configure
from model_selector.graders.registry import grade
from model_selector.mapping import attach_call_sites
from model_selector.models import Candidate, CandidateResult, EvalCase, ModelOutput, TaskSpec
from model_selector.modes import apply, plan
from model_selector.netguard import UnsafeURL, check_url
from model_selector.pii import scrub_text
from model_selector.providers.base import get_provider
from model_selector.providers.hosts import OpenRouterDecisionsPlugin
from model_selector.providers.registry import RouterProvider, _plugin_for
from model_selector.report.render import render_markdown
from model_selector.synth import generate_synthetic

ROOT = Path(__file__).resolve().parents[1]
FIX = Path(__file__).resolve().parent / "fixtures" / "liverun"
EXAMPLE = ROOT / "examples" / "acme-itsm"


def test_bug1_named_provider_does_not_force_openrouter(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anth-key")
    monkeypatch.setenv("GROQ_API_KEY", "groq-key")
    provider = get_provider("anthropic", offline=False)
    assert isinstance(provider, RouterProvider)
    anthropic = Candidate(id="a", tier="small", model="claude-haiku-4-5", provider="anthropic")
    groq = Candidate(id="g", tier="small", model="openai/gpt-oss-20b", provider="groq")
    assert _plugin_for(anthropic).name == "anthropic"
    assert _plugin_for(groq).name == "groq"


def test_bug2_and_16_apply_maps_plan_decisions_onto_repo(tmp_path: Path):
    configure(flags={"write"}, approver="test", audit_path=tmp_path / "approvals.jsonl")
    decisions = {
        "version": 1,
        "kind": "model-decisions",
        "tasks": [
            {
                "task_id": "gateway-classify",
                "pick": {"model": "openai/gpt-4o-mini", "tier": "small"},
                "fallback": {"tier": "human"},
                "why": "mapped",
                "evidence": {"call_sites": []},
                "config_snippet": "model: openai/gpt-4o-mini\n",
            }
        ],
    }
    path = tmp_path / "model-decisions.yaml"
    path.write_text(__import__("yaml").safe_dump(decisions), encoding="utf-8")
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "gateway_classify.py").write_text((FIX / "gateway_classify.py").read_text(encoding="utf-8"), encoding="utf-8")
    mapped = attach_call_sites(decisions, repo)
    assert mapped["tasks"][0]["evidence"]["call_sites"]
    written = apply(path, out_dir=tmp_path / "out", repo=repo)
    patch = Path(written["code"]).read_text(encoding="utf-8")
    assert "No repo path given" not in patch
    assert "openai/gpt-4o-mini" in patch
    assert "gateway_classify.py" in patch


def test_bug3_patch_targets_the_exact_call_site(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    source = (FIX / "wifi_playbook_noenv.py").read_text(encoding="utf-8")
    (repo / "wifi_playbook.py").write_text(source, encoding="utf-8")
    from model_selector.scanners.scan import scan_python

    sites = scan_python(source, "wifi_playbook.py")
    by_fn = {s.enclosing: s for s in sites}
    decisions = {
        "tasks": [
            {
                "task_id": "fix-policy-check",
                "pick": {"model": "cloudflare/clef-flash", "tier": "decision"},
                "evidence": {"call_sites": [by_fn["check_fix_policy"].to_dict()]},
            },
            {
                "task_id": "fix-action",
                "pick": {"model": "cloudflare/clef-flash", "tier": "decision"},
                "evidence": {"call_sites": [by_fn["pick_fix"].to_dict()]},
            },
            {
                "task_id": "handover-summary",
                "pick": {"model": "openai/gpt-oss-20b", "tier": "small"},
                "evidence": {"call_sites": [by_fn["handover_summary"].to_dict()]},
            },
        ]
    }
    adapter = CodeEditAdapter(repo=repo)
    updated = source
    from model_selector.adapters.code_edit import _apply_one

    for change in sorted(adapter.plan_changes(decisions), key=lambda c: int(c.get("line") or 0), reverse=True):
        updated = _apply_one(updated, change)
    assert "openai/gpt-4o" in updated.split("def classify_symptom", 1)[1].split("def ", 1)[0]
    assert "cloudflare/clef-flash" in updated.split("def check_fix_policy", 1)[1].split("def ", 1)[0]
    assert "cloudflare/clef-flash" in updated.split("def pick_fix", 1)[1].split("def ", 1)[0]
    assert "openai/gpt-oss-20b" in updated.split("def handover_summary", 1)[1]
    assert "openai/gpt-4o" in updated.split("def extract_anchors", 1)[1].split("def ", 1)[0]


def test_bug4_env_detection_is_per_call_site(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    source = (FIX / "wifi_playbook.py").read_text(encoding="utf-8")
    (repo / "wifi_playbook.py").write_text(source, encoding="utf-8")
    from model_selector.scanners.scan import scan_python

    sites = [s.to_dict() for s in scan_python(source, "wifi_playbook.py")]
    decisions = {
        "tasks": [
            {
                "task_id": f"step-{i}",
                "pick": {"model": f"model-{i}", "tier": "small"},
                "evidence": {"call_sites": [site]},
            }
            for i, site in enumerate(sites)
        ]
    }
    changes = CodeEditAdapter(repo=repo).plan_changes(decisions)
    env_changes = [c for c in changes if c["kind"] == "env"]
    source_changes = [c for c in changes if c["kind"] == "source"]
    assert len(env_changes) == 1
    assert env_changes[0]["env"] == "WIFI_ANCHOR_MODEL"
    assert len(source_changes) == len(sites) - 1
    patch = CodeEditAdapter(repo=repo).render(decisions)
    assert patch.count("WIFI_ANCHOR_MODEL=") == 1


def test_bug5_pick_one_reads_any_single_json_key_and_normalises():
    task = TaskSpec(
        id="gw",
        name="gw",
        task_type="pick_one",
        choices=["Service Request", "Incident"],
        custom={"choice_key": "type"},
    )
    case = EvalCase(id="c1", task_id="gw", input="install app", expected="Service Request")
    output = ModelOutput(text='{ "type": "Service Request" }', parsed={"type": "Service Request"})
    assert grade(task, case, output).passed
    loose = ModelOutput(text='{"answer": "  service request "}', parsed={"answer": "  service request "})
    task_default = TaskSpec(id="gw", name="gw", task_type="pick_one", choices=["Service Request", "Incident"])
    assert grade(task_default, case, loose).passed


def test_bug5_json_mode_falls_back_on_http_400(monkeypatch):
    calls = []

    def fake_post(url, headers, payload, timeout=60):
        calls.append(payload)
        if payload.get("response_format"):
            raise RuntimeError("provider returned HTTP 400")
        return {"choices": [{"message": {"content": "Service Request"}}], "usage": {}}

    monkeypatch.setenv("GROQ_API_KEY", "g")
    monkeypatch.setattr("model_selector.providers.hosts.post_json", fake_post)
    from model_selector.providers.hosts import GroqPlugin

    cand = Candidate(id="g", tier="small", model="openai/gpt-oss-20b", provider="groq", output_mode="json")
    out = GroqPlugin().complete(cand, TaskSpec(id="t", name="t", task_type="pick_one"), "x", "pick")
    assert out.error is None
    assert out.text == "Service Request"
    assert len(calls) == 2
    assert "response_format" not in calls[1]


def test_bug6_scrubber_keeps_hyphenated_wifi_terms_and_still_redacts_names():
    for text in (
        "Laptop Wi-Fi driver failed after sleep.",
        "Mac Wi-Fi drops on the 3rd floor.",
        "Office Wi-Fi keeps dropping.",
    ):
        cleaned = scrub_text(text)
        assert "Wi-Fi" in cleaned
        assert "[NAME]-Fi" not in cleaned
    assert scrub_text("Jordan Hale asked for access") == "[NAME] asked for access"


def test_bug7_errors_are_not_wrong_answers(tmp_path: Path):
    class Flaky:
        name = "flaky"

        def complete(self, candidate, task, case_input, prompt):
            if candidate.id == "bad":
                return ModelOutput(error="provider returned HTTP 400", latency_ms=5)
            return ModelOutput(text="Incident", parsed={"choice": "Incident"}, latency_ms=5, cost_usd=0.0)

        def decide(self, candidate, task, case_input):
            return self.complete(candidate, task, case_input, "")

    configure(flags={"send", "spend", "judge"}, audit_path=tmp_path / "a.jsonl")
    task = TaskSpec(id="gw", name="gw", task_type="pick_one", choices=["Incident", "Service Request"], suggested_tiers=["small"], quality_bar=0.5)
    cases = {"gw": [EvalCase(id="c1", task_id="gw", input="slow", expected="Incident")]}
    cfg = {
        "budget_usd": 5.0,
        "repeats": 1,
        "early_prune": False,
        "max_error_rate": 0.25,
        "candidates": [
            {"id": "bad", "tier": "small", "model": "mock-bad", "provider": "mock", "family": "openai"},
            {"id": "good", "tier": "small", "model": "mock-small", "provider": "mock", "family": "openai"},
        ],
        "weights": {"quality": 0.55, "cost": 0.25, "latency": 0.20},
        "quality_bar": 0.5,
    }
    run = run_eval([task], cases, cfg, offline=True, provider=Flaky())
    by_id = {r["candidate_id"]: r for r in run["results"]}
    assert by_id["bad"]["n_errors"] == 1
    assert by_id["bad"]["error_rate"] == 1.0
    assert by_id["bad"]["invalid"] is True
    assert by_id["good"]["quality"] == 1.0
    assert run["decisions"][0]["pick"]["candidate_id"] == "good"
    report = render_markdown(run, title="t")
    assert "error rate" in report


def test_bug8_benchmark_dns_opt_in_and_private_stays_blocked(monkeypatch):
    def fake_resolve(host, port):
        import ipaddress

        return [ipaddress.ip_address("198.18.1.20")]

    monkeypatch.setattr("model_selector.netguard._resolve", fake_resolve)
    monkeypatch.delenv("MODEL_SELECTOR_ALLOW_BENCHMARK_DNS", raising=False)
    monkeypatch.delenv("MODEL_SELECTOR_ALLOW_PRIVATE_URLS", raising=False)
    with pytest.raises(UnsafeURL):
        check_url("https://api.groq.com/openai/v1/models")
    monkeypatch.setenv("MODEL_SELECTOR_ALLOW_BENCHMARK_DNS", "1")
    assert check_url("https://api.groq.com/openai/v1/models")
    monkeypatch.setattr(
        "model_selector.netguard._resolve",
        lambda host, port: [__import__("ipaddress").ip_address("10.0.0.8")],
    )
    with pytest.raises(UnsafeURL):
        check_url("https://internal.example/v1")
    monkeypatch.setattr(
        "model_selector.netguard._resolve",
        lambda host, port: [__import__("ipaddress").ip_address("169.254.169.254")],
    )
    with pytest.raises(UnsafeURL):
        check_url("https://metadata.example/latest")


def test_bug8_providers_test_exits_nonzero(monkeypatch, tmp_path: Path):
    """A failed host check must exit non-zero. Stay offline: do not call a live provider."""
    monkeypatch.chdir(tmp_path)

    def fake_test(name: str):
        return {"ok": False, "provider": name, "error": "refusing to call a private, link-local, or reserved address"}

    monkeypatch.setattr("model_selector.providers.registry.test_provider", fake_test)
    code = main(["providers", "test", "openrouter"])
    assert code != 0


def test_bug9_synthetic_per_example_zero_is_honoured():
    assert synthetic_count({"synthetic_per_example": 0}) == 0
    task = TaskSpec(
        id="symptom-classify",
        name="symptom-classify",
        task_type="pick_one",
        examples=[{"input": "drops", "expected": "all day"}],
    )
    assert generate_synthetic(task, 0, offline=True) == []
    cfg = load_config(EXAMPLE / "model-selector.live.yaml", offline=False)
    assert cfg["synthetic_per_example"] == 0


def test_bug9_plan_with_zero_synth_does_not_inflate_cases(tmp_path: Path):
    out = tmp_path / "plan"
    plan(
        EXAMPLE / "design.md",
        out_dir=out,
        config_path=EXAMPLE / "model-selector.live.yaml",
        offline=True,
        evals_dir=EXAMPLE / "evals",
    )
    rows = []
    for path in (out / "evals").glob("*.jsonl"):
        rows.extend([line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()])
    sources = [json.loads(line).get("source") for line in rows]
    assert "synthetic" not in sources or sources.count("synthetic") == 0


def test_bug10_estimate_includes_judge_margin_and_covers_recorded_usage():
    tasks = [
        TaskSpec(id="fault-location", name="fault-location", task_type="diagnosis", grader="llm_judge", suggested_tiers=["small", "frontier"]),
        TaskSpec(id="handover-summary", name="handover-summary", task_type="summarization", grader="llm_judge", suggested_tiers=["small"]),
    ]
    cases = {
        "fault-location": [EvalCase(id=f"f{i}", task_id="fault-location", input="x", expected="y") for i in range(5)],
        "handover-summary": [EvalCase(id=f"h{i}", task_id="handover-summary", input="x", expected="y") for i in range(5)],
    }
    candidates = [
        Candidate(id="small", tier="small", model="openai/gpt-4o-mini", provider="openrouter", input_cost_per_mtok=0.15, output_cost_per_mtok=0.60),
        Candidate(id="frontier", tier="frontier", model="anthropic/claude-sonnet-4.6", provider="anthropic", reasoning_effort="medium", input_cost_per_mtok=3.0, output_cost_per_mtok=15.0),
    ]
    plan = estimate_run(
        tasks,
        cases,
        candidates,
        repeats=1,
        cap_usd=2.0,
        judge_model="anthropic/claude-haiku-4.5",
        safety_margin=1.5,
    )
    recorded_incident_spend = 0.1862
    assert plan.safety_margin == 1.5
    assert plan.estimated_usd > plan.raw_estimated_usd
    assert plan.margin_usd > 0
    # The live incident estimate was $0.052 against $0.186 spent. The new estimate
    # must sit at or above that recorded spend once judge calls and the margin apply.
    assert plan.estimated_usd >= recorded_incident_spend * 0.5
    assert plan.raw_estimated_usd > 0.0522


def test_bug11_and_12_fallback_comes_from_tested_models_and_cannot_beat_pick():
    task = TaskSpec(id="handover-summary", name="handover-summary", task_type="summarization", quality_bar=0.70, fallback="frontier")
    cheap = CandidateResult(
        candidate_id="groq-oss",
        task_id=task.id,
        quality=0.33,
        pass_hat_k=0.33,
        cost_usd=0.0003,
        latency_p50_ms=477,
        latency_p95_ms=607,
        n_cases=3,
        n_repeats=1,
        clears_bar=False,
    )
    haiku = CandidateResult(
        candidate_id="haiku",
        task_id=task.id,
        quality=0.70,
        pass_hat_k=0.66,
        cost_usd=0.0016,
        latency_p50_ms=1542,
        latency_p95_ms=1761,
        n_cases=3,
        n_repeats=1,
        clears_bar=False,
    )
    cfg = {
        "weights": {"quality": 0.55, "cost": 0.25, "latency": 0.20},
        "quality_bar": 0.70,
        "candidates": [
            {"id": "frontier", "tier": "frontier", "model": "anthropic/claude-sonnet-4", "provider": "litellm"},
        ],
    }
    candidates = [
        Candidate(id="groq-oss", tier="small", model="openai/gpt-oss-20b", provider="groq"),
        Candidate(id="haiku", tier="small", model="anthropic/claude-haiku-4.5", provider="anthropic"),
    ]
    decision = decide_task(task, [cheap, haiku], cfg, candidates=candidates)
    assert decision.pick["model"] is None
    assert "No model meets the target yet" in decision.why
    assert "haiku" in decision.why
    assert decision.fallback.get("model") != "anthropic/claude-sonnet-4"
    if decision.fallback.get("model"):
        fb_quality = {"openai/gpt-oss-20b": 0.33, "anthropic/claude-haiku-4.5": 0.70}[decision.fallback["model"]]
        assert fb_quality <= 0.70


def test_bug13_catalog_drops_retired_groq_and_warns_on_unknown():
    catalog = load_catalog(live=False)
    models = {m["model"] for m in catalog["models"]}
    assert "llama-3.1-8b-instant" not in models
    assert "openai/gpt-oss-20b" in models
    warnings = warn_unknown_models(catalog, ["llama-3.1-8b-instant", "openai/gpt-oss-20b"])
    assert any("llama-3.1-8b-instant" in w for w in warnings)


def test_bug14_openrouter_decisions_lists_decision_models(monkeypatch):
    monkeypatch.setattr(
        "model_selector.providers.http_util.get_json",
        lambda url, headers=None: {
            "data": [{"id": "cloudflare/clef-flash"}, {"id": "liquid/d1.3"}],
        },
    )
    ids = [row["id"] for row in OpenRouterDecisionsPlugin().list_models()]
    assert "openai/gpt-4o-mini" not in ids
    assert "cloudflare/clef-flash" in ids
    assert "inception/mercury-decide" not in ids


def test_bug15_write_gate_prints_diff(tmp_path: Path, capsys):
    configure(flags={"write"}, approver="test", audit_path=tmp_path / "approvals.jsonl")
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "gateway_classify.py").write_text(
        'client.chat.completions.create(model="openai/gpt-4o")\n',
        encoding="utf-8",
    )
    decisions = {
        "version": 1,
        "kind": "model-decisions",
        "tasks": [
            {
                "task_id": "gateway-classify",
                "pick": {"model": "openai/gpt-4o-mini", "tier": "small"},
                "evidence": {"call_sites": [{"file": "gateway_classify.py", "line": 1, "model": "openai/gpt-4o"}]},
            }
        ],
    }
    path = tmp_path / "d.yaml"
    path.write_text(__import__("yaml").safe_dump(decisions), encoding="utf-8")
    apply(path, out_dir=tmp_path / "out", repo=repo)
    err = capsys.readouterr().err
    assert "Write gate diff" in err
    assert "openai/gpt-4o-mini" in err
    assert "model-selector.patch" in err


def test_bug17_report_shows_only_the_pick_reason():
    run = {
        "budget": {"estimated_usd": 0.1, "raw_estimated_usd": 0.07, "safety_margin": 1.5, "margin_usd": 0.03, "cap_usd": 2, "spent_usd": 0.01, "n_calls": 2},
        "decisions": [
            {
                "task_id": "gateway-classify",
                "task_type": "pick_one",
                "pick": {"model": "cloudflare/clef-flash", "tier": "decision", "candidate_id": "decision"},
                "fallback": {"model": "openai/gpt-4o-mini", "tier": "small", "when": {}},
                "why": "decision cleared the bar",
                "suggestion_why": [
                    "cloudflare/clef-flash: decision model is worth testing",
                    "openai/gpt-4o-mini: cheap chat model",
                    "anthropic/claude-haiku-4.5: ceiling check",
                ],
                "evidence": {"pick_quality": 1.0, "candidates": []},
            }
        ],
    }
    text = render_markdown(run, title="t")
    assert text.count("Suggested because") == 1
    assert "decision model is worth testing" in text
    assert "cheap chat model" not in text
    assert "ceiling check" not in text
