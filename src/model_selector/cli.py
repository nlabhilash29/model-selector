"""CLI: plan, audit, loop, calibrate, runtime, flow, run, report, apply, watch."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from model_selector.gates import GATES, ApprovalRequired, DryRunComplete, configure
from model_selector.loop import run_loop
from model_selector.modes import apply, audit, plan, rerun, suggest, watch
from model_selector.privacy import cleanup_data, safe_error
from model_selector.report.render import write_report

from model_selector import __version__
from model_selector.screens import print_section

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="model-selector",
        description="Decide which model to use for each task, against your own quality bar.",
    )
    parser.add_argument("--version", action="version", version=f"model-selector {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_suggest = sub.add_parser("suggest", help="Propose candidates and write an editable test plan")
    p_suggest.add_argument("design", type=Path, nargs="?", help="Design doc")
    p_suggest.add_argument("--repo", type=Path, action="append", help="Repo to scan. Repeat for several repos.")
    p_suggest.add_argument("--out", type=Path, default=Path(".model-selector/suggest"))
    p_suggest.add_argument("--offline", action="store_true")
    _gates(p_suggest)

    p_plan = sub.add_parser("plan", help="Infer tasks from a design doc and write a model plan")
    p_plan.add_argument("design", type=Path)
    _common(p_plan)
    p_plan.add_argument("--evals", type=Path, help="Existing evals to import")
    p_plan.add_argument("--approve-samples", action="store_true", help="Write samples and stop for human review")
    p_plan.add_argument("--samples-approved", type=Path, help="Reviewed samples JSONL with approved=true")
    p_plan.add_argument("--suggest-only", action="store_true", help="Stop after writing the test plan")
    p_plan.add_argument("--test-plan", type=Path, help="Edited test-plan.yaml to run instead of a fresh suggestion")
    p_plan.add_argument("--repo", type=Path, action="append", help="Repo to scan. Repeat for several repos.")
    p_plan.add_argument("--reason-flow", action="store_true", help="Draft an ordered flow from the design doc and code")
    p_plan.add_argument("--no-reasoned-flow", action="store_true", help="Use only the YAML steps written in the design doc")
    p_plan.add_argument("--map", dest="mapping", type=Path, help="Optional design-to-code mapping YAML")
    p_plan.add_argument("--vision", action="store_true", help="Send a raster diagram to the configured vision model after the send gate")
    p_plan.add_argument("--confirm-steps", action="store_true", help="Accept vision-extracted steps and continue the plan")

    p_audit = sub.add_parser("audit", help="Scan a repo, run candidates, write a report and patch")
    p_audit.add_argument("repo", type=Path, nargs="?", help="Repo to scan")
    p_audit.add_argument("--repo", dest="repos", type=Path, action="append", default=[], help="Additional repo. Repeat for several repos.")
    p_audit.add_argument("--design", type=Path, help="Optional design doc. Extra context even when code is given.")
    p_audit.add_argument("--reason-flow", action="store_true", help="Draft an ordered flow from the scanned code")
    p_audit.add_argument("--no-reasoned-flow", action="store_true", help="Use only explicit YAML steps. Audit stops if none were written.")
    _common(p_audit)
    p_audit.add_argument("--logs", type=Path, action="append", default=[], help="JSONL/CSV input dump (repeatable)")
    p_audit.add_argument("--evals", type=Path)
    p_audit.add_argument("--langfuse", action="store_true")
    p_audit.add_argument("--otel", type=Path, help="OpenTelemetry GenAI traces export")
    p_audit.add_argument("--langsmith", action="store_true")
    p_audit.add_argument("--helicone", action="store_true")
    p_audit.add_argument("--openrouter-logs", action="store_true")
    p_audit.add_argument("--since", dest="start")
    p_audit.add_argument("--until", dest="end")
    p_audit.add_argument("--model")
    p_audit.add_argument("--generation-id", action="append", dest="generation_ids", default=[])
    p_audit.add_argument("--openrouter-export", type=Path)
    p_audit.add_argument("--approve-samples", action="store_true")
    p_audit.add_argument("--suggest-only", action="store_true")
    p_audit.add_argument("--test-plan", type=Path)

    p_loop = sub.add_parser("loop", help="Approve a selection plan, then run human-in-the-loop rounds")
    p_loop.add_argument("design", type=Path, nargs="?", help="Design doc")
    _common(p_loop)
    p_loop.add_argument("--evals", type=Path, help="Existing evals to import")
    p_loop.add_argument("--continue", dest="continue_loop", action="store_true", help="Resume a paused loop")
    p_loop.add_argument("--next-round", type=Path, help="Edited next-round.yaml from the last review")
    p_loop.add_argument("--max-rounds", type=int, help="Stop after this many rounds")

    p_cal = sub.add_parser("calibrate", help="Propose step handling from an app description and record approval")
    p_cal.add_argument("--example", type=Path, required=True, help="Directory with pipeline.yaml or plugin.py")
    p_cal.add_argument("--approve-calibration", action="store_true")
    p_cal.add_argument("--approver", help="Name recorded with the calibration approval")
    p_cal.add_argument("--change", action="append", default=[], help="unit.step=code|decision|small|frontier")
    p_cal.add_argument("--allow-plugin", action="store_true", help="Allow loading plugin.py, which executes repository code")

    p_runtime = sub.add_parser("runtime", help="Run a user-defined pipeline of code steps and model decisions")
    p_runtime.add_argument("--example", type=Path, required=True, help="Directory with pipeline.yaml or plugin.py")
    _common(p_runtime)

    p_flow = sub.add_parser("flow", help="Ordered approval flow: calibration, data, plan, spend, rounds, PR")
    p_flow.add_argument("design", type=Path, nargs="?", help="Design doc")
    p_flow.add_argument("--example", type=Path, help="Runtime example directory")
    p_flow.add_argument("--repo", type=Path, action="append", help="Repo that receives the review PR. Repeat for several repos.")
    p_flow.add_argument("--logs", type=Path, action="append", default=[])
    p_flow.add_argument("--open-pr", action="store_true", help="Open a reviewable PR. Never merges.")
    _common(p_flow)

    p_run = sub.add_parser("run", help="Re-run saved eval files")
    p_run.add_argument("--evals", type=Path, required=True)
    p_run.add_argument("--test-plan", type=Path, help="Edited test plan; only listed candidates are run")
    _common(p_run)

    p_report = sub.add_parser("report", help="Rebuild markdown/HTML from a run.json")
    p_report.add_argument("run_json", type=Path)
    p_report.add_argument("--out", type=Path, default=Path("report"))

    p_apply = sub.add_parser("apply", help="Write gateway configs and a code patch from model-decisions.yaml")
    p_apply.add_argument("decisions", type=Path)
    p_apply.add_argument("--out", type=Path, default=Path("adapters"))
    p_apply.add_argument("--repo", type=Path, action="append", help="Repo to patch. Repeat for several repos.")
    p_apply.add_argument("--adapter", action="append", dest="adapters")
    p_apply.add_argument("--map", dest="mapping", type=Path, help="Optional design-to-code mapping YAML")
    p_apply.add_argument("--open-pr", action="store_true", help="Open a reviewable PR. Never merges.")
    _gates(p_apply)

    p_watch = sub.add_parser("watch", help="Re-run evals and report only if a better candidate clears the bar")
    p_watch.add_argument("--evals", type=Path, required=True)
    p_watch.add_argument("--decisions", type=Path, required=True)
    _common(p_watch)

    p_prov = sub.add_parser("providers", help="Add, list, or test model host plugins")
    prov_sub = p_prov.add_subparsers(dest="prov_cmd", required=True)
    p_add = prov_sub.add_parser("add")
    p_add.add_argument("name")
    p_add.add_argument("--type", required=True)
    p_add.add_argument("--base-url")
    p_add.add_argument("--api-key-env")
    p_add.add_argument("--api-version")
    prov_sub.add_parser("list")
    p_test = prov_sub.add_parser("test")
    p_test.add_argument("name")
    _gates(p_test)

    p_clean = sub.add_parser("clean-data", help="Delete locally stored pulled records")
    p_clean.add_argument("--yes-clean", action="store_true", help="Required. Deletes .model-selector/data")

    p_hash = sub.add_parser("plan-hash", help="Print the plan hash an approvals file must bind to")
    p_hash.add_argument("--evals", type=Path)
    p_hash.add_argument("--decisions", type=Path)
    p_hash.add_argument("--config", type=Path)
    p_hash.add_argument("--design", type=Path)
    p_hash.add_argument("--repo", type=Path, action="append")

    args = parser.parse_args(argv)
    for name in ("design", "repo", "repos", "out", "config", "evals", "logs", "example", "decisions", "mapping", "test_plan", "next_round"):
        value = getattr(args, name, None)
        if isinstance(value, Path):
            setattr(args, name, value.expanduser().resolve())
        elif isinstance(value, list):
            setattr(args, name, [Path(item).expanduser().resolve() for item in value])
    _configure_gates(args)
    from model_selector.privacy import enforce_retention
    from model_selector.runtime.plugin import set_allow_plugin

    set_allow_plugin(bool(getattr(args, "allow_plugin", False)))
    if getattr(args, "offline", False):
        from model_selector.netguard import forbid_network

        forbid_network()
    if getattr(args, "allow_unscrubbed_pii", False):
        print(
            "WARNING: --allow-unscrubbed-pii is on. Raw personal data may be sent to a model and written to disk.",
            file=sys.stderr,
        )
    if getattr(args, "mock", False):
        args.offline = True
    enforce_retention()
    from model_selector.runstate import set_cases_override

    set_cases_override(getattr(args, "cases_per_step", None))
    try:
        if args.cmd == "suggest":
            result = suggest(
                out_dir=args.out,
                design_path=args.design,
                repo=args.repo,
                offline=args.offline,
            )
        elif args.cmd == "plan":
            result = plan(
                args.design,
                out_dir=args.out,
                config_path=args.config,
                offline=args.offline,
                approve_samples=args.approve_samples,
                samples_approved=args.samples_approved,
                evals_dir=args.evals,
                budget=args.budget,
                per_run_cost_limit=getattr(args, "per_run_cost_limit", None),
                per_step_targets=bool(getattr(args, "per_step_targets", False)),
                suggest_only=args.suggest_only,
                test_plan_path=args.test_plan,
                repo=args.repo,
                mapping_path=args.mapping,
                vision=args.vision,
                confirm_steps=args.confirm_steps,
                reason_flow=False if getattr(args, "no_reasoned_flow", False) else None,
            )
        elif args.cmd == "audit":
            repos = [item for item in ([args.repo] if args.repo else []) + list(args.repos or []) if item]
            if not repos:
                raise RuntimeError("audit needs a repo path or --repo")
            result = audit(
                repos[0] if len(repos) == 1 else repos,
                out_dir=args.out,
                config_path=args.config,
                offline=args.offline,
                logs=args.logs,
                evals_dir=args.evals,
                langfuse=args.langfuse,
                otel=args.otel,
                langsmith=args.langsmith,
                helicone=args.helicone,
                openrouter_logs=args.openrouter_logs,
                start=args.start,
                end=args.end,
                model=args.model,
                generation_ids=args.generation_ids,
                openrouter_export=args.openrouter_export,
                budget=args.budget,
                per_run_cost_limit=getattr(args, "per_run_cost_limit", None),
                cases_per_step=getattr(args, "cases_per_step", None),
                per_step_targets=bool(getattr(args, "per_step_targets", False)),
                approve_samples=args.approve_samples,
                suggest_only=args.suggest_only,
                test_plan_path=args.test_plan,
                allow_unscrubbed=args.allow_unscrubbed_pii,
                reason_flow=False if getattr(args, "no_reasoned_flow", False) else None,
                design_path=getattr(args, "design", None),
            )
        elif args.cmd == "loop":
            result = run_loop(
                args.design,
                out_dir=args.out,
                config_path=args.config,
                offline=args.offline,
                budget=args.budget,
                per_run_cost_limit=getattr(args, "per_run_cost_limit", None),
                per_step_targets=bool(getattr(args, "per_step_targets", False)),
                approve_plan=bool(getattr(args, "approve_plan", False)),
                continue_loop=args.continue_loop,
                next_round_path=args.next_round,
                approve_round=bool(getattr(args, "approve_round", False)),
                evals_dir=args.evals,
                max_rounds=args.max_rounds,
            )
        elif args.cmd == "calibrate":
            from model_selector.runtime.flow_gates import run_calibration_cli

            result = run_calibration_cli(
                args.example,
                approve=bool(args.approve_calibration),
                approver=args.approver or "unknown",
                changes=list(args.change or []),
            )
        elif args.cmd == "runtime":
            from model_selector.runtime.flow_gates import run_runtime_cli

            result = run_runtime_cli(
                args.example,
                out_dir=args.out,
                offline=args.offline,
                dry_run=bool(getattr(args, "dry_run", False)),
            )
        elif args.cmd == "flow":
            from model_selector.runtime.flow_gates import run_flow

            result = run_flow(
                design_path=args.design,
                example_dir=args.example,
                out_dir=args.out,
                config_path=args.config,
                offline=args.offline,
                budget=args.budget,
                logs=args.logs,
                repo=args.repo,
                open_pr=args.open_pr,
                per_run_cost_limit=getattr(args, "per_run_cost_limit", None),
                per_step_targets=bool(getattr(args, "per_step_targets", False)),
            )
        elif args.cmd == "run":
            result = rerun(
                args.evals,
                out_dir=args.out,
                config_path=args.config,
                offline=args.offline,
                budget=args.budget,
                test_plan_path=args.test_plan,
            )
        elif args.cmd == "providers":
            from model_selector.providers.registry import add_provider, list_configured, test_provider

            if args.prov_cmd == "add":
                result = add_provider(
                    args.name,
                    args.type,
                    base_url=args.base_url,
                    api_key_env=args.api_key_env,
                    api_version=args.api_version,
                )
            elif args.prov_cmd == "list":
                result = {"providers": list_configured()}
            else:
                from model_selector.gates import require

                require(
                    "lookup",
                    {
                        "purpose": "health check",
                        "model": "gateway model list",
                        "gateway": args.name,
                        "estimated_cost_usd": 0.0,
                    },
                )
                from model_selector.callguard import call_purpose

                with call_purpose("health check"):
                    result = test_provider(args.name)
                print(json.dumps(_public_result(result), indent=2, default=str))
                return 0 if result.get("ok") else 1
        elif args.cmd == "report":
            run = json.loads(args.run_json.read_text(encoding="utf-8"))
            result = write_report(args.out, run, title="model-selector report")
        elif args.cmd == "apply":
            result = apply(
                args.decisions,
                out_dir=args.out,
                repo=args.repo,
                adapters=args.adapters,
                open_pr=args.open_pr,
                mapping_path=args.mapping,
            )
        elif args.cmd == "watch":
            result = watch(
                args.evals,
                args.decisions,
                out_dir=args.out,
                config_path=args.config,
                offline=args.offline,
                budget=args.budget,
            )
        elif args.cmd == "clean-data":
            if not args.yes_clean:
                raise RuntimeError("clean-data deletes local pulled records. Re-run with --yes-clean.")
            result = {"deleted_files": cleanup_data()}
        elif args.cmd == "plan-hash":
            from model_selector.planhash import hash_file, hash_tree, plan_hash

            if args.evals and args.decisions:
                payload = {
                    "cmd": "watch",
                    "evals": hash_tree(args.evals),
                    "decisions": hash_file(args.decisions),
                    "config": hash_file(args.config),
                    "budget": None,
                    "offline": False,
                }
            elif args.repo:
                repos = args.repo if isinstance(args.repo, list) else [args.repo]
                payload = {
                    "cmd": "audit",
                    "repo": str(repos[0].resolve()) if len(repos) == 1 else None,
                    "repos": [str(path.resolve()) for path in repos] if len(repos) > 1 else None,
                    "config": hash_file(args.config),
                    "logs": [],
                    "evals": hash_tree(args.evals),
                    "budget": None,
                    "offline": False,
                }
            else:
                payload = {
                    "cmd": "plan",
                    "design": hash_file(args.design),
                    "config": hash_file(args.config),
                    "budget": None,
                    "offline": False,
                }
            result = {"plan_sha256": plan_hash(payload)}
        else:
            parser.error("unknown command")
            return 2
    except DryRunComplete as done:
        print(json.dumps({"status": "dry-run", "gates": done.summaries}, indent=2))
        return 0
    except ApprovalRequired as exc:
        print(f"error: {safe_error(exc)}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 — CLI surfaces a redacted error
        from model_selector.runtime.pipeline import CalibrationRequired

        if isinstance(exc, CalibrationRequired):
            print(f"error: {safe_error(exc)}", file=sys.stderr)
            return 2
        message = safe_error(exc)
        if str(message).startswith("Stopped."):
            print(message, file=sys.stderr)
        else:
            print(f"error: {message}", file=sys.stderr)
        return 1
    if args.cmd == "audit" and isinstance(result, dict) and result.get("report"):
        return 0
    _print_result(_public_result(result))
    return 0


def _print_result(result) -> None:
    """A person at a terminal gets two plain lines. A script reading the output gets the JSON."""
    report = result.get("report") if isinstance(result, dict) else None
    html = report.get("html") if isinstance(report, dict) else None
    if not (sys.stdout.isatty() and html and result.get("status") in {"ok", "complete"}):
        print(json.dumps(result, indent=2, default=str))
        return
    print_section("Done")
    print(f"Your report: {html}", flush=True)
    opener = "open" if sys.platform == "darwin" else "start" if sys.platform.startswith("win") else "xdg-open"
    print(f'To open it: {opener} "{html}"', flush=True)


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--out", type=Path, default=Path(".model-selector/out"))
    p.add_argument("--config", type=Path)
    p.add_argument("--offline", action="store_true", help="Use the mock provider; no API keys")
    p.add_argument("--mock", action="store_true", help="Test-only mock provider. Required to run provider: mock.")
    p.add_argument("--budget", type=float, help="Test budget spend cap in USD")
    p.add_argument("--cases-per-step", type=int, help="How many test cases to use for each step. Default 10.")
    p.add_argument("--per-run-cost-limit", type=float, help="Optional production cost limit per agent run, in USD")
    p.add_argument("--per-step-targets", action="store_true", help="Ask accuracy and speed for each step")
    p.add_argument(
        "--allow-unscrubbed-pii",
        action="store_true",
        help="Documented opt-out. Sends and stores records without scrubbing. Do not use on customer data.",
    )
    _gates(p)


def _gates(p: argparse.ArgumentParser) -> None:
    p.add_argument("--allow-plugin", action="store_true", help="Allow loading plugin.py, which executes repository code")
    p.add_argument("--dry-run", action="store_true", help="Show each gate summary and do nothing else")
    p.add_argument("--approvals", type=Path, help="Reviewed approvals file for CI")
    p.add_argument("--approver", help="Name recorded in the approval audit log")
    for gate in GATES:
        p.add_argument(f"--approve-{gate}", action="store_true", help=f"Approve the {gate} gate")


def _configure_gates(args: argparse.Namespace) -> None:
    flags = {gate for gate in GATES if getattr(args, "approve_" + gate.replace("-", "_"), False)}
    configure(
        flags=flags,
        approvals_file=getattr(args, "approvals", None),
        approver=getattr(args, "approver", None),
        dry_run=bool(getattr(args, "dry_run", False)),
    )


def _public_result(result):
    """Stdout gets status and paths. Case text and call-site prompts stay out."""
    if not isinstance(result, dict):
        return result
    public = {}
    for key, value in result.items():
        if key in {"run", "call_sites"}:
            continue
        public[key] = value
    if "call_sites" in result and isinstance(result["call_sites"], list):
        public["call_site_count"] = len(result["call_sites"])
    elif "call_sites" in result:
        public["call_sites"] = result["call_sites"]
    return public


if __name__ == "__main__":
    raise SystemExit(main())
