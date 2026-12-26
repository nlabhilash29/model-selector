---
name: model-selector
description: Pick a model for each model call in a repo or design doc. Use when an engineer asks to pick models, audit model calls, or make a test plan.
---

# model-selector

Thin front door. All logic lives in the `model-selector` CLI. Do not invent scores or pick a model yourself.

## When to use

- "Pick models for this repo"
- "Make a test plan for this design doc"
- "Audit which model each call should use"

## Steps

1. Install if needed: `python3 -m pip install -e .`
2. Suggest first. Do not run paid evals yet.
   - Design doc: `model-selector suggest path/to/design.md --out .model-selector/suggest`
   - Repo: `model-selector suggest --repo path/to/repo --out .model-selector/suggest`
   - No keys: add `--offline`
3. Show the engineer `test-plan.md`. Say that catalog cost and latency are priors, not measurements. Let them edit `test-plan.yaml` (add or remove models).
4. Sample approval when the run would spend money or the cases are synthetic:
   - `model-selector plan ... --approve-samples` or `model-selector audit ... --approve-samples`
   - Stop until they mark cases `approved: true`
5. Gates: stop at each approval prompt. Read the send, spend, and judge summaries with the engineer. Do not pass a blanket yes, and do not raise the cap yourself.
6. Run with the edited plan:
   - `model-selector plan design.md --test-plan .model-selector/suggest/test-plan.yaml --out .model-selector/plan`
   - `model-selector audit ./repo --test-plan .model-selector/suggest/test-plan.yaml --logs logs.jsonl --out .model-selector/audit`
7. Explain `report.md`: per task, the pick, the fallback, measured quality vs the bar, cost, latency p50/p95, and the suggestion reasons. Flag synthetic-only scores.
8. For the human-in-the-loop path, run `model-selector loop design.md --out .model-selector/loop`. Show `selection-plan.md`. Do not pass `--approve-plan` until the engineer accepts or edits the plan. After a round, if the status is `awaiting_round_review`, show `round-review.md` and wait. Do not start the next round yourself.
9. Apply only if asked: `model-selector apply model-decisions.yaml --repo ./repo --out ./adapters`

## Do not

- Hardcode a vendor or treat one decision model as the only option
- Present catalog priors as measured results
- Skip the budget check before a paid run
- Commit API keys
