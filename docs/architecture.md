# Architecture

`model-selector` is a local Python package and CLI. It never hosts a service. A run reads a design doc or a repo, builds eval cases, calls models through a provider interface, grades the outputs, and writes a neutral decision file plus a report.

## Flow

```
design doc ──► tasks ─┐
                      ├─► suggest / loop plan screen ─► human approval ─► budget check ─► round ─► report
    repo ────────► calls ─┘                                                      │
                                                                    missed step? ┤
                                                                    pause for review
                                                                              ▼
                                                                    model-decisions.yaml
                                                                              │
                                                         LiteLLM / OpenRouter / code patch
```

Watch reloads the committed evals and the current decision file, re-runs, and emits a change only when a different pick clears the quality bar.

## Packages

| Module | Role |
| --- | --- |
| `design.py` | Parse markdown, text, or PDF into `TaskSpec`s |
| `scanners/` | Static Python AST and JS/TS scan for model calls |
| `datasources/` | Read-only logs: JSONL/CSV, Langfuse, OTEL, LangSmith, Helicone, OpenRouter generations |
| `importers/` | promptfoo YAML, JSONL, Braintrust, DeepEval |
| `synth.py` | Synthetic cases from user examples; sample-approval file |
| `pii.py` | Email, phone, and name heuristics |
| `safe_pr.py` | Plans, tries and writes the changes a pull request offers; `safe_pr_python.py` and `safe_pr_js.py` make the edits |
| `catalog/` | Versioned candidate catalog; priors, optional live gateway prices |
| `suggest.py` | Per-task candidate suggestions and editable test plan |
| `live_catalog.py` | Catalog view with prices and context sizes for suggestion |
| `reasoner.py` | Reasoning model for flow drafting, candidates, and failure analysis. Live runs have no rule-based fallback. |
| `loop.py` | Pre-run plan screen, hard targets, and human-in-the-loop rounds |
| `providers/` | Mock, code rules, LiteLLM, OpenRouter chat, decision-model adapters |
| `graders/` | Per-task metrics, calibration, threshold sweep, LLM judge hook |
| `engine.py` | Repeats, pass^k, early prune, budget tracker, pick + fallback |
| `decisions.py` | Versioned `model-decisions.yaml` |
| `adapters/` | LiteLLM, OpenRouter, Portkey, code edit |
| `providers/` | Pluggable hosts: OpenAI, Azure, Anthropic, Gemini, Vertex, Bedrock, OpenRouter, LiteLLM, OpenAI-compatible, OpenRouter Decisions |
| `report/` | Markdown and static HTML |

## Provider neutrality

Modes never call a gateway URL directly. They ask a `Provider` to `complete` or `decide`.

- Live backend: the provider you set. There is no default gateway.
- Optional single key: OpenRouter chat completions
- Decision models: adapter registry. The OpenRouter Decisions client posts to `https://openrouter.ai/api/v1/decisions` with whatever model slug the user chose. Other decision-model adapters can be registered.
- Offline: mock provider with deterministic fake responses, including probabilities

The stored decision does not name a gateway. Adapters project it outward.

## Decision rule

A candidate clears the bar when mean quality and pass^k meet the task’s `quality_bar`. Among those, the pick maximises a weighted mix of quality, cost, and latency. Yes/No and Pick-one tasks record a confidence threshold; below that threshold the runtime should use the fallback model. The fallback always names a real model. Handing the case to a person is a separate `handover_to_human` flag.

Plan and audit still name the least-bad option when nothing clears the bar, and they say so. The selection loop does not. A loop pick must meet the accuracy target and stay inside the cost and latency limits. Otherwise the report says "No model meets the target yet", names the closest option, and flags the step for a human. Targets are never relaxed automatically.

## Selection loop

1. Build a plan screen: accuracy target, cost cap, latency cap, starting candidates with reasons, max rounds, and loop budget.
2. Stop until the developer edits and approves that plan. Existing send, spend, and judge gates still apply.
3. Run one round. Check spend against the remaining loop budget before the round starts.
4. If a step misses, pause. The reasoning model reads scrubbed failed cases and says whether the likely cause is the model, the prompt, bad test cases, or a step that should be split. It also suggests the next candidates. The developer chooses the next round. There is no auto-advance.
5. Stop at the target, the budget cap, or max rounds.

A live Plan or Audit requires a reasoning model. There is no default. The model and gateway are resolved in one place: `MODEL_SELECTOR_REASONING_MODEL` and `MODEL_SELECTOR_REASONING_PROVIDER`, then `reasoning_model` and `reasoning_provider`, then `judge_model` and `provider`. The run plan and the send approval show the chosen model, the gateway, and where each value came from. One run-plan approval and the spend cap cover every benchmark and judge call in that round. One send approval covers every reasoning call on the scrubbed code or doc. Config `preapprovals` can record the model, gateway, purpose, and cap so a repeat run does not ask again. Each call is logged with model, provider, purpose, approval id, and cost. Keys stay in the environment. Offline runs use a local mock and label the output as offline test output.

## Synthetic data honesty

- User examples are kept and marked `example`
- Extra cases are generated by one family (a model family on live runs, templates offline)
- The judge, when used, must come from a different family
- If every case for a task is synthetic or example-only, the decision is flagged `synthetic_only`
- `--approve-samples` writes cases for human review and stops before the paid run

## App inputs and calibration

Steps come from the user's inputs at run time: a connected code repo, or a design doc, PDF, or image when there is no code. Calibration proposes code, decision, small, or frontier for each step in that description. A `runtime` command runs any user pipeline of code steps and model decisions. Sample apps under `examples/` can plug in their own simulator. The core does not load a sample architecture.

## What v1 does not do

- No hosted UI or multi-tenant service
- Live vendor calls were not made here. Request and response shapes follow each vendor's public docs and are covered by mocked HTTP tests.
- OpenRouter's documented generation API fetches one id at a time; a time window applies to a JSON export.
- The OpenRouter Decisions client follows published docs; live verification needs a real key.
- Catalog prices and latencies are priors until a run measures them
- Code-tier rules for a product repo are registered by that repo; a sample may register its own code rules
