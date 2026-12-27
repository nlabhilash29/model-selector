# Getting started

This note is for a first evaluation. The short version is in the README.

## Install

```bash
python3 -m pip install -e ".[dev]"
```

Python 3.10 or newer is required.

## Configure a gateway

You choose the host and the models. The tool does not ship a default model for each tier.

| Gateway | What you set |
| --- | --- |
| LiteLLM | `LITELLM_BASE_URL`, and `LITELLM_API_KEY` if the proxy requires it |
| OpenRouter | `OPENROUTER_API_KEY` |
| Azure OpenAI | `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_API_VERSION` |
| OpenAI | `OPENAI_API_KEY` |

Also set `judge_model`, `generator_model`, and the candidate list in your config when the run needs them. A live judge run stops if `judge_model` is missing.

## Several repos

Pass `--repo` once for each repository, or set `repos` in the config. Call sites remember which repo they came from. Apply writes one patch and one review file per repo. With `--open-pr`, each repo that has changes gets its own pull request. If `gh` is missing, that repo keeps the local branch and says so. A step that matches no call site is listed as a warning. The run continues.

## Reasoned flow

`--reason-flow` asks the reasoning model to draft the ordered steps. The same draft is used when a design doc is free-form, or when a design doc and repos are both given. The draft lists mismatches between the doc and the code.

Before a live send, approve the `design-send` or `flow-send` gate. The gate shows what will be sent, to which model and host. `.env` files, key files, binary files, and gitignored files are not sent. The run writes `flow-send.json` or `design-send.json` with file names and sizes only.

Then review `flow.yaml`. You can reorder, rename, merge, split, or delete steps and fix the links. Approve the `flow` gate after that. Testing does not start before this approval.

Offline mode, a declined send, or a missing reasoning model falls back to the static scan or the rule-based design parser. The command says which fallback it used. YAML task blocks in the design doc are kept exactly.

## Offline dry run

```bash
model-selector plan examples/support-ticket-bot/design.md \
  --offline \
  --config examples/support-ticket-bot/model-selector.yaml \
  --out .model-selector/plan
```

The sample config records that sample's ranking choice. Copy it and change the knobs for your own run.

## Knobs

Put these in `model-selector.yaml`:

- `budget_usd`: the test budget spend cap for the evaluation
- `per_run_cost_limit_usd`: optional production cost limit for one agent run
- `targets.default.accuracy` and `targets.default.latency_ms`: the global targets
- `targets.steps.<id>.accuracy` and `targets.steps.<id>.latency_ms`: optional per-step overrides
- `max_rounds`

Old configs that still use `quality_bar` and `latency_budget_ms` load as `targets.default`. Old per-step cost fields are ignored after a warning.

An interactive run asks for the test budget, then the optional per-run cost limit, then `Use the same accuracy and speed targets for every step? [Y/n]`. The default answer is yes.
- `judge_model` and `generator_model`
- `ranking.priority`: `accuracy`, `speed`, `cost`, or `custom`
- `ranking.order` or `ranking.weights` when the priority is `custom`
- `ranking.limits.accuracy`, `ranking.limits.cost`, and `ranking.limits.latency`: each `hard` or `soft`

A hard limit rejects a miss. A soft limit flags a miss and still allows the model.

If `ranking` is missing, an interactive run asks for the priority and whether each limit is hard or soft, then records the answer in `approvals.yaml`. A non-interactive run stops and asks you to set `ranking` in the config. It does not assume a priority.

## Wrapped model calls

If the app calls models through its own functions, Audit follows those wrappers back to the call sites. It reads per-step models from config files such as `models.json` and links prompt files when it can. If it finds no call sites, Audit warns and asks you to declare them:

```yaml
wrappers:
  - Runtime.ask
call_sites:
  - step: classify
    file: app/steps.py
    model: your-model-id
log_mapping:
  steps_field: steps
  step_field: step
```

Nested log records with a `steps` list are split into one record per step. Step names match after treating hyphens and underscores as the same. An explicit `log_mapping.step_map` overrides that. Unmatched log steps are reported. The scored answer is a label field such as `kind` or `decision` when the logged output is JSON. Set `expected_fields` in config to choose the field per step.

`max_cases_per_task` limits both the run and the cost estimate.

## Generated files in the target repo

Calibration, flow, and approvals write `pipeline.yaml`, `calibration.yaml`, and `approvals.yaml` into the target repo. Add them to that repo's `.gitignore` if they should stay local, or review them before commit. They can contain step names and approval records. Flow writes scrubbed log cases to `log-cases.jsonl` in the run output directory, with owner-only permissions. These files must not contain raw log text or API keys.

A repository `plugin.py` executes code. Review it, then pass `--allow-plugin`. `pipeline.yaml` does not need that flag.

`apply --open-pr` commits the review branch only when `git user.name` and `git user.email` are set. If they are missing, the patch stays staged on `model-selector/apply-decisions` and the command says so. If the remote is GitHub and `gh` is not installed, the branch is still committed locally and the command says to install `gh` or open the pull request yourself. Nothing is pushed or merged.

## Point it at your own work

```bash
model-selector plan path/to/design.md --config path/to/model-selector.yaml --out .model-selector/plan
model-selector audit path/to/your-repo --config path/to/model-selector.yaml --logs path/to/calls.jsonl --out .model-selector/audit
```

A design can be markdown, a PDF, an SVG, or a PNG with embedded text. A plain screenshot needs `--vision`, and the image is sent only after you approve the send gate.

## Reading a report

Read the chosen priority and the targets first. Then read each numbered step, written for the request under test. **Simple rules (no AI)** means the step stays in code.
