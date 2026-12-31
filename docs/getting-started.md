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
| Anthropic | `ANTHROPIC_API_KEY` |
| Azure OpenAI | Experimental, not yet tested with a live account. `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_API_VERSION` |
| Gemini | Experimental, not yet tested with a live account. `GEMINI_API_KEY` or `GOOGLE_API_KEY` |
| OpenAI | `OPENAI_API_KEY` |

Also set `judge_model`, `generator_model`, and the candidate list in your config when the run needs them. A live judge run stops if `judge_model` is missing.

## Several repos

Pass `--repo` once for each repository, or set `repos` in the config. Call sites remember which repo they came from.

After an audit, the pull request screen lists the changes under each repo, and typing `y` opens one pull request in each repo that has changes. Each pull request holds only that repo's changes, keys and new files, so you can merge them separately. A step that is called in two repos appears under both. If one repo fails, the others still go ahead, and the ending shows the commands to finish that one yourself. A folder that is not a git repository is listed, but gets no pull request. The patch and pull request text for each repo are saved in `repos/<repo name>/pr` in the output folder.

Functions with the same name in two repos are tested as one step when they ask the same thing, and as separate steps when they do not. Repos with the same folder name are shown with the folder above it, such as `team-a/service`.

Apply writes one patch and one review file per repo. With `--open-pr`, each repo that has changes gets its own pull request. If `gh` is missing, that repo keeps the local branch and says so. A step that matches no call site is listed as a warning. The run continues.

## Reasoned flow

A live Plan or Audit needs a reasoning model. The tool does not pick one for you. Set it in one of these ways, in this order:

1. `MODEL_SELECTOR_REASONING_MODEL` and `MODEL_SELECTOR_REASONING_PROVIDER`
2. `reasoning_model` and `reasoning_provider` in `model-selector.yaml`
3. `judge_model` and `provider`

If none is set, an interactive run asks for the model and the gateway before any code or design text is sent, and offers to save the answer. A run with no terminal, or a declined answer, stops and writes no plan, no flow, no patch, and no pull request.

Plan, Audit, suggest, and flow draft the ordered steps by default, for one repo or several. Pass `--no-reasoned-flow` or set `reasoned_flow: false` only when the design doc already contains YAML task blocks. Those blocks are used exactly. If there are no YAML steps, the run stops.

Before a live send, approve the `design-send` or `flow-send` gate. The gate shows what will be sent, and the model and gateway that will receive it. `.env` files, key files, binary files, and gitignored files are not sent. The run writes `flow-send.json` or `design-send.json` with file names and sizes only.

Then review `flow.yaml`. You can reorder, rename, merge, split, or delete steps and fix the links. Approve the `flow` gate after that. Testing does not start before this approval.

The run plan lists each step's candidates and gateway, synthetic-generation cost, judge cost when the step is graded by a model, sample test cases, the estimated cost for that step, and the total against the test budget. A missing price is shown as price unknown and counted at the conservative tier floor for 400 input tokens and 80 output tokens. A reasoning model with no catalog price is shown the same way and counted at the $0.01 planning assumption. You can add or remove a candidate before you approve. That one approval covers synthetic generation, the spend cap, and every benchmark and judge call in the round. A config model with no provider stops the run and names the model. The code or doc send approval stays separate and comes before the flow review. Candidates come from each gateway that has a key, using that gateway's model list and the built-in catalog. A model whose gateway has no key is dropped and listed with the reason. Nothing is sent to a different gateway.

Save repeat approvals in config so a later run does not ask again:

```yaml
preapprovals:
  - gate: plan
    model: your-reasoning-model
    gateway: your-gateway
    purpose: benchmark
    cap: 2.0
```

Each saved row needs the gate, model, gateway, purpose, and cap. A non-interactive run uses those rows. If a call has no matching approval, the run stops and sends nothing.

A first interactive run asks six times: the test budget, the summary, the code or doc send, the flow review, the run plan, and the pull request. A round pick and an over-budget pause appear only when they apply. The summary lists three reasoning models from your gateways, strongest, balanced, and cheapest, with the gateway and the estimated planning cost. The strongest is selected and saved when you accept. A repeat run with a saved config asks three times: the send, the run plan, and the pull request. The flow review is asked again only when the step ids changed. With matching `preapprovals`, a CI run asks nothing.

Every call that runs is logged with model, provider, purpose, approval id, and cost. The total counts against the spend cap.

If you decline the send, or the reasoning model fails, times out, or returns nothing usable, the run stops and writes no plan. `--offline` does not call a model. Its output is labeled offline test output, not a real plan. YAML task blocks in the design doc are kept exactly.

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
