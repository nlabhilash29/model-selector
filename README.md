# model-selector

model-selector is a local tool for choosing which model, if any, should handle each step of an application. You set the targets, the budget, and how models are ranked. The tool tests candidates on your cases and writes a report. It does not change production by itself.

## What it does

You describe the steps, or point the tool at a repository that already calls models. After you approve the plan and the spend, it runs the candidates you chose and writes a primary model and a secondary model for each step. A step that is a fixed rule can stay as **Simple rules (no AI)**.

The recommendation is a file and, if you ask, a reviewable pull request. The tool never merges that pull request.

## Three ways to start

```mermaid
flowchart TD
  start[What do you have today?]
  start -->|A design, and no code yet| plan[Plan]
  start -->|Code that already calls models| audit[Audit]
  start -->|A live app and saved evals| watch[Watch]
  plan --> report[Report: primary and secondary model per step]
  audit --> report
  watch --> changed{Did another model win under your ranking?}
  changed -->|Yes| report
  changed -->|No| quiet[No change recommended]
```

| Entry point | Use it when | What you get |
| --- | --- | --- |
| **Plan** | You have a design doc, a PDF, or a diagram, and the code is not written yet | Inferred steps, a test plan, and a recommendation for each step |
| **Audit** | The code already calls models | The call sites, a re-test, and a patch you can review |
| **Watch** | A choice is already live | A re-run when candidates change, and a report only if another model wins under your ranking |

## Several repos and a reasoned flow

Audit and Plan can take more than one repo. Repeat `--repo`, or list the repos in `model-selector.yaml`. One repo behaves as before.

By default, Plan and Audit draft an ordered list of steps before testing. Each step gets a short purpose and the steps it feeds, including links across repos. A live run asks before any code or design text leaves the machine. The approval shows the files, the size, the model, and the host. Secrets and personal data are scrubbed first. You then edit `flow.yaml` and approve it before testing starts. Nothing advances on its own.

A live Plan or Audit needs a reasoning model. There is no default model and no default gateway. Set `MODEL_SELECTOR_REASONING_MODEL` and `MODEL_SELECTOR_REASONING_PROVIDER`, or set `reasoning_model` and `reasoning_provider` in `model-selector.yaml`, or set `judge_model` and `provider`. If none of those is set, an interactive run asks once. A non-interactive run stops and writes no plan.

If you decline the send, or the reasoning model fails or returns nothing usable, the run stops and writes no plan. `--offline` stays local and labels the result as offline test output, not a real plan. Structured YAML task blocks in a design doc stay exactly as written. `--no-reasoned-flow` means the run will use only those YAML steps. If the doc has none, the run stops.

No model call runs without an approval already given in this run. A first interactive run asks one question per screen. It starts with the budget, for example `1` or `$1`. Before any code is sent, it says which model will read the code and waits for `y`. The summary offers three reasoning models from your gateways. The run plan lists each step's candidates, gateway, sample cases, and cost against the budget. One run-plan approval covers synthetic generation and the spend cap. A repeat run with a saved config asks three times, and asks for the flow review again only when the steps changed. A limit is **Must meet** or **Preferred**. Matching `preapprovals` let a CI run ask nothing.

## Quickstart

You need Python 3.10 or newer. Check with `python3 --version`.

From a fresh checkout:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install .
model-selector --help
model-selector plan examples/support-ticket-bot/design.md \
  --offline \
  --config examples/support-ticket-bot/model-selector.yaml \
  --out .model-selector/plan
```

On Windows, use PowerShell. The `\` line breaks above do not work there, so run the command on one line:

```powershell
python3 -m venv .venv
.venv\Scripts\activate
python3 -m pip install .
model-selector plan examples/support-ticket-bot/design.md --offline --config examples/support-ticket-bot/model-selector.yaml --out .model-selector/plan
```

The offline run uses a mock provider. It does not need API keys. Open `.model-selector/plan/report.md`.

To audit a repository that already calls models:

```bash
model-selector audit path/to/your-repo \
  --offline \
  --config path/to/model-selector.yaml \
  --logs path/to/calls.jsonl \
  --out .model-selector/audit
```


For a live run, you choose the gateway and the models. Keys stay in the environment.

## Gateway support for this alpha

| Status | Gateways |
| --- | --- |
| Supported and tested | OpenRouter, Anthropic direct, LiteLLM |
| Experimental | Azure OpenAI, Gemini (not yet tested with a live account) |
| Coming next | Amazon Bedrock |

Groq stays in the code. It is not listed as supported until a live check passes. OpenAI direct also stays in the code and is not in the alpha supported list.

A LiteLLM proxy on your own machine needs `MODEL_SELECTOR_ALLOW_LOCALHOST=1` when you name it with `LITELLM_BASE_URL`.

## Known issues for this alpha

- Azure OpenAI and Gemini are Experimental. They are in the code, but they have not been tested with a live account.
- Amazon Bedrock is not supported in this release.
- Behind a proxy (`HTTPS_PROXY`), the proxy looks up provider names, so the tool cannot check the address it resolves to. The host allowlist and TLS verification still apply.

## Add your own model gateway

Any OpenAI-compatible gateway can be added in `model-selector.yaml`. The key stays in the environment variable you name. The host is allowed because the config names its base URL. You can also add hosts with `MODEL_SELECTOR_ALLOWED_HOSTS`.

```yaml
providers:
  - name: my-gateway
    type: openai-compatible
    base_url: https://gateway.example/v1
    api_key_env: MY_GATEWAY_API_KEY
models:
  - id: my-gateway-small
    model: my-org/my-model
    provider: my-gateway
    class: small
    input_cost_per_mtok: 0.10
    output_cost_per_mtok: 0.40
```

```bash
export MY_GATEWAY_API_KEY=...
model-selector plan path/to/design.md --config model-selector.yaml --out .model-selector/plan
```

A localhost gateway is allowed when that base URL is in the same config.

```bash
model-selector plan path/to/your-design.md --config path/to/model-selector.yaml --out .model-selector/plan
model-selector audit path/to/your-repo --config path/to/model-selector.yaml --logs path/to/calls.jsonl --out .model-selector/audit
```

See [docs/getting-started.md](docs/getting-started.md) for the knobs you set.

## Knobs you decide

The tool does not pick these for you. A non-interactive run stops with an error if a required choice is missing.

- **Ranking priority.** Accuracy, speed, cost, or a custom order or weights.
- **Hard or soft limits.** A hard limit rejects a model that misses it. A soft limit still allows the model, and the report flags the miss.
- **Test budget.** The spend cap for the whole evaluation.
- **Production cost limit per agent run.** Optional. The recommended combination must fit this limit.
- **Accuracy and speed targets.** One global pair, or per-step overrides. The tool asks whether every step uses the same targets.
- **Max rounds.** How many selection rounds you allow.
- **Judge model and candidate models.** You name them in config. The tool does not ship a default model for a tier.
- **Calibration.** You approve or change whether each step is code or a model.

At the run-plan approval gate, the tool shows these ranking options and records your choice in `approvals.yaml`.

## Approval gates

Nothing paid runs without approval. The ordered flow is `model-selector flow`.

1. **Calibration.** You approve or change the proposed handling of each step.
2. **Data access.** Logs are not read until you approve this gate.
3. **Run plan.** You review the steps, candidates, targets, ranking, and budget.
4. **Spend cap.** The estimate is checked before any paid call.
5. **Between-rounds pick.** If a step misses, the loop pauses and you choose the next round.
6. **PR output.** A pull request can be opened for review. It is never merged by the tool.

## Privacy

Before a case is sent to a model, the tool scrubs emails, phone numbers, and similar identifiers. You can list catalog terms that should stay readable. Reports show scores, model names, and the test inputs and answers, after that scrubbing. `answers.json` holds each model's answers and is readable only by you on macOS and Linux. Scrubbing can miss things, so read a report before you share it, and keep the output folder out of version control.

## How to read the results

The report shows the ranking priority you chose and the targets for each step, then a full table for each scenario type. Steps are numbered. The Step column describes the step in terms of the request being tested, not a generic stage name.

| Step | Models suggested and tested | Primary model | Reason | Secondary model | Reason |
| --- | --- | --- | --- | --- | --- |

If no model meets a hard limit, the primary column says **No model meets the target yet** and names the closest model.

If Audit finds no call sites, it warns and asks you to declare wrappers or call sites in `model-selector.yaml`. Nested logs with a `steps` list are split by step. Generated files `pipeline.yaml`, `calibration.yaml`, and `approvals.yaml` belong in the target repo's ignore list unless you mean to commit them. Scrubbed log cases are written owner-only to `log-cases.jsonl` in the run output directory. See [docs/getting-started.md](docs/getting-started.md).

## Cost

You set the budget. The tool estimates the run before any paid call and stops if the estimate is over the cap you approved.

The estimate is approximate. It adds a 1.2× margin (`estimate_safety_margin` in the config) and does not include the calls that draft the flow and suggest models. On OpenRouter it uses the listed price of each model.

## Samples

Folders under `examples/` are samples. Their config files contain that sample's settings, not rules of the tool. `examples/support-ticket-bot` is a small three-step app. `examples/acme-service-desk` is a larger fictional service-desk sample. `tests/fixtures/parcel-router` is a warehouse fixture with CSV logs.

## FAQ

**Does the tool prefer accuracy, speed, or cost?** You choose. The report shows the priority you recorded.

**What if a limit is soft?** A model that misses a soft limit can still be recommended, and the reason says which limit it missed.

**What if nothing meets a hard limit?** The report says no model meets the target yet. It does not change your target.

**Can I use my own gateway?** Yes. See [docs/providers.md](docs/providers.md).

**Will it change production by itself?** No.

## Docs

- [docs/getting-started.md](docs/getting-started.md)
- [docs/providers.md](docs/providers.md)
- [docs/architecture.md](docs/architecture.md)
- [docs/security.md](docs/security.md)

## Known limitations

- Offline runs use a mock provider. Those scores validate that the flow, graders, and logs are wired correctly. They do not measure model quality.
- If a logged expected answer is not determined by the logged input, the offline mock cannot recover that answer. A low score in that case is a mock limitation, not a live-model measurement.
- The offline mock answers from the input shape only. It does not use practice-agent step ids, field names, or domain words such as contractor or admin access. A lower fixture score after that change is a mock limitation.
- Audit and loop score the same cases with the same grader. A pick can still differ only when the two runs were given different candidate lists.
- Plan does not read production logs. Steps with no design examples or approved eval cases are listed as having no cases.
- A logged input that is truncated or invalid JSON is reported and left unscored. The tool does not invent the missing text.
- An empty ranking or a missing expected answer is reported and left unscored.
- Step ids match across hyphen, underscore, and case differences. An explicit `log_mapping.step_map` still wins.
- `apply --open-pr` commits the review branch locally. If the remote is GitHub and `gh` is installed, it can open a pull request. If `gh` is missing, the branch stays local and the command says to install `gh` or open the pull request yourself. Any other remote is left for you to open on that host. The tool never merges.
- A repository `plugin.py` runs only after `--allow-plugin`.
- Live calls need the gateway key in the environment. Offline mode needs no key.

## Tests

```bash
python3 -m pip install -e ".[dev]"
pytest
```

## Contributing and security

See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Copyright 2026 Abhilash N L.
