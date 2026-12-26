# First live run

This is the path for a first paid run, done the way a developer would: fresh clone, one key, synthetic example data only. Do not point this guide at customer logs or production traces.

Use a sample under `examples/` or your own design. Sample names and emails are fictional.

## 1. Clone and install

```bash
git clone https://github.com/nlabhilash29/model-selector.git
cd model-selector
python3 -m pip install -e .
```

LiteLLM is optional. An OpenRouter key is enough for this run.

## 2. Set the key in the environment

Put the key in the shell or in Cursor's environment. Do not paste it into a source file, a YAML file, or a commit.

```bash
export OPENROUTER_API_KEY=...   # paste only into the shell, never into a tracked file
```

Optional extras, if you have them:

```bash
export ANTHROPIC_API_KEY=...    # direct Anthropic host
export GROQ_API_KEY=...         # Groq host
export MY_GATEWAY_API_KEY=...    # key for a gateway you added in config
```

`.env` is gitignored. If you use one, keep it local.

## 3. Check the providers

```bash
model-selector providers list
model-selector providers test openrouter
model-selector providers test openrouter-decisions
```

`providers test` lists model ids. It does not print the key. A failed test exits non-zero. If you set an optional key, also run `providers test anthropic`, `providers test groq`, or `providers test openai-compatible`. `providers test openrouter-decisions` lists decision models, not chat models.

If this machine resolves public provider names to `198.18.0.0/15`, set `MODEL_SELECTOR_ALLOW_BENCHMARK_DNS=1`. That opt-in covers only the benchmark range. Do not set `MODEL_SELECTOR_ALLOW_PRIVATE_URLS` for this.

With only OpenRouter, chat models go through OpenRouter and decision models go through OpenRouter Decisions (`POST /api/v1/decisions`).

## 4. Suggest a test plan

Suggest does not send samples and does not spend money.

```bash
model-selector suggest examples/support-ticket-bot/design.md \
  --out .model-selector/live/suggest
```

Read `.model-selector/live/suggest/test-plan.md`. Catalog cost and latency are priors, not measurements. For a cheap first run, edit `test-plan.yaml` and keep a short list: code, one decision model, one small chat model, and one stronger chat model for the hard steps.

## 5. Plan, and meet the gates

Use the live example config: $2 cap, one repeat, at most 3 cases per task, no extra synthetic generation.

```bash
model-selector plan examples/support-ticket-bot/design.md \
  --config examples/support-ticket-bot/model-selector.live.yaml \
  --test-plan .model-selector/live/suggest/test-plan.yaml \
  --repo examples/support-ticket-bot/sample-repo \
  --budget 2 \
  --out .model-selector/live/plan
```

The tool stops at each gate and waits. Answer `y` only after you have read the summary. A blanket yes is not accepted. In CI, use a reviewed approvals file instead of an interactive prompt.

You will see these gates on a live plan:

1. **Send.** Which providers will receive samples, how many samples, and how many records the scrubber changed. The summary does not include the sample text.
2. **Spend.** Itemized estimate per candidate, the raw total, the safety margin, the margined total, and the $2 cap. If the margined estimate is over the cap, the run stops before any paid call. During the run, spend is tracked and the run aborts if the cap is reached.
3. **Judge.** Shown because handover summary and root-cause use an LLM judge. The judge family is different from the generator family.

`--dry-run` prints every gate summary and does not call a model.

Approvals are appended to `.model-selector/approvals.jsonl` with timestamp, approver, and the gate summary.

## 6. What the plan writes

All of these stay under `.model-selector/`, which is gitignored.

| File | Meaning |
| --- | --- |
| `test-plan.yaml` / `test-plan.md` | Candidates you agreed to test, and why |
| `evals/*.jsonl` | Cases used for the run. Local only. Do not commit them if they ever contain real inputs |
| `model-decisions.yaml` | Per-task pick, fallback, and evidence |
| `report.md` / `report.html` | Aggregate quality, cost, latency p50/p95. No raw samples |
| `run.json` | Same aggregates, plus dataset hash and seed |
| `checkpoint.json` | Lets a crashed run skip candidates that already finished |
| `adapters/` | Gateway config snippets generated from the decisions |

If a score rests only on the design-doc examples, the report says so.

## 7. Re-run the saved evals

```bash
model-selector run \
  --evals .model-selector/live/plan/evals \
  --test-plan .model-selector/live/suggest/test-plan.yaml \
  --config examples/support-ticket-bot/model-selector.live.yaml \
  --budget 2 \
  --out .model-selector/live/rerun
```

You will meet the send, spend, and judge gates again.

## 8. Rebuild the report

```bash
model-selector report .model-selector/live/plan/run.json --out .model-selector/live/report
```

Open `report.html`. Check the pick, the fallback, measured quality against the bar, cost, and latency.

## 9. Apply, and meet the write gate

Apply writes proposed config. It does not merge anything.

```bash
model-selector apply .model-selector/live/plan/model-decisions.yaml \
  --repo examples/support-ticket-bot/sample-repo \
  --out .model-selector/live/adapters
```

The **write** gate prints the diff first (or the first 80 lines plus the patch path). Read that diff, `apply-review.md`, and `model-selector.patch`. Each call site is patched on its own line. Approve only if the model changes are the ones you want. Do not pass `--open-pr` on this first run unless you intend to open a review PR. The tool never merges.

If plan ran without `--repo`, apply still maps design tasks onto the sample repo by file and function name. Pass `--map mapping.yaml` when the names do not line up.

## 10. Optional audit of the sample repo

The sample logs are synthetic. Pulling them still hits the **logs** gate, which shows the source, time window, record-count estimate, and fields.

```bash
model-selector audit examples/support-ticket-bot/sample-repo \
  --config examples/support-ticket-bot/model-selector.live.yaml \
  --logs examples/support-ticket-bot/logs/requests.jsonl \
  --budget 2 \
  --out .model-selector/live/audit
```

Pulled records are stored under `.model-selector/data` with restricted permissions. Delete them when you are done:

```bash
model-selector clean-data --yes-clean
```

## If something fails

- Missing key: `providers test` says which env var is unset.
- Gate blocked: re-run in a terminal and answer the prompt, or pass the matching `--approve-send`, `--approve-spend`, `--approve-judge`, `--approve-write`, or `--approve-logs`.
- Over budget: lower the candidate list or raise `--budget` yourself. The tool will not raise the cap for you.
- Scrubbing stays on. `--allow-unscrubbed-pii` is a documented opt-out and must not be used on customer data.
