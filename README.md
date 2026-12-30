# model-selector

**Find the right AI model for each step of your app, and know why.**

An AI app often does several jobs: sort a request, look something up, write a reply. Using one large model for all of them can cost more and be slower than needed. model-selector tries different models on each job, using examples with known answers, and tells you which one to use and which to keep as a backup.

It runs on your own computer. It asks before it spends money, and it never changes your live app by itself.

> **Alpha release.** Tried with OpenRouter, Anthropic and a LiteLLM proxy. Azure OpenAI and Gemini are experimental.

## Which way should I start?

| You have | Use | You get |
| --- | --- | --- |
| An idea or a design document, no code yet | **Plan** | The steps in your app and a model for each |
| An app that already calls AI models | **Audit** | A second opinion on the models you use, and the code changes to review |
| A live app and saved test examples | **Watch** | A check on whether another model now does better |

## What you get

A report like this one:

| Step | Use this model | Backup |
| --- | --- | --- |
| Sort the request | A small, cheap model | Another small model |
| Look up the account | No AI needed, a simple rule will do | |
| Write the reply | A stronger model | |

Each choice comes with its score, cost and speed. If no model is good enough, the report says so instead of guessing.

## How it works

1. **You say what matters.** Accuracy, speed or cost, and the most you are willing to spend on testing.
2. **It gets test examples.** Use your own, or let it write some for you.
3. **It asks before spending.** You see the models it will try and the estimated cost.
4. **It tests and reports.** You decide what to do with the result.

If it writes the examples, **read them before trusting the scores**. An AI can write a wrong "correct answer". The report flags cases where every model disagrees with the expected answer, but it cannot catch every mistake.

## Try it in five minutes (free, no account needed)

This practice run uses pretend models, so it costs nothing. Its scores are not real; it shows you how the tool works.

You need [Python](https://www.python.org/downloads/) 3.10 or newer. Check with `python3 --version`. Download the project, open a terminal in its folder, and run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install .
model-selector plan examples/support-ticket-bot/design.md \
  --offline \
  --config examples/support-ticket-bot/model-selector.yaml \
  --out .model-selector/plan
```

On Windows, use PowerShell and run this instead:

```powershell
python3 -m venv .venv
.venv\Scripts\activate
python3 -m pip install .
model-selector plan examples/support-ticket-bot/design.md --offline --config examples/support-ticket-bot/model-selector.yaml --out .model-selector/plan
```

Then open `.model-selector/plan/report.html` in your browser.

## Run it with real models

**1. Set your key.** For OpenRouter:

```bash
export OPENROUTER_API_KEY=your-key
```

In PowerShell, use `$env:OPENROUTER_API_KEY="your-key"`.

**2. Describe your app** in a file called `design.md`:

```markdown
## Tasks

### classify-ticket
- id: classify-ticket
- task_type: pick_one
- choices: billing, bug, how_to
- question: Classify the ticket as billing, bug, or how-to

Examples:
- input: I was charged twice on my invoice
  expected: billing
- input: The export button crashes the page
  expected: bug
```

**3. Save your settings** in a file called `model-selector.yaml`:

```yaml
version: 1
budget_usd: 0.50          # the most this test may spend
provider: openrouter
judge_model: anthropic/claude-haiku-4.5
judge_family: anthropic
generator_model: openai/gpt-4o-mini
max_rounds: 2
targets:
  default:
    accuracy: 0.80        # 80% of answers must be right
    latency_ms: 2000      # preferred answer time
ranking:
  priority: accuracy      # or speed, or cost
  limits:
    accuracy: hard
    cost: hard
    latency: soft
```

To use Anthropic instead, set `ANTHROPIC_API_KEY`, `provider: anthropic`, and `judge_model: claude-haiku-4-5`.

**4. Run it.**

```bash
model-selector plan design.md --config model-selector.yaml --out .model-selector/plan
```

It shows what it will send and what it will cost, then waits for your yes. For an app that already has code, use `model-selector audit path/to/your-app --config model-selector.yaml --out .model-selector/audit`.

## Your data

Before anything is sent to a model, the tool removes emails, phone numbers and similar details. This can miss things, so do not test with sensitive data you could not afford to share. Reports contain your test examples and the models' answers. Read one before you pass it on.

## Good to know

- Review the test cases every time. The tool writes them, so rules may be invented and expected answers may be debatable.
- The "approx. max cost" is an estimate, usually above the real bill. Your budget still caps the spend.
- Azure OpenAI and Gemini have not been tried with real accounts.
- To run without a terminal, put a budget and targets in a settings file.
- In your own test cases, including ones you edit by hand, full names, emails and phone numbers are removed before anything is sent, whichever service is used. This can miss things: single first names, names in lower case and names with accents get through, and a product name can be taken for a person. Do not put real people's details in test cases.
- A pull request changes the model and where the request is sent. Each change is tried once with a small paid request first, and a step that cannot be changed safely is left out with the reason.
- Behind a company proxy, the tool cannot check where a provider's web address leads. It still only contacts approved providers over a secure connection.

See [open issues](https://github.com/nlabhilash29/model-selector/issues) for what is being worked on.

## Learn more

- [Reference](docs/reference.md): all settings, approvals, gateways and limitations
- [Getting started](docs/getting-started.md), [providers](docs/providers.md), [architecture](docs/architecture.md), [security](docs/security.md)
- [Contributing](CONTRIBUTING.md), [code of conduct](CODE_OF_CONDUCT.md), [reporting a security problem](SECURITY.md)

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Copyright 2026 Abhilash N L.
