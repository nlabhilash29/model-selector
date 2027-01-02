# model-selector

**Find the right AI model for each step of your AI agent, and know why.**

An AI agent often does several jobs: sort a request, look something up, write a reply. Using one large model for all of them can cost more and be slower than needed. model-selector tries different models on each job, using examples with known answers, and tells you which one to use and which to keep as a backup. It works for any app that calls AI models, too.

It runs on your own computer. It asks before it spends money, and it never changes your live agent by itself.

> **Alpha release.** Runs on macOS, Linux and Windows. Tried with OpenRouter, Anthropic and a LiteLLM proxy. OpenAI directly is supported but not yet tried with a real account. Azure OpenAI and Gemini are experimental.

## Quick start

You need [Python](https://www.python.org/downloads/) 3.10 or newer, Git, an [OpenRouter](https://openrouter.ai/) API key, and an AI agent, or any app that already calls AI models.

```bash
git clone https://github.com/nlabhilash29/model-selector
cd model-selector
python3 -m venv .venv
source .venv/bin/activate
pip install .
export OPENROUTER_API_KEY=your-key
cd path/to/your-agent
model-selector audit .
```

On Windows, use PowerShell, type `python` where you see `python3`, activate with `.venv\Scripts\activate`, and set the key with `$env:OPENROUTER_API_KEY="your-key"`. If activation is blocked, run `Set-ExecutionPolicy -Scope Process RemoteSigned` first.

On Ubuntu or Debian, first run `sudo apt install python3-venv`.

A first run on two small sample agents, with ten steps between them, took 20 to 40 minutes and cost under $1. Larger agents take longer and cost more, and the budget you type caps what it can spend. To open a pull request, you also need the [GitHub CLI](https://cli.github.com/) signed in.

No key yet? [Try it free, with made-up results](#try-it-free-with-made-up-results).

## Where to start

Point **audit** at an agent that already calls AI models. It reads your code to find each step, tries other models on them, and gives you a report and the code changes to review. Bring your own test cases, or have them written for you.

## What you get

A report like this one:

| Step | Use this model | Backup |
| --- | --- | --- |
| Sort the request | A small, cheap model | Another small model |
| Look up the account | No AI needed, a simple rule will do | |
| Write the reply | A stronger model | |

Each choice comes with its score, cost and speed. If no model is good enough, the report says so instead of guessing.

## How it works

1. **You point it at your agent.** One repository or several.
2. **You say what matters.** Your accuracy and speed targets, how to rank accuracy, cost and speed, and the most you are willing to spend on testing.
3. **It finds the steps that call a model.** It asks before sending your code anywhere, and you check the list it found.
4. **It gets test cases.** Bring your own (JSONL, DeepEval, Promptfoo or Braintrust), have them written for you, or combine both. It uses up to 10 per step unless you ask for more.
5. **It tests a shortlist of models on each step.** You see the models and the estimated cost first. Each test case is run three times, and a model that clearly cannot pass is stopped early.
6. **It reports and suggests.** For each step you see the recommended model, a backup, and their accuracy, cost and speed. If no model is good enough, it says so.
7. **It can check the whole flow first.** Each step can pass on its own and still make the final answer worse. [Check the whole flow](#check-the-whole-flow) runs the steps together.
8. **It can open pull requests.** One in each repository with a change, for you to review and merge.

If it writes the examples, **read them before trusting the scores**. An AI can write a wrong "correct answer". The report flags cases where every model disagrees with the expected answer, but it cannot catch every mistake.

## Check the whole flow

Before a pull request, audit offers to run your whole agent with today's models and then with new ones, and to offer only a mix that does as well. Your code really runs, so use a test setup.

**It works for Python code.** Calls written in JavaScript or TypeScript are tested step by step and can go in a pull request, but they are not checked as a flow.

You say where the flow starts, in one of two ways.

**A function.** For an agent that runs in one Python program, type the file and function, such as `app.py:handle`. The function takes one message and returns the answer.

**Docker Compose.** For services that call each other, type `d`. You need Docker Desktop, or Docker with Compose, running. It asks for:

| Question | Example |
| --- | --- |
| Compose file | `docker-compose.yml` |
| Address to send each input to, on your own computer | `http://localhost:8000/handle` |
| Field that holds the input, or Enter to send plain text | `message` |
| Other fields every request needs, as JSON, or Enter | `{"customer_id": "test-1"}` |
| Login header your service needs, or Enter | `Authorization` |
| Its value, typed hidden: nothing shows as you type or paste, then press Enter | `Bearer my-test-token` |

Each input is sent as a POST request. Use a test login: your service receives it. The value is not saved and is left out of anything shown or sent to a model.

The services run as a separate project with their own volumes, which **start empty**, and are removed afterwards. A Compose file that shares volumes, networks, folders or your computer's network with your other work is refused; use a separate test file. Services that answer later, through a queue, are not supported. If a service hides a failed model request and logs nothing recognisable, its fallback answer is judged like any other.

**What happens**

1. It writes 5 test messages for your flow, or you give up to 20 of your own as lines of `{"input": "...", "expected": "..."}`.
2. It shows the plan, the number of runs and the likely cost, and waits for your yes. One run sends every message 3 times.
3. Today's models run twice. That is the score to match.
4. With up to 3 steps to change, it tries every combination of old and new. With more, it adds changes one at a time.
5. The best are run once more, and you see the recommended mix beside today's accuracy, cost and time.

A run takes from a few minutes to about an hour. To stop early, press Ctrl+C.

Two settings in `model-selector.yaml` widen the search, at more time and money:

```yaml
flow_check:
  all_combinations_up_to: 3   # try every combination for up to this many steps
  models_per_step: 1          # 2 also puts each step's second model in the combinations
```

## Try it free, with made-up results

This practice run uses pretend models, so it costs nothing and needs no account. Its scores are not real; it shows you what the screens and report look like. It takes about five minutes.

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
python -m venv .venv
.venv\Scripts\activate
python -m pip install .
model-selector plan examples/support-ticket-bot/design.md --offline --config examples/support-ticket-bot/model-selector.yaml --out .model-selector/plan
```

Then open `.model-selector/plan/report.html` in your browser.

## Run it on your agent

**1. Set your key.** For OpenRouter:

```bash
export OPENROUTER_API_KEY=your-key
```

In PowerShell, use `$env:OPENROUTER_API_KEY="your-key"`. For Anthropic, set `ANTHROPIC_API_KEY` instead.

**2. Run audit** on the folder that holds your agent, with the environment from the practice run still active:

```bash
model-selector audit path/to/your-agent
```

If your agent is spread over several repositories, name the others with `--repo`. A pull request is opened in each repository that has a change:

```bash
model-selector audit path/to/first-repo --repo path/to/second-repo
```

**3. Answer the questions.** It asks for your budget and your accuracy and speed targets, shows what it will send and the approximate maximum cost, and asks whether you have your own test cases. Nothing is sent or spent without your yes.

**4. Read the report.** It is saved as `report.html` in `.model-selector/out` in the folder you ran it from. If you choose a pull request, you need the [GitHub CLI](https://cli.github.com/) signed in.

## Your data

To find the steps in your agent, the parts of your code around each model call are sent to a model you approve, through your own provider. It asks before sending, and you can see the list of files first. The whole-flow check also sends the file where your flow starts, your prompts, and the inputs and final answers to that model.

Before anything is sent to a model, the tool removes emails, phone numbers and similar details. This can miss things, so do not test with sensitive data you could not afford to share. Reports contain your test examples and the models' answers. Read one before you pass it on.

## Good to know

- Your own test cases are used together with your code; they do not replace it.
- Review the test cases every time. The tool writes them, so rules may be invented and expected answers may be debatable.
- The "approx. max cost" is an estimate, usually above the real bill. Your budget still caps the spend.
- Azure OpenAI and Gemini have not been tried with real accounts.
- To run without a terminal, put a budget and targets in a settings file.
- In your own test cases, including ones you edit by hand, full names, emails and phone numbers are removed before anything is sent, whichever service is used. This can miss things: single first names, names in lower case and names with accents get through, and a product name can be taken for a person. Do not put real people's details in test cases.
- A pull request changes the model and where the request is sent. Each change is tried with a small paid request first, and a step that cannot be changed safely is left out with the reason.
- Decision models (small models that answer yes or no, or pick one from a list) can be put into **Python code only**. In JavaScript and TypeScript, the pull request makes ordinary model changes, and a step whose best model is a decision model is left out for you to change yourself.
- Review every pull request and run your tests before merging. A step moved to a decision model is called in a new way, so tests that fake the old call fail until you update them. Set the key the pull request names wherever your code runs.
- Behind a company proxy, the tool cannot check where a provider's web address leads. It still only contacts approved providers over a secure connection.

## Coming next

See the [roadmap](ROADMAP.md) for what is planned, and [open issues](https://github.com/nlabhilash29/model-selector/issues) for known problems.

## Learn more

- [Reference](docs/reference.md): all settings, approvals, gateways and limitations
- [Getting started](docs/getting-started.md), [providers](docs/providers.md), [architecture](docs/architecture.md), [security](docs/security.md)
- [Contributing](CONTRIBUTING.md), [code of conduct](CODE_OF_CONDUCT.md), [reporting a security problem](SECURITY.md)

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Copyright 2026 Abhilash N L.
