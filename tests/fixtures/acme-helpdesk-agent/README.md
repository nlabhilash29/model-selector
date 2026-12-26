# Acme IT Helpdesk

Internal agent that takes an employee message from Slack or Teams, classifies it, matches people and apps in a small context graph, picks a playbook, checks policy, and either finishes the work or hands the ticket to a human queue.

**Practice repo.** This tree is a realistic service for evaluating model choices. Point a scanner such as `model-selector` at it: every model call goes through one client, each step has its own prompt and model name, and some steps are on a larger model than they need.

Customer in the sample data: **Acme**. All names, emails, and phone numbers are synthetic.

## Architecture

```mermaid
flowchart LR
    slack[Slack stub] --> runtime
    teams[Teams stub] --> runtime
    cli[CLI] --> runtime
    runtime[10-step runtime] --> llm[OpenAI-compatible client]
    runtime --> graph[Context graph]
    runtime --> policy[Policy rules]
    llm --> gateway[OpenRouter / LiteLLM / Azure / OpenAI / local]
```

The runtime steps:

1. **Request** — classify service request vs incident
2. **Anchors** — extract person, app or device, access level, intent, goal; match the graph; LLM pick-one when several records match
3. **Playbook** — rank playbooks, check knowledge, decide run / clarify / handover
4. **Facts** — seat, role, department, device health, latency
5. **Policy** — compiled rules, then a fuzzy LLM; R2 needs manager approval
6. **Invoke** — identity group pick, SaaS grant, or incident root cause
7. **Errors** — catalog codes in code; LLM for messy or unknown errors
8. **Act** — install only if the device is compliant; cache, reroute, or restart for incidents
9. **Done** — definition of done; on failure, explain and re-rank
10. **Hand over** — evidence check and handover summary

More detail: [docs/architecture.md](docs/architecture.md).

## Setup

Python 3.11 or newer. The runtime uses the standard library only.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Offline run

No API keys:

```bash
MOCK_LLM=1 python -m helpdesk run "I need Figma admin access"
```

The CLI also turns mock mode on if `MOCK_LLM` is unset. Other useful commands:

```bash
MOCK_LLM=1 python -m helpdesk run "VPN keeps dropping from home"
MOCK_LLM=1 python -m helpdesk run "Please give me Figma viewer access"
MOCK_LLM=1 python -m helpdesk run --channel slack --payload data/samples/slack_event.json
MOCK_LLM=1 python -m helpdesk run --json "I forgot my password"
pytest
```

Figma **admin** is R2, so the sample command hands over for manager approval. Figma **viewer** access can resolve when a seat is free.

## Live run

Copy `.env.example` and point the client at any OpenAI-compatible gateway:

```bash
export MOCK_LLM=0
export LLM_API_KEY=...
export LLM_BASE_URL=https://openrouter.ai/api/v1
python -m helpdesk run --live "I need Figma admin access"
```

Azure OpenAI: set `LLM_BASE_URL` to the deployment URL and `LLM_API_KEY` to the Azure key. Local servers: `http://127.0.0.1:8000/v1`.

Per-step models are in `config/models.json`. Override one step with `MODEL_CLASSIFY=openai/gpt-4o-mini` (step name uppercased).

## Layout

```
helpdesk/          runtime, client, steps, sub-agents
prompts/           one prompt file per model call
config/            gateway and per-step models
data/              graph, playbooks, policy, knowledge, webhook stubs
logs/              ~200 synthetic production traces
tests/             pytest
docs/              architecture
```

## Logs and PII

`logs/production.jsonl` is synthetic production traffic. It includes fake emails and phone numbers so a PII scrubber can be tested. Do not treat those values as real people.
