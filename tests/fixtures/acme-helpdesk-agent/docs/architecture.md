# Architecture

Acme IT Helpdesk is a single-process agent. Slack and Teams are stub webhooks: they only extract the employee message and requester id. The runtime then walks ten steps. Each step lives in its own module under `helpdesk/steps/`. Sub-agents live under `helpdesk/agents/`.

This repository is a practice codebase for evaluating model choices. A scanner such as `model-selector` can walk the tree, find every call into `helpdesk.llm.LLMClient.complete`, and recommend a model per step.

## Runtime

```mermaid
flowchart TD
    inbound[Slack or Teams stub / CLI] --> s1[1 Request: classify]
    s1 --> s2[2 Anchors: extract and match graph]
    s2 --> s3[3 Playbook: rank, knowledge, route]
    s3 -->|clarify or handover| s10[10 Hand over]
    s3 -->|knowledge article answers| s9[9 Done]
    s3 -->|run| s4[4 Facts: lookups]
    s4 --> s5[5 Policy: rules then fuzzy LLM]
    s5 -->|block or needs approval| s10
    s5 -->|yes| s6[6 Invoke sub-agents]
    s6 --> s7[7 Errors]
    s7 -->|unknown and handover| s10
    s7 --> s8[8 Install / Act]
    s8 --> s9
    s9 -->|definition of done fails| s10
    s9 -->|pass| closed[Resolved]
```

## Model client

Every model call goes through `helpdesk/llm.py`. The client is OpenAI-compatible: it POSTs to `{LLM_BASE_URL}/chat/completions` with a bearer token from the env var named in `config/models.json`. That works with OpenRouter, LiteLLM, Azure OpenAI (with the deployment URL as the base), OpenAI, or a local server.

Per-step model, temperature, and max tokens live in `config/models.json`. Prompts live in `prompts/`. `MOCK_LLM=1` swaps the HTTP call for canned JSON in `helpdesk/mock_llm.py`.

Several steps currently use a large model where a small one would likely do: classify, policy reason, and identity group pick. Those are intentional so a model-choice review has something to find.

## Model call sites

Every call goes through `Runtime.ask` → `LLMClient.complete`. Current models:

| Step | File:function | Config key | Model |
| --- | --- | --- | --- |
| 1 Request | `helpdesk/steps/request.py:classify` | `classify` | `openai/gpt-4o` |
| 2 Anchors | `helpdesk/steps/anchors.py:extract_and_match` | `extract_anchors` | `openai/gpt-4o` |
| 2 Anchors | `helpdesk/steps/anchors.py:_resolve_one` | `pick_match` | `openai/gpt-4o-mini` |
| 3 Playbook | `helpdesk/steps/playbook.py:pick_playbook` | `rank_playbooks` | `anthropic/claude-3.5-sonnet` |
| 3 Playbook | `helpdesk/steps/playbook.py:pick_playbook` | `knowledge_answer` | `openai/gpt-4o` |
| 3 Playbook | `helpdesk/steps/playbook.py:pick_playbook` | `decide_route` | `openai/gpt-4o-mini` |
| 5 Policy | `helpdesk/steps/policy.py:decide_policy` | `fuzzy_policy` | `openai/gpt-4o` |
| 5 Policy | `helpdesk/steps/policy.py:decide_policy` | `policy_reason` | `openai/gpt-4o` |
| 6 Invoke | `helpdesk/agents/identity.py:pick_group` | `pick_group` | `openai/gpt-4o` |
| 6 Invoke | `helpdesk/agents/incident.py:diagnose` | `root_cause` | `anthropic/claude-3.5-sonnet` |
| 7 Errors | `helpdesk/steps/errors.py:handle_errors` | `match_error` | `google/gemini-flash-1.5` |
| 7 Errors | `helpdesk/steps/errors.py:handle_errors` | `diagnose_error` | `openai/gpt-4o` |
| 9 Done | `helpdesk/steps/done.py:verify_done` | `explain_dod` | `anthropic/claude-3-haiku` |
| 9 Done | `helpdesk/steps/done.py:verify_done` | `rerank_playbooks` | `openai/gpt-4o` |
| 10 Hand over | `helpdesk/steps/handover.py:hand_over` | `check_evidence` | `meta-llama/llama-3.1-70b-instruct` |
| 10 Hand over | `helpdesk/steps/handover.py:hand_over` | `handover_summary` | `openai/gpt-4o` |

## Data

- `data/context_graph.json` — employees, devices, apps, seats, network sites
- `data/playbooks.json` — twelve playbooks
- `data/policy.json` — compiled rules and risk levels R0–R3
- `data/knowledge.json` — short articles
- `data/error_catalog.json` — known vendor codes

R2 needs manager approval. R3 is restricted. Compiled rules run first. The fuzzy policy model runs only when no rule matches.

## Offline and live

Default CLI runs set `MOCK_LLM=1` if the variable is unset, so a laptop with no keys can still walk the ten steps. Pass `--live` and export `LLM_API_KEY` to hit the gateway.
