# Provider plugins

A provider plugin is the host for model calls. The runner never talks to a vendor SDK directly. It asks the plugin named by the candidate's `provider` field.

## Interface

```python
class ProviderPlugin:
    name: str

    def complete(self, candidate, task, case_input, prompt) -> ModelOutput: ...
    def decide(self, candidate, task, case_input) -> ModelOutput: ...
    def list_models(self) -> list[dict]: ...
    def test_connection(self) -> dict: ...
```

`list_models` and `test_connection` must not return or print credentials. `test_connection` should be a cheap call, usually the model list.

## Built-in plugins

| Plugin | Credentials | Notes |
| --- | --- | --- |
| `openai` | `OPENAI_API_KEY` | Chat completions and `/v1/models` |
| `azure` | `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY` or `AZURE_OPENAI_AD_TOKEN`, `AZURE_OPENAI_API_VERSION` | Experimental, not yet tested with a live account. Deployment name is the candidate model |
| `anthropic` | `ANTHROPIC_API_KEY` | Messages API |
| `gemini` | `GEMINI_API_KEY` or `GOOGLE_API_KEY` | Experimental, not yet tested with a live account |
| `vertex` | `GOOGLE_CLOUD_PROJECT`, `GOOGLE_ACCESS_TOKEN`, `VERTEX_LOCATION` | Vertex generateContent |
| `bedrock` | `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION` | Coming next. Not supported in this alpha |
| `openrouter` | `OPENROUTER_API_KEY` | Chat completions |
| `litellm` | `LITELLM_BASE_URL`, optional `LITELLM_API_KEY` | LiteLLM proxy, OpenAI-compatible |
| `openai-compatible` | `OPENAI_COMPAT_BASE_URL`, optional key | vLLM, Ollama, TGI, internal gateways |
| `openrouter-decisions` | `OPENROUTER_API_KEY` | `POST /api/v1/decisions` for public decision models such as Clef, Mercury Decide, and Liquid D1 |
| `groq` | `GROQ_API_KEY` | OpenAI-compatible Groq chat |

Both decision backends are normalized to the same internal result: parsed answer, probabilities, confidence, token usage.

## Configure a host

```bash
model-selector providers add local --type openai-compatible --base-url http://127.0.0.1:8000/v1 --api-key-env LOCAL_API_KEY
model-selector providers list
model-selector providers test local
```

This writes `providers.yaml`, which is gitignored. Put the secret in the environment variable named by `api_key_env`.

A test plan candidate sets `provider` to the plugin name, so one run can call OpenAI for one candidate and a local vLLM server for another. Config `provider: anthropic` does not reroute other candidates through OpenRouter. Each candidate is sent to the host named on that candidate.

`providers test` exits non-zero when the host check fails. If public names resolve to `198.18.0.0/15`, set `MODEL_SELECTOR_ALLOW_BENCHMARK_DNS=1`.

## Write a new plugin

1. Add a class with `complete`, `list_models`, and `test_connection`.
2. Read credentials with `env_key(...)`. Never log them.
3. Register it in `HOSTS` in `providers/hosts.py`, or call `register` from your own package.
4. Add a mocked HTTP test that checks the URL, auth header, and response mapping.

Watch and the catalog call `list_models` on configured plugins, then add newly listed models that match a step's class and constraints.
