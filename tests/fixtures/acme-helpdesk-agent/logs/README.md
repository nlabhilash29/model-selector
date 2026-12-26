# Production-style traces

`production.jsonl` holds 200 synthetic tickets from November–December 2026. Each line is one ticket. Each step records input, output, model, latency, tokens, cost, and outcome.

The traces include resolved tickets, manager-approval handovers, policy blocks, and a handful of uncatalogued vendor errors. Names, work emails, and phone numbers are fake Acme PII so a scrubber can be tested against this folder.

Regenerate with:

```bash
MOCK_LLM=1 python scripts/generate_logs.py
```
