# Acme ITSM example

Fictional design and sample repo modelled on a tiered ITSM runtime.

- `design.md` — planned steps: gateway Pick one, policy Yes/No, playbook Rank, anchor extraction, handover summary, root-cause diagnosis
- `sample-repo/` — tiny Python/TS files with existing model calls
- `logs/requests.jsonl` — labelled inputs, including one email so the PII scrubber has something to redact
- `evals/gateway.promptfoo.yaml` — existing promptfoo suite to import

```bash
make demo
```

All names and systems are fictional.
