# Selection loop report

Generated: 2026-12-26T09:28:34.437446+00:00

## Budget

- Estimated: $0.0667
- Raw estimate: $0.0444
- Safety margin: 1.50 ($0.0222)
- Cap: $2.0000
- Spent: $0.0310
- Planned calls: 84

## Decisions

### gateway-classify (pick_one)

- **Pick:** No model meets the target yet
- **Closest option:** `mock-decision` (quality 1.0, cost $0.000198, p95 337.0 ms)
- **Human review:** this step is flagged. The accuracy, cost, and latency targets were not relaxed.
- **Why:** No model meets the target yet. Closest option: mock-decision.
- **Quality:** 1.0
- **Cost:** $0.000198
- **Latency:** p50 303.1 ms, p95 337.0 ms

```yaml
# task: gateway-classify
model: UNSET
status: missed
```

| candidate | quality | pass^k | error rate | errors | cost | p50 ms | p95 ms | clears bar | pruned |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gateway-classify:code-rule | 0.5 | 0.0 | 0.0 | 0 | 0.0 | 1.0 | 1.0 | False | True |
| gateway-classify:decision-a | 1.0 | 1.0 | 0.0 | 0 | 0.000198 | 303.1 | 337.0 | True | False |
| gateway-classify:decision-b | 1.0 | 1.0 | 0.0 | 0 | 0.00024 | 303.1 | 337.0 | True | False |
| gateway-classify:small-a | 0.5 | 0.0 | 0.0 | 0 | 0.0012 | 772.2 | 846.1 | False | True |
| gateway-classify:small-b | 0.75 | 0.75 | 0.0 | 0 | 0.0006 | 417.1 | 472.6 | False | False |
| gateway-classify:mid-a | 0.5 | 0.0 | 0.0 | 0 | 0.0048 | 772.2 | 846.1 | False | True |
| gateway-classify:frontier-a:low | 1.0 | 1.0 | 0.0 | 0 | 0.024 | 1479.4 | 1621.0 | True | False |

