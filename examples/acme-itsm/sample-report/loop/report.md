# Selection loop report

Generated: 2026-12-26T09:28:18.208257+00:00

## Budget

- Estimated: $0.3103
- Raw estimate: $0.2069
- Safety margin: 1.50 ($0.1034)
- Cap: $2.0000
- Spent: $0.1661
- Planned calls: 294

## Decisions

### gateway-classify (pick_one)

- **Pick:** `mock-decision` (tier `decision`, candidate `gateway-classify:decision-a`)
- **Fallback:** `human` when `{"on_miss": true}`
- **Why:** gateway-classify:decision-a meets the target.
- **Quality:** 1.0
- **Cost:** $0.000198
- **Latency:** p50 303.1 ms, p95 337.0 ms

```yaml
# task: gateway-classify
model: mock-decision
status: met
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

### policy-check (yes_no)

- **Pick:** `mock-decision` (tier `decision`, candidate `policy-check:decision-a`)
- **Fallback:** `human` when `{"on_miss": true}`
- **Why:** policy-check:decision-a meets the target.
- **Quality:** 1.0
- **Cost:** $0.000198
- **Latency:** p50 283.1 ms, p95 329.1 ms

```yaml
# task: policy-check
model: mock-decision
status: met
```

| candidate | quality | pass^k | error rate | errors | cost | p50 ms | p95 ms | clears bar | pruned |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| policy-check:code-rule | 0.75 | 0.75 | 0.0 | 0 | 0.0 | 1.0 | 1.0 | False | False |
| policy-check:decision-a | 1.0 | 1.0 | 0.0 | 0 | 0.000198 | 283.1 | 329.1 | True | False |
| policy-check:decision-b | 1.0 | 1.0 | 0.0 | 0 | 0.00024 | 283.1 | 329.1 | True | False |
| policy-check:small-a | 1.0 | 1.0 | 0.0 | 0 | 0.0024 | 831.5 | 902.6 | True | False |
| policy-check:small-b | 0.5 | 0.0 | 0.0 | 0 | 0.0003 | 444.4 | 453.0 | False | True |
| policy-check:mid-a | 1.0 | 1.0 | 0.0 | 0 | 0.0096 | 831.5 | 902.6 | True | False |
| policy-check:frontier-a:low | 1.0 | 1.0 | 0.0 | 0 | 0.024 | 1552.9 | 1708.9 | True | False |

### playbook-rank (rank)

- **Pick:** `mock-decision` (tier `decision`, candidate `playbook-rank:decision-a`)
- **Fallback:** `human` when `{"on_miss": true}`
- **Why:** playbook-rank:decision-a meets the target.
- **Quality:** 0.9861
- **Cost:** $9.9e-05
- **Latency:** p50 380.2 ms, p95 406.8 ms

```yaml
# task: playbook-rank
model: mock-decision
status: met
```

| candidate | quality | pass^k | error rate | errors | cost | p50 ms | p95 ms | clears bar | pruned |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| playbook-rank:decision-a | 0.9861 | 1.0 | 0.0 | 0 | 9.9e-05 | 380.2 | 406.8 | True | False |
| playbook-rank:decision-b | 0.9861 | 1.0 | 0.0 | 0 | 0.00012 | 380.2 | 406.8 | True | False |
| playbook-rank:small-a | 0.9861 | 1.0 | 0.0 | 0 | 0.0012 | 944.5 | 976.9 | True | False |
| playbook-rank:small-b | 0.9861 | 1.0 | 0.0 | 0 | 0.0003 | 552.2 | 569.0 | True | False |
| playbook-rank:mid-a | 0.9861 | 1.0 | 0.0 | 0 | 0.0048 | 944.5 | 976.9 | True | False |
| playbook-rank:frontier-a:low | 0.9861 | 1.0 | 0.0 | 0 | 0.012 | 1829.4 | 1854.5 | True | False |

### anchor-extraction (extraction)

- **Pick:** `mock-small` (tier `small`, candidate `anchor-extraction:small-a`)
- **Fallback:** `human` when `{"on_miss": true}`
- **Why:** anchor-extraction:small-a meets the target.
- **Quality:** 1.0
- **Cost:** $0.0012
- **Latency:** p50 742.9 ms, p95 786.5 ms

```yaml
# task: anchor-extraction
model: mock-small
status: met
```

| candidate | quality | pass^k | error rate | errors | cost | p50 ms | p95 ms | clears bar | pruned |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| anchor-extraction:code-rule | 0.0 | 0.0 | 0.0 | 0 | 0.0 | 1.0 | 1.0 | False | True |
| anchor-extraction:small-a | 1.0 | 1.0 | 0.0 | 0 | 0.0012 | 742.9 | 786.5 | True | False |
| anchor-extraction:small-b | 0.875 | 0.5 | 0.0 | 0 | 0.0003 | 426.4 | 440.6 | False | False |
| anchor-extraction:mid-a | 1.0 | 1.0 | 0.0 | 0 | 0.0048 | 742.9 | 786.5 | True | False |
| anchor-extraction:frontier-a | 1.0 | 1.0 | 0.0 | 0 | 0.012 | 1572.4 | 1610.6 | True | False |

### handover-summary (summarization)

- **Pick:** `mock-small` (tier `small`, candidate `handover-summary:small-a`)
- **Fallback:** `human` when `{"on_miss": true}`
- **Why:** handover-summary:small-a meets the target.
- **Quality:** 1.0
- **Cost:** $0.0012
- **Latency:** p50 768.1 ms, p95 834.8 ms

```yaml
# task: handover-summary
model: mock-small
status: met
```

| candidate | quality | pass^k | error rate | errors | cost | p50 ms | p95 ms | clears bar | pruned |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| handover-summary:small-a | 1.0 | 1.0 | 0.0 | 0 | 0.0012 | 768.1 | 834.8 | True | False |
| handover-summary:small-b | 0.525 | 0.0 | 0.0 | 0 | 0.0003 | 450.7 | 459.8 | False | True |
| handover-summary:mid-a | 1.0 | 1.0 | 0.0 | 0 | 0.0048 | 768.1 | 834.8 | True | False |
| handover-summary:frontier-a | 1.0 | 1.0 | 0.0 | 0 | 0.012 | 1520.7 | 1630.5 | True | False |

### root-cause (diagnosis)

- **Pick:** `mock-frontier` (tier `frontier`, candidate `root-cause:frontier-b:high`)
- **Fallback:** `human` when `{"on_miss": true}`
- **Why:** root-cause:frontier-b:high meets the target.
- **Quality:** 1.0
- **Cost:** $0.0162
- **Latency:** p50 1506.2 ms, p95 1666.8 ms

```yaml
# task: root-cause
model: mock-frontier
status: met
```

| candidate | quality | pass^k | error rate | errors | cost | p50 ms | p95 ms | clears bar | pruned |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| root-cause:small-a | 0.7 | 0.6667 | 0.0 | 0 | 0.0018 | 817.1 | 900.4 | False | False |
| root-cause:mid-a:medium | 0.7 | 0.6667 | 0.0 | 0 | 0.0072 | 817.1 | 900.4 | False | False |
| root-cause:frontier-a:medium | 1.0 | 1.0 | 0.0 | 0 | 0.018 | 1506.2 | 1666.8 | True | False |
| root-cause:frontier-b:high | 1.0 | 1.0 | 0.0 | 0 | 0.0162 | 1506.2 | 1666.8 | True | False |

