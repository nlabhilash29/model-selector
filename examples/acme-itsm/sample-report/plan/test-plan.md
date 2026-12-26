# Suggested test plan

Catalog cost and latency are priors to be tested, not measurements. Re-run evals before treating a suggestion as a decision.

Catalog version: 1 (updated offline-mock)

Edit `test-plan.yaml` to add or remove models, then run `model-selector run --test-plan test-plan.yaml --evals <dir>`.

## gateway-classify (pick_one)

Constraints: `{'volume': 'high', 'latency_budget_ms': 400.0, 'cost_sensitivity': 'high', 'structured_output': True, 'reasoning_depth': 'low', 'quality_bar': 0.85}`

### gateway-classify:code-rule — baseline

- Model: `mock-code` · class `code` · provider `mock`
- Config: output `text`, reasoning effort `None`
- Why: The step looks like a structured rule or can be checked as one. Test code first: if it clears the bar, no model call is needed.
- Priors (not measured): latency 2 ms, cost/request 0.0, tokens in/out per MTok None/None [prior-not-measured, source catalog-prior]

### gateway-classify:decision-a — primary

- Model: `mock-decision` · class `decision` · provider `mock`
- Config: output `json`, reasoning effort `None`
- Why: pick_one returns a label, rank, or probability. A decision model is worth testing because it answers that shape directly and is usually the low-latency option. Confirm calibration on your cases.
- Priors (not measured): latency 296 ms, cost/request 1.65e-05, tokens in/out per MTok None/None [prior-not-measured, source catalog-prior]

### gateway-classify:decision-b — primary

- Model: `mock-decision` · class `decision` · provider `mock`
- Config: output `json`, reasoning effort `None`
- Why: pick_one returns a label, rank, or probability. A decision model is worth testing because it answers that shape directly and is usually the low-latency option. Confirm calibration on your cases.
- Priors (not measured): latency 310 ms, cost/request 2e-05, tokens in/out per MTok None/None [prior-not-measured, source catalog-prior]

### gateway-classify:small-a — primary

- Model: `mock-small` · class `small` · provider `mock`
- Config: output `json`, reasoning effort `None`
- Why: Two small generative models with JSON mode check whether a cheap chat model matches decision-model quality on this step at high volume.
- Priors (not measured): latency 700 ms, cost/request 0.0002, tokens in/out per MTok None/None [prior-not-measured, source catalog-prior]

### gateway-classify:small-b — primary

- Model: `mock-small-weak` · class `small` · provider `mock`
- Config: output `json`, reasoning effort `None`
- Why: Two small generative models with JSON mode check whether a cheap chat model matches decision-model quality on this step at high volume.
- Priors (not measured): latency 420 ms, cost/request 5e-05, tokens in/out per MTok None/None [prior-not-measured, source catalog-prior]

### gateway-classify:mid-a — challenger

- Model: `mock-mid` · class `mid` · provider `mock`
- Config: output `json`, reasoning effort `None`
- Why: One mid model with JSON mode tests whether extra capacity buys accuracy the small models miss.
- Priors (not measured): latency 1000 ms, cost/request 0.0008, tokens in/out per MTok None/None [prior-not-measured, source catalog-prior]

### gateway-classify:frontier-a:low — ceiling

- Model: `mock-frontier` · class `frontier` · provider `mock`
- Config: output `text`, reasoning effort `low`
- Why: A frontier model is a ceiling check for this classification step, not the default pick. Use it to see how much quality is left on the table; do not adopt it unless cheaper candidates miss the bar. Latency budget is tight, so this frontier run is especially a ceiling check.
- Priors (not measured): latency 1500 ms, cost/request 0.002, tokens in/out per MTok None/None [prior-not-measured, source catalog-prior]

## policy-check (yes_no)

Constraints: `{'volume': 'high', 'latency_budget_ms': None, 'cost_sensitivity': 'medium', 'structured_output': True, 'reasoning_depth': 'low', 'quality_bar': 0.85}`

### policy-check:code-rule — baseline

- Model: `mock-code` · class `code` · provider `mock`
- Config: output `text`, reasoning effort `None`
- Why: The step looks like a structured rule or can be checked as one. Test code first: if it clears the bar, no model call is needed.
- Priors (not measured): latency 2 ms, cost/request 0.0, tokens in/out per MTok None/None [prior-not-measured, source catalog-prior]

### policy-check:decision-a — primary

- Model: `mock-decision` · class `decision` · provider `mock`
- Config: output `json`, reasoning effort `None`
- Why: yes_no returns a label, rank, or probability. A decision model is worth testing because it answers that shape directly and is usually the low-latency option. Confirm calibration on your cases.
- Priors (not measured): latency 296 ms, cost/request 1.65e-05, tokens in/out per MTok None/None [prior-not-measured, source catalog-prior]

### policy-check:decision-b — primary

- Model: `mock-decision` · class `decision` · provider `mock`
- Config: output `json`, reasoning effort `None`
- Why: yes_no returns a label, rank, or probability. A decision model is worth testing because it answers that shape directly and is usually the low-latency option. Confirm calibration on your cases.
- Priors (not measured): latency 310 ms, cost/request 2e-05, tokens in/out per MTok None/None [prior-not-measured, source catalog-prior]

### policy-check:small-a — primary

- Model: `mock-small` · class `small` · provider `mock`
- Config: output `json`, reasoning effort `None`
- Why: Two small generative models with JSON mode check whether a cheap chat model matches decision-model quality on this step at high volume.
- Priors (not measured): latency 700 ms, cost/request 0.0002, tokens in/out per MTok None/None [prior-not-measured, source catalog-prior]

### policy-check:small-b — primary

- Model: `mock-small-weak` · class `small` · provider `mock`
- Config: output `json`, reasoning effort `None`
- Why: Two small generative models with JSON mode check whether a cheap chat model matches decision-model quality on this step at high volume.
- Priors (not measured): latency 420 ms, cost/request 5e-05, tokens in/out per MTok None/None [prior-not-measured, source catalog-prior]

### policy-check:mid-a — challenger

- Model: `mock-mid` · class `mid` · provider `mock`
- Config: output `json`, reasoning effort `None`
- Why: One mid model with JSON mode tests whether extra capacity buys accuracy the small models miss.
- Priors (not measured): latency 1000 ms, cost/request 0.0008, tokens in/out per MTok None/None [prior-not-measured, source catalog-prior]

### policy-check:frontier-a:low — ceiling

- Model: `mock-frontier` · class `frontier` · provider `mock`
- Config: output `text`, reasoning effort `low`
- Why: A frontier model is a ceiling check for this classification step, not the default pick. Use it to see how much quality is left on the table; do not adopt it unless cheaper candidates miss the bar.
- Priors (not measured): latency 1500 ms, cost/request 0.002, tokens in/out per MTok None/None [prior-not-measured, source catalog-prior]

## playbook-rank (rank)

Constraints: `{'volume': 'high', 'latency_budget_ms': None, 'cost_sensitivity': 'medium', 'structured_output': True, 'reasoning_depth': 'low', 'quality_bar': 0.8}`

### playbook-rank:decision-a — primary

- Model: `mock-decision` · class `decision` · provider `mock`
- Config: output `json`, reasoning effort `None`
- Why: rank returns a label, rank, or probability. A decision model is worth testing because it answers that shape directly and is usually the low-latency option. Confirm calibration on your cases.
- Priors (not measured): latency 296 ms, cost/request 1.65e-05, tokens in/out per MTok None/None [prior-not-measured, source catalog-prior]

### playbook-rank:decision-b — primary

- Model: `mock-decision` · class `decision` · provider `mock`
- Config: output `json`, reasoning effort `None`
- Why: rank returns a label, rank, or probability. A decision model is worth testing because it answers that shape directly and is usually the low-latency option. Confirm calibration on your cases.
- Priors (not measured): latency 310 ms, cost/request 2e-05, tokens in/out per MTok None/None [prior-not-measured, source catalog-prior]

### playbook-rank:small-a — primary

- Model: `mock-small` · class `small` · provider `mock`
- Config: output `json`, reasoning effort `None`
- Why: Two small generative models with JSON mode check whether a cheap chat model matches decision-model quality on this step at high volume.
- Priors (not measured): latency 700 ms, cost/request 0.0002, tokens in/out per MTok None/None [prior-not-measured, source catalog-prior]

### playbook-rank:small-b — primary

- Model: `mock-small-weak` · class `small` · provider `mock`
- Config: output `json`, reasoning effort `None`
- Why: Two small generative models with JSON mode check whether a cheap chat model matches decision-model quality on this step at high volume.
- Priors (not measured): latency 420 ms, cost/request 5e-05, tokens in/out per MTok None/None [prior-not-measured, source catalog-prior]

### playbook-rank:mid-a — challenger

- Model: `mock-mid` · class `mid` · provider `mock`
- Config: output `json`, reasoning effort `None`
- Why: One mid model with JSON mode tests whether extra capacity buys accuracy the small models miss.
- Priors (not measured): latency 1000 ms, cost/request 0.0008, tokens in/out per MTok None/None [prior-not-measured, source catalog-prior]

### playbook-rank:frontier-a:low — ceiling

- Model: `mock-frontier` · class `frontier` · provider `mock`
- Config: output `text`, reasoning effort `low`
- Why: A frontier model is a ceiling check for this classification step, not the default pick. Use it to see how much quality is left on the table; do not adopt it unless cheaper candidates miss the bar.
- Priors (not measured): latency 1500 ms, cost/request 0.002, tokens in/out per MTok None/None [prior-not-measured, source catalog-prior]

## anchor-extraction (extraction)

Constraints: `{'volume': 'high', 'latency_budget_ms': None, 'cost_sensitivity': 'medium', 'structured_output': True, 'reasoning_depth': 'medium', 'quality_bar': 0.8}`

### anchor-extraction:code-rule — baseline

- Model: `mock-code` · class `code` · provider `mock`
- Config: output `text`, reasoning effort `None`
- Why: The step looks like a structured rule or can be checked as one. Test code first: if it clears the bar, no model call is needed.
- Priors (not measured): latency 2 ms, cost/request 0.0, tokens in/out per MTok None/None [prior-not-measured, source catalog-prior]

### anchor-extraction:small-a — primary

- Model: `mock-small` · class `small` · provider `mock`
- Config: output `json`, reasoning effort `None`
- Why: extraction is narrow writing or extraction. Start with two small models and JSON/schema output.
- Priors (not measured): latency 700 ms, cost/request 0.0002, tokens in/out per MTok None/None [prior-not-measured, source catalog-prior]

### anchor-extraction:small-b — primary

- Model: `mock-small-weak` · class `small` · provider `mock`
- Config: output `json`, reasoning effort `None`
- Why: extraction is narrow writing or extraction. Start with two small models and JSON/schema output.
- Priors (not measured): latency 420 ms, cost/request 5e-05, tokens in/out per MTok None/None [prior-not-measured, source catalog-prior]

### anchor-extraction:mid-a — challenger

- Model: `mock-mid` · class `mid` · provider `mock`
- Config: output `json`, reasoning effort `None`
- Why: One mid model checks whether the small models are leaving quality on the table.
- Priors (not measured): latency 1000 ms, cost/request 0.0008, tokens in/out per MTok None/None [prior-not-measured, source catalog-prior]

### anchor-extraction:frontier-a — ceiling

- Model: `mock-frontier` · class `frontier` · provider `mock`
- Config: output `text`, reasoning effort `None`
- Why: Frontier model as a ceiling check. Adopt it only if small and mid candidates miss the quality bar.
- Priors (not measured): latency 1500 ms, cost/request 0.002, tokens in/out per MTok None/None [prior-not-measured, source catalog-prior]

## handover-summary (summarization)

Constraints: `{'volume': 'medium', 'latency_budget_ms': None, 'cost_sensitivity': 'medium', 'structured_output': False, 'reasoning_depth': 'medium', 'quality_bar': 0.7}`

### handover-summary:small-a — primary

- Model: `mock-small` · class `small` · provider `mock`
- Config: output `text`, reasoning effort `None`
- Why: summarization is narrow writing or extraction. Start with two small models.
- Priors (not measured): latency 700 ms, cost/request 0.0002, tokens in/out per MTok None/None [prior-not-measured, source catalog-prior]

### handover-summary:small-b — primary

- Model: `mock-small-weak` · class `small` · provider `mock`
- Config: output `text`, reasoning effort `None`
- Why: summarization is narrow writing or extraction. Start with two small models.
- Priors (not measured): latency 420 ms, cost/request 5e-05, tokens in/out per MTok None/None [prior-not-measured, source catalog-prior]

### handover-summary:mid-a — challenger

- Model: `mock-mid` · class `mid` · provider `mock`
- Config: output `text`, reasoning effort `None`
- Why: One mid model checks whether the small models are leaving quality on the table.
- Priors (not measured): latency 1000 ms, cost/request 0.0008, tokens in/out per MTok None/None [prior-not-measured, source catalog-prior]

### handover-summary:frontier-a — ceiling

- Model: `mock-frontier` · class `frontier` · provider `mock`
- Config: output `text`, reasoning effort `None`
- Why: Frontier model as a ceiling check. Adopt it only if small and mid candidates miss the quality bar.
- Priors (not measured): latency 1500 ms, cost/request 0.002, tokens in/out per MTok None/None [prior-not-measured, source catalog-prior]

## root-cause (diagnosis)

Constraints: `{'volume': 'low', 'latency_budget_ms': None, 'cost_sensitivity': 'medium', 'structured_output': False, 'reasoning_depth': 'high', 'quality_bar': 0.85}`

### root-cause:small-a — baseline

- Model: `mock-small` · class `small` · provider `mock`
- Config: output `text`, reasoning effort `None`
- Why: A small model is a cheap baseline. Hard mixed-signal reasoning often misses the bar here; that result is useful.
- Priors (not measured): latency 700 ms, cost/request 0.0002, tokens in/out per MTok None/None [prior-not-measured, source catalog-prior]

### root-cause:mid-a:medium — primary

- Model: `mock-mid` · class `mid` · provider `mock`
- Config: output `text`, reasoning effort `medium`
- Why: Mid reasoning model with effort=medium: first serious candidate for root-cause or multi-signal diagnosis.
- Priors (not measured): latency 1000 ms, cost/request 0.0008, tokens in/out per MTok None/None [prior-not-measured, source catalog-prior]

### root-cause:frontier-a:medium — primary

- Model: `mock-frontier` · class `frontier` · provider `mock`
- Config: output `text`, reasoning effort `medium`
- Why: Frontier reasoning models with effort medium and high. This step needs depth more than raw speed; measure whether the extra effort clears the bar.
- Priors (not measured): latency 1500 ms, cost/request 0.002, tokens in/out per MTok None/None [prior-not-measured, source catalog-prior]

### root-cause:frontier-b:high — primary

- Model: `mock-frontier` · class `frontier` · provider `mock`
- Config: output `text`, reasoning effort `high`
- Why: Frontier reasoning models with effort medium and high. This step needs depth more than raw speed; measure whether the extra effort clears the bar.
- Priors (not measured): latency 1450 ms, cost/request 0.0018, tokens in/out per MTok None/None [prior-not-measured, source catalog-prior]

