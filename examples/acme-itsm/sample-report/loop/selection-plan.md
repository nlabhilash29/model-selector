Selection plan (nothing runs until you approve it)
Max rounds: 3
Loop budget: $2.0000
Cost and latency on this screen are estimates. A candidate becomes the pick only after measured results meet the accuracy target and stay inside the cost and latency limits. Targets are never relaxed automatically.

Step gateway-classify (pick_one)
  Accuracy target: 85%
  Most it can cost per run: $0.0444
  Slowest acceptable reply: 400.0 ms
  Starting candidates:
    - mock-code (mock): The step looks like a structured rule or can be checked as one. Test code first: if it clears the bar, no model call is needed. [est. $0.0000, ~2 ms]
    - mock-decision (mock): pick_one returns a label, rank, or probability. A decision model is worth testing because it answers that shape directly and is usually the low-latency option. Confirm calibration on your cases. [est. $0.0002, ~296 ms]
    - mock-decision (mock): pick_one returns a label, rank, or probability. A decision model is worth testing because it answers that shape directly and is usually the low-latency option. Confirm calibration on your cases. [est. $0.0003, ~310 ms]
    - mock-small (mock): Two small generative models with JSON mode check whether a cheap chat model matches decision-model quality on this step at high volume. [est. $0.0029, ~700 ms]
    - mock-small-weak (mock): Two small generative models with JSON mode check whether a cheap chat model matches decision-model quality on this step at high volume. [est. $0.0007, ~420 ms]
    - mock-mid (mock): One mid model with JSON mode tests whether extra capacity buys accuracy the small models miss. [est. $0.0115, ~1000 ms]
    - mock-frontier (mock): A frontier model is a ceiling check for this classification step, not the default pick. Use it to see how much quality is left on the table; do not adopt it unless cheaper candidates miss the bar. Latency budget is tight, so this frontier run is especially a ceiling check. [est. $0.0288, ~1500 ms]

Step policy-check (yes_no)
  Accuracy target: 85%
  Most it can cost per run: $0.0444
  Slowest acceptable reply: 2000.0 ms
  Starting candidates:
    - mock-code (mock): The step looks like a structured rule or can be checked as one. Test code first: if it clears the bar, no model call is needed. [est. $0.0000, ~2 ms]
    - mock-decision (mock): yes_no returns a label, rank, or probability. A decision model is worth testing because it answers that shape directly and is usually the low-latency option. Confirm calibration on your cases. [est. $0.0002, ~296 ms]
    - mock-decision (mock): yes_no returns a label, rank, or probability. A decision model is worth testing because it answers that shape directly and is usually the low-latency option. Confirm calibration on your cases. [est. $0.0003, ~310 ms]
    - mock-small (mock): Two small generative models with JSON mode check whether a cheap chat model matches decision-model quality on this step at high volume. [est. $0.0029, ~700 ms]
    - mock-small-weak (mock): Two small generative models with JSON mode check whether a cheap chat model matches decision-model quality on this step at high volume. [est. $0.0007, ~420 ms]
    - mock-mid (mock): One mid model with JSON mode tests whether extra capacity buys accuracy the small models miss. [est. $0.0115, ~1000 ms]
    - mock-frontier (mock): A frontier model is a ceiling check for this classification step, not the default pick. Use it to see how much quality is left on the table; do not adopt it unless cheaper candidates miss the bar. [est. $0.0288, ~1500 ms]

Step playbook-rank (rank)
  Accuracy target: 80%
  Most it can cost per run: $0.0222
  Slowest acceptable reply: 2000.0 ms
  Starting candidates:
    - mock-decision (mock): rank returns a label, rank, or probability. A decision model is worth testing because it answers that shape directly and is usually the low-latency option. Confirm calibration on your cases. [est. $0.0001, ~296 ms]
    - mock-decision (mock): rank returns a label, rank, or probability. A decision model is worth testing because it answers that shape directly and is usually the low-latency option. Confirm calibration on your cases. [est. $0.0001, ~310 ms]
    - mock-small (mock): Two small generative models with JSON mode check whether a cheap chat model matches decision-model quality on this step at high volume. [est. $0.0014, ~700 ms]
    - mock-small-weak (mock): Two small generative models with JSON mode check whether a cheap chat model matches decision-model quality on this step at high volume. [est. $0.0004, ~420 ms]
    - mock-mid (mock): One mid model with JSON mode tests whether extra capacity buys accuracy the small models miss. [est. $0.0058, ~1000 ms]
    - mock-frontier (mock): A frontier model is a ceiling check for this classification step, not the default pick. Use it to see how much quality is left on the table; do not adopt it unless cheaper candidates miss the bar. [est. $0.0144, ~1500 ms]

Step anchor-extraction (extraction)
  Accuracy target: 80%
  Most it can cost per run: $0.0220
  Slowest acceptable reply: 2000.0 ms
  Starting candidates:
    - mock-code (mock): The step looks like a structured rule or can be checked as one. Test code first: if it clears the bar, no model call is needed. [est. $0.0000, ~2 ms]
    - mock-small (mock): extraction is narrow writing or extraction. Start with two small models and JSON/schema output. [est. $0.0014, ~700 ms]
    - mock-small-weak (mock): extraction is narrow writing or extraction. Start with two small models and JSON/schema output. [est. $0.0004, ~420 ms]
    - mock-mid (mock): One mid model checks whether the small models are leaving quality on the table. [est. $0.0058, ~1000 ms]
    - mock-frontier (mock): Frontier model as a ceiling check. Adopt it only if small and mid candidates miss the quality bar. [est. $0.0144, ~1500 ms]

Step handover-summary (summarization)
  Accuracy target: 80%
  Most it can cost per run: $0.0220
  Slowest acceptable reply: 2000.0 ms
  Starting candidates:
    - mock-small (mock): summarization is narrow writing or extraction. Start with two small models. [est. $0.0014, ~700 ms]
    - mock-small-weak (mock): summarization is narrow writing or extraction. Start with two small models. [est. $0.0004, ~420 ms]
    - mock-mid (mock): One mid model checks whether the small models are leaving quality on the table. [est. $0.0058, ~1000 ms]
    - mock-frontier (mock): Frontier model as a ceiling check. Adopt it only if small and mid candidates miss the quality bar. [est. $0.0144, ~1500 ms]

Step root-cause (diagnosis)
  Accuracy target: 85%
  Most it can cost per run: $0.0518
  Slowest acceptable reply: 2000.0 ms
  Starting candidates:
    - mock-small (mock): A small model is a cheap baseline. Hard mixed-signal reasoning often misses the bar here; that result is useful. [est. $0.0022, ~700 ms]
    - mock-mid (mock): Mid reasoning model with effort=medium: first serious candidate for root-cause or multi-signal diagnosis. [est. $0.0086, ~1000 ms]
    - mock-frontier (mock): Frontier reasoning models with effort medium and high. This step needs depth more than raw speed; measure whether the extra effort clears the bar. [est. $0.0216, ~1500 ms]
    - mock-frontier (mock): Frontier reasoning models with effort medium and high. This step needs depth more than raw speed; measure whether the extra effort clears the bar. [est. $0.0194, ~1450 ms]

Edit selection-plan.yaml to change targets, limits, candidates, max rounds, or the loop budget.
