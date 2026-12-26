Selection plan (nothing runs until you approve it)
Max rounds: 3
Loop budget: $2.0000
Cost and latency on this screen are estimates. A candidate becomes the pick only after measured results meet the accuracy target and stay inside the cost and latency limits. Targets are never relaxed automatically.

Step gateway-classify (pick_one)
  Accuracy target: 85%
  Most it can cost per run: $0.0444
  Slowest acceptable reply: 1 ms
  Starting candidates:
    - mock-code (mock): The step looks like a structured rule or can be checked as one. Test code first: if it clears the bar, no model call is needed. [est. $0.0000, ~2 ms]
    - mock-decision (mock): pick_one returns a label, rank, or probability. A decision model is worth testing because it answers that shape directly and is usually the low-latency option. Confirm calibration on your cases. [est. $0.0002, ~296 ms]
    - mock-decision (mock): pick_one returns a label, rank, or probability. A decision model is worth testing because it answers that shape directly and is usually the low-latency option. Confirm calibration on your cases. [est. $0.0003, ~310 ms]
    - mock-small (mock): Two small generative models with JSON mode check whether a cheap chat model matches decision-model quality on this step at high volume. [est. $0.0029, ~700 ms]
    - mock-small-weak (mock): Two small generative models with JSON mode check whether a cheap chat model matches decision-model quality on this step at high volume. [est. $0.0007, ~420 ms]
    - mock-mid (mock): One mid model with JSON mode tests whether extra capacity buys accuracy the small models miss. [est. $0.0115, ~1000 ms]
    - mock-frontier (mock): A frontier model is a ceiling check for this classification step, not the default pick. Use it to see how much quality is left on the table; do not adopt it unless cheaper candidates miss the bar. Latency budget is tight, so this frontier run is especially a ceiling check. [est. $0.0288, ~1500 ms]

Edit selection-plan.yaml to change targets, limits, candidates, max rounds, or the loop budget.
