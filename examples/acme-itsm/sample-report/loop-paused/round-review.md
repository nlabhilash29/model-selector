# Round 1 review

The loop is paused. Nothing else runs until you edit next-round.yaml and approve the next round.

## gateway-classify

- Result: No model meets the target yet
- Closest option: mock-decision
- Likely cause: model
- Analysis: At least one candidate reached the accuracy target, but every accurate candidate missed the cost or latency limit. Try a cheaper or faster model. The limit is not relaxed automatically.
- Suggested next candidates:
  - mock-code: The step looks like a structured rule or can be checked as one. Test code first: if it clears the bar, no model call is needed. (est. cost 0.0, est. latency 2 ms)
  - mock-decision: pick_one returns a label, rank, or probability. A decision model is worth testing because it answers that shape directly and is usually the low-latency option. Confirm calibration on your cases. (est. cost 1.65e-05, est. latency 296 ms)
  - mock-decision: pick_one returns a label, rank, or probability. A decision model is worth testing because it answers that shape directly and is usually the low-latency option. Confirm calibration on your cases. (est. cost 2e-05, est. latency 310 ms)

