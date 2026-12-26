# Acme service desk runtime example

Production-like simulation of the Acme service desk. All names are fictional.

The old isolated-step example stays in `examples/acme-itsm`. This folder
runs the full architecture: channels, Universal Agent front door, Knowledge
branch, Work Context, playbook library, policies, risk gates, mock agents,
Definition of Done, and handover.

## Files

- `context-graph.yaml` — persons, devices, applications, groups, sites, services, accounts
- `playbooks.yaml` — 22 SR and incident playbooks, including the seeded ones
- `policies.yaml` — compiled rules and fuzzy rules
- `knowledge.yaml` — how-to and known-issue articles
- `work-context.yaml` — precedent from similar requests
- `agents.yaml` — deterministic signals, errors, and DoD checks
- `scenarios.yaml` — end-to-end scenarios with gold labels
- `calibration.yaml` — approved step classifications
- `design.md` — model-evaluated decisions for plan, suggest, and loop

## Commands

```bash
# Calibration, then plan and cost. No model calls.
model-selector runtime --example examples/acme-service-desk --offline --dry-run --allow-plugin

# Approve calibration (only changed steps are re-asked)
model-selector calibrate --example examples/acme-service-desk --approve-calibration --approver you --allow-plugin

# Offline simulation
model-selector runtime --example examples/acme-service-desk --offline --out .model-selector/runtime --allow-plugin

# Selection loop on the runtime decisions
model-selector loop examples/acme-service-desk/design.md --offline --allow-plugin \
  --config examples/acme-service-desk/model-selector.yaml \
  --out .model-selector/runtime-loop
```
