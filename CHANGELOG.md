# Changelog

## 0.1.0

- First tagged release of the offline and live model-selection workflow.
- Plan, audit, loop, flow, apply, and watch share one settings and scoring path.
- Sample fixtures cover a help-desk agent and a parcel-router agent.
- Live runs map decision-model ids, drop gateway models that are not listed before the spend gate, and skip code-rule candidates when no rule is registered.
- Rank scoring reads nested ranked JSON and matches playbook ids to titles.
- Spend counts only calls that reached the provider, and uses the provider usage cost when the response includes one.

## Version tag plan

- `0.1.0` is the first public tag.
- Patch tags (`0.1.1`) are bug fixes that keep the command line and config shape.
- Minor tags (`0.2.0`) may add commands or config fields and will say so here.
- Tags are created only after CI is green on `main`. This repository does not publish a tag from an unreviewed branch.
