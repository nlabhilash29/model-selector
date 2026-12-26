.PHONY: install test demo demo-plan demo-audit demo-loop demo-runtime

install:
	python3 -m pip install --require-hashes -r requirements.lock
	python3 -m pip install -e . --no-deps --no-build-isolation

test:
	python3 -m pytest

demo: install demo-plan demo-audit demo-loop demo-runtime
	@echo "Offline demo finished. Reports:"
	@echo "  examples/acme-itsm/sample-report/plan/report.md"
	@echo "  examples/acme-itsm/sample-report/audit/report.md"
	@echo "  examples/acme-itsm/sample-report/loop/report.md"
	@echo "  /tmp is not used; runtime dry-run prints to the terminal"

demo-runtime:
	model-selector runtime --example examples/support-ticket-bot --offline --dry-run --out .model-selector/runtime-dry

demo-plan:
	model-selector plan examples/acme-itsm/design.md \
		--offline \
		--config examples/acme-itsm/model-selector.yaml \
		--evals examples/acme-itsm/evals \
		--out examples/acme-itsm/sample-report/plan

demo-audit:
	model-selector audit examples/acme-itsm/sample-repo \
		--offline \
		--config examples/acme-itsm/model-selector.yaml \
		--logs examples/acme-itsm/logs/requests.jsonl \
		--approve-logs --approver demo \
		--evals examples/acme-itsm/evals \
		--out examples/acme-itsm/sample-report/audit

demo-loop:
	model-selector loop examples/acme-itsm/design.md \
		--offline \
		--config examples/acme-itsm/model-selector.yaml \
		--evals examples/acme-itsm/evals \
		--approve-plan \
		--out examples/acme-itsm/sample-report/loop
