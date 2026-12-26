# Security model

`model-selector` is a local CLI and GitHub Action. It reads a repository or design doc, optionally pulls production logs, scrubs PII, sends samples to model providers, grades the answers, and writes config, patches, or a review PR. It never hosts a multi-tenant service. This document is the threat model for that design.

## Assets

| Asset | Why it matters |
| --- | --- |
| Provider and log-source API keys | A leak lets an attacker spend money or read production traces |
| Production prompts, traces, and eval cases | These often contain customer PII and internal process detail |
| Approval decisions and the spend cap | A bypass can pull logs, send data, or spend without a human |
| The target repository and generated patches | A malicious scan target must not write outside the repo or inject git/gh arguments |
| CI credentials and workflow tokens | A fork PR must not receive secrets or run untrusted code with write access |
| Dependency set | A compromised package runs with the operator's keys |

## Trust boundaries

1. **Operator environment.** Keys live in environment variables or a local `.env` that the tool does not auto-load. `providers.yaml` stores endpoint and env-var names only, mode `0600`.
2. **Scan target.** The repo, design doc, eval files, and config under audit are untrusted input.
3. **Log and trace sources.** JSONL/CSV, Langfuse, LangSmith, Helicone, OpenRouter, and OTel exports are untrusted content.
4. **Model providers.** Base URLs, redirects, and response bodies are untrusted. TLS is verified.
5. **Approvals file.** A reviewed file is trusted only when it is bound to the current plan hash and has not expired.
6. **CI.** Workflows run with least privilege. Fork PRs do not receive secrets. Action inputs are passed through the environment, not interpolated into shell.
7. **Local disk.** Pulled metadata, evals, reports, and the approval audit log are written under restricted directories (`0700`/`0600`) and expire.

## Attackers

### Malicious repository being scanned

The scanner walks the tree without following symlinks and refuses paths that resolve outside the repo. Source files larger than the size cap are skipped. Call-site prompts are scrubbed before they are written to `call-sites.json` or copied into public run artifacts.

A hostile `model-selector.yaml` in the scanned repo can change candidates, prices, and judge settings. Live cost estimates therefore use a tier floor, so a config cannot drive the pre-run estimate to zero. The hard cap is checked before each call and again on billed spend.

A `plugin.py` in the scanned repo executes code. It loads only after `--allow-plugin`, and the tool prints a warning when it does. `pipeline.yaml` does not execute code.

### Malicious log or trace content

Records are size-capped, parsed as JSON/CSV/YAML with safe loaders, and scrubbed before any disk write, network call, or log line unless the operator passes the documented `--allow-unscrubbed-pii` opt-out. Scrubbing covers emails, Indian and international phones, Aadhaar-like and PAN-like values, Luhn-valid cards, IBANs, IPs, JWTs, common API keys, and names or addresses in common fields. An optional Presidio detector can be enabled with `MODEL_SELECTOR_PRESIDIO=1` if the extra is installed.

Untrusted case text is wrapped in `UNTRUSTED` fences before it is placed in a generator or judge prompt. The tool never gives a model tools, file handles, or gate controls. Judge output is accepted only as a JSON object with a numeric score in `[0, 1]` and a boolean `pass`.

### Malicious or compromised provider response

HTTP helpers return status-only errors. Response bodies are size-capped. Redirects are followed only after the next URL passes the same SSRF checks. A provider that reports zero cost cannot bypass the cap: live calls are billed at least the conservative estimate. Raw provider payloads are not copied into reports.

### Malicious config or approvals file

YAML is loaded with `safe_load` and a size cap. There is no `eval`, `exec`, or `pickle`. An approvals file must name an approver per gate, bind `plan_sha256` to the current plan, and carry an `expires_at` no more than 24 hours ahead. A bare `true`, a changed plan, a missing hash, or an expired file is rejected. Environment variables cannot approve a gate. Non-TTY stdin cannot approve a gate.

### CI forks and pull requests

CI runs on `push` and `pull_request` with `contents: read`. Workflows do not use `pull_request_target`. Actions are pinned by commit SHA. Watch does not expose secrets to untrusted pull requests. `${{ github.event.* }}` and action inputs are not interpolated into `run:` scripts.

### Supply chain

Direct and transitive dependencies are recorded in a hash-pinned lockfile. CI installs from that lockfile, runs Bandit, `pip-audit`, a credential-shape secret scan, and Gitleaks. CodeQL analyses Python on push and pull request. The job fails when the SARIF report contains findings. Uploading those results to GitHub code scanning needs code scanning enabled on the repository. An SBOM is generated from the lockfile. Dependabot watches pip and GitHub Actions. Report vulnerabilities through `SECURITY.md`.

## Network policy

- Provider hosts must be on the allowlist: the built-in vendor hosts, a host from a configured base URL, or `MODEL_SELECTOR_ALLOWED_HOSTS`.
- Offline mode sets a process flag that refuses every later HTTP call.
- HTTPS is required. HTTP is allowed only for localhost when `MODEL_SELECTOR_ALLOW_LOCALHOST=1`.
- Private, loopback, link-local, CGNAT, multicast, reserved, and cloud-metadata addresses are refused unless `MODEL_SELECTOR_ALLOW_PRIVATE_URLS=1`.
- The benchmark range `198.18.0.0/15` is refused by default. Hosts that resolve public provider names into that range may set `MODEL_SELECTOR_ALLOW_BENCHMARK_DNS=1`. That opt-in does not allow RFC1918, loopback, or metadata addresses.
- Hostnames are resolved before connect. The peer address is checked again after connect to catch DNS rebinding.
- TLS certificate verification stays on.
- URLs must not embed credentials.

## Data at rest

- `.model-selector/` and run output directories are created `0700`; files are `0600`.
- Pulled-record storage keeps counts, not raw customer text, and `clean-data --yes-clean` deletes it.
- Retention defaults to 24 hours (`MODEL_SELECTOR_RETENTION_HOURS`).
- Temporary PR bodies are written in the restricted output directory, not world-readable `/tmp`.
- Keys are redacted from errors, headers in any diagnostic mapping, and provider exception strings.

## Residual risk

Heuristic scrubbing is not a guarantee that every identifier is removed. A determined prompt-injection payload can still influence a judge's score; the tool contains that output by strict parsing and by never executing model text. Operators who set the localhost or private-URL opt-in accept SSRF risk on their own network. Live vendor calls were not executed in the offline CI environment.
