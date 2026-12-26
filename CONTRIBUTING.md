# Contributing

## Setup

```bash
python3 -m pip install -e ".[dev]"
python3 -m pytest
python3 -m pytest tests/acceptance
```

Python 3.10 or newer is required.

## Changes

- Keep the core generic. Do not add product-specific step ids, field names, or sample-agent names to `src/model_selector`.
- Add or update tests for behavior changes.
- Do not commit API keys, production logs, or raw personal data.
- The tool never merges a pull request it opens.

## Pull requests

Open a pull request against `main`. Describe the behavior change and the tests you ran. A human reviews and merges.
