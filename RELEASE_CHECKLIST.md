# Release checklist

Do these in order. Do not tag until every item is done.

1. Feature freeze. No new features after this list starts.
2. The recorded end-to-end replay test is green with no network.
3. The spending tests are green, including the check that a call cannot start if it would pass the budget.
4. A manual live smoke test stays under $0.20.
5. A fresh install on Mac and on Windows, following only the README, completes 3 clean runs in a row.
6. Tag `v0.1.0-alpha`.
