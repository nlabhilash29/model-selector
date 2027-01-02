# Changelog

## 0.1.4

- A whole-flow check before the pull request: your agent is run with today's models and with new ones, the final answers are judged, and only a mix that does as well is offered. With up to 3 steps to change, every combination is tried.
- It runs a Python function, or services started with Docker Compose, with optional extra request fields and a login header.
- The plan, a list that fills in as it runs, and a result with accuracy, cost and median time before and after.
- Question 6 is shown again on a later run, so the list can still be checked.
- Each step's result shows accuracy and median time, and a refused request says why.
- `--version` now matches the release.

## 0.1.1 to 0.1.3

- Every model is now tested with the request your code sends: its system and user messages, JSON reply, temperature, reply limit and stop text. An empty or unreadable reply counts as wrong, and a model that refuses one of your settings is not recommended.
- A change to a call that asks for JSON is tried several times, and left out if the new model returns an empty or unreadable result.
- The report's Why column says why a model was picked or kept, following your order of preference. Speed is shown as a plain number.
- An audit of several repos now opens one pull request in each repo that has changes, and keeps files and functions with the same name in different repos apart.
- New report page: the recommendation first, then each step's models and test cases.
- Each setup question and section is separated, options read "Type ... to ...", and a ranking order can be typed.
- One screen shows which services are connected and lets you add others.
- The default speed target is 200 ms, preferred.
- Every wait shows a running line; each model shows how many answers it has given. A model that does not answer twice in a row is dropped.
- Your current model is tested alongside the others.
- The pull request screen shows each change, lets you leave steps out, and ends with a link.
- A step that a decision model does best can now go in the pull request, for yes/no and pick-one steps in Python code that uses OpenAI's or Anthropic's library. The pull request adds a small file, `ask_decision.py`, that sends the question.
- The report counts only the changes a pull request can hold, and lists the ones you need to make yourself.
- If the model your code uses needs a key that is not connected, the Models screen asks for that key first. A retired model is compared through its newer version.
- `model-selector --version`; version 0.1.1.
- Rules defined elsewhere in the code, and JavaScript backtick prompts, are now read into each step's prompt.
- A mistyped answer asks again instead of ending the run. Another round of models works offline and updates the saved decisions.
- A pull request now changes where each request is sent as well as the model name, and tries each change with one small request first. A step that fails or cannot be changed safely is left out with the reason.
- Full names and phone numbers in test cases you edit by hand are removed before they are sent, on every service.
- Written test cases no longer mix invented names with "[NAME]".
- Planning from a design file with real models now tests the steps as you wrote them, not the planning model's rewrite.
- Fixed before release, from a second review: a full name after an ordinary word ("Hi Priya Sharma") is removed again; saved scores are not reused when the test cases change; reordered phrases are not counted as equal; timed-out and direct Anthropic calls count against the budget.
- Asking for more test cases shows the cost and waits for your yes before anything is written, then writes up to the number you asked for.
- `loop` also needs at least 3 test cases to recommend a model. A step that is short of cases asks for cases, not for other models.
- A model whose calls failed is tested again on the next run, instead of keeping the failed result.
- Planning from a design file keeps your examples and allowed answers ("choices").
- Written test cases no longer expect an email or phone number that is removed before the model sees it.
- Answers are marked by a small model by default, and the suggested model for reading your code leaves nearly all of the budget for testing.
- A tested DeepSeek model that returns an empty answer is retried with thinking switched off, and the report records that setting.
- A provider call that trickles on is stopped after twice the timeout, instead of holding the run for many minutes.
- Real runs are no longer padded with copies of the same test case. The planning model writes 5 different cases per step, and your own cases are tested as they are.
- Direct Anthropic: models that reject "temperature" no longer fail, and your chosen judge is no longer swapped for another model.
- The privacy filter no longer takes headings and product names ("Next Step", "Google Analytics") for people. The "[NAME]" it put in their place lowered scores and changed test inputs.
- The judge is priced at its listed price, so estimates are far closer, and a likely cost is shown beside the maximum.
- No model is recommended from fewer than 3 test cases. A plan that fits the budget drops models before going below 3.
- Extracted text worded differently from the expected answer is checked for meaning by the judge. Names, ids and numbers must still match.
- Written test cases no longer have product names such as "Active Directory" replaced with made-up people's names.
- Planning replies are no longer cut off by a model's hidden thinking: it is turned off for DeepSeek, including when it judges answers, and on any retry. A judge failure is no longer reported as the tested model's error.
- A step with a high score but changing answers is shown as "answers varied", not "No model met the target".
- Over budget, the first option now also drops to the cheapest models when that is what it takes to fit.
- The check on written test cases now runs; before, the spend guard always blocked it. The tool says if it cannot run.
- Extracted fields that differ only in word order, underscores or a possessive ("request_access", "access request") count as the same.
- A result scored on fewer than 3 test cases is marked as an early result.
- At the estimate screen a mistyped key asks again instead of ending the run, and the screen says what budget a small run needs.
- Estimates for long answers no longer assume every reply fills the model's limit.
- A run that reaches the budget lists the steps and models it did not test, in the terminal and the report.
- Before a planning call that does not fit, an interactive run offers a bigger budget.
- The suggested reading model is one the budget can pay for.
- Running again offers your previous answers.
- Speed is a preference by default, not a requirement.
- Free-text steps are estimated at their reply limit, so estimates are no longer far too low.
- The estimate screen can drop to the two cheapest models per step.
- Model answers are shown on one line in reports, so they cannot break the layout.
- Steps with no test cases are marked "Not tested", not reported as a model failure.
- The missing-budget error says how to answer the questions instead.
- Results use the same model names as the plan.

## 0.1.0

- First tagged release of the offline and live model-selection workflow.
- Plan, audit, loop, flow, apply, and watch share one settings and scoring path.
- Sample fixtures cover a help-desk agent and a parcel-router agent.
- Live runs map decision-model ids, drop gateway models that are not listed before the spend gate, and skip code-rule candidates when no rule is registered.
- Rank scoring reads nested ranked JSON and matches playbook ids to titles.
- Spend counts only calls that reached the provider, and uses the provider usage cost when the response includes one.
- An empty answer is retried once with more output room and light reasoning. Empty answers now count toward the error limit.
- Reports say why calls failed.
- The over-budget screen offers one key, 'y', to run with fewer cases.
- Model names drop release dates.
- The default estimate safety margin is 1.2 (was 1.5). Set `estimate_safety_margin` to change it.
- Model-list lookups are limited to known providers and your configured gateways.
- Pick-one and yes/no steps no longer use JSON mode unless the prompt asks for JSON.
- `apply` points a bare `OpenAI()` client at OpenRouter when every call in the file moves there, and warns otherwise.
- The summary table shows the tested pick for a step that also looks like a fixed rule.
- `plan`, `run` and `loop` write `answers.json`.
- `audit` says when it writes a draft `pipeline.yaml` into the repository.
- Cost estimates use OpenRouter's listed price when known, not a per-tier minimum.
- A pick-one step with no label list takes its labels from the test cases.
- `watch` stops with an error when there are no saved test cases.
- `loop` asks for design-send approval before it requests model suggestions.
- `loop` sends suggested models through a gateway you have a key for.
- `watch` re-tests the models in the decisions file when the config lists none.
- `loop` writes `model-decisions.yaml`, so `watch` and `apply` can use its results.
- `--cases-per-step` applies to every command, not only `audit`.
- A live run with no key for the chosen provider stops, even when another provider's key is set.
- `answers.json` is readable only by its owner.
- A connection the server closes early no longer fails the request.
- CI runs the tests in parallel.
- `flow` uses the steps, labels and examples written in the design document.
- `loop` ignores a drafted `pipeline.yaml` that has no test cases and misses a step written in the design.
- Folder paths are no longer shown as `[PHONE]`, and GPT-4o names are spelled one way.
- Live calls work through `HTTPS_PROXY`.
- Anthropic works on its own key: Claude models from the catalog are offered and tested, and `loop` skips models you have no key for.
- With a LiteLLM proxy, model names are checked against the proxy's list.
- The report flags test cases where every model disagrees with the expected answer.
- Anthropic's own model names are no longer priced at the highest tier in estimates.
- The README is rewritten in plain English; details moved to `docs/reference.md`.
- A retried empty answer now counts both calls in its time, and the recommended settings keep the output limit the retry needed.

## Version tag plan

- `0.1.0` is the first public tag.
- Patch tags (`0.1.1`) are bug fixes that keep the command line and config shape.
- Minor tags (`0.2.0`) may add commands or config fields and will say so here.
- Tags are created only after CI is green on `main`. This repository does not publish a tag from an unreviewed branch.
