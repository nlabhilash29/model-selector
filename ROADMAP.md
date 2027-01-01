# Roadmap

What is planned next. These are ideas and improvements, not promises, and the order can change. Problems with what already works are tracked in [issues](https://github.com/nlabhilash29/model-selector/issues).

## Coming soon

- Find the best models for an agent from its design document
- Check your past test cases against new model releases

## Easier to use

- Say that testing is about to start, as soon as you answer question 8
- Show your budget next to the total spent

## Faster and more accurate

- Test several models side by side, so a run takes less time
- Better cost estimates before a run
- Let you make speed a must-have, not only a preference
- Flag retired models from more model families

## Quality across connected steps

- Check that the whole flow is still as good after model changes. Today each step is tested on its own. The plan: run the connected steps with your current models and then with the new ones, compare the final results, and leave out any change that makes them worse
- Start with steps connected within one repository, then steps connected across repositories

## Pull requests

- Update the tests that fake the old call when a step moves to a decision model
- Make decision model changes in JavaScript and TypeScript code. Today this works for Python only, and those steps are left for you to change yourself
- Try JavaScript and TypeScript model changes all the way through a pull request

## More providers

- Try Azure OpenAI and Gemini with real accounts
- Try `apply --open-pr` end to end, and LiteLLM without a proxy

## Upkeep

- Upgrade the `cryptography` library once `presidio` allows it

Have an idea? [Open an issue](https://github.com/nlabhilash29/model-selector/issues/new).
