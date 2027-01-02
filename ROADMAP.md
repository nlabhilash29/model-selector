# Roadmap

What is planned next. These are ideas and improvements, not promises, and the order can change. Problems with what already works are tracked in [issues](https://github.com/nlabhilash29/model-selector/issues).

## Coming soon

- Find the best models for an agent from its design document
- Check your past test cases against new model releases

## Easier to use

- Say that testing is about to start, as soon as you answer question 8
- Show your budget next to the total spent
- Say more plainly, on the whole-flow check screens, what one run is, why today's models run twice and what the score column means
- A shorter summary for each step, without repeating the accuracy and time

## Faster and more accurate

- Test several models side by side, so a run takes less time
- Better cost estimates before a run
- Let you make speed a must-have, not only a preference
- Flag retired models from more model families

## Quality across connected steps

- The whole-flow check runs a function you name, over one or more repositories. Still to do: suggest the starting function for you
- Check flows that answer later, through a queue, and services that do not start with Docker Compose
- Check flows written in JavaScript and TypeScript
- Look into checking services that run on Kubernetes or in the cloud
- Help with test data for services that need a filled database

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
