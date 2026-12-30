# Support ticket bot

A three-step support bot. No catalog graph is required.

## Tasks

### classify-ticket
- id: classify-ticket
- task_type: pick_one
- choices: billing, bug, how_to
- question: Classify the ticket as billing, bug, or how-to

Examples:
- input: I have a billing question, I was charged twice on my invoice
  expected: billing
- input: I found a bug, the export button crashes the page
  expected: bug

### draft-reply
- id: draft-reply
- task_type: writing
- question: Write a short reply from the ticket and the lookup result

Examples:
- input: How do I reset my password?
  expected: {"text": "Use the reset link on the sign-in page."}
