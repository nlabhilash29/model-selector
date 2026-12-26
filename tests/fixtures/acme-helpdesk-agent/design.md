# Acme help desk

Explicit model-call steps for the practice repository.

### classify
- id: classify
- task_type: pick_one
- choices: service_request, incident, question
- question: Classify the help-desk ticket

Examples:
- input: I need Figma admin access
  expected: service_request

### extract-anchors
- id: extract-anchors
- task_type: extraction
- question: Extract the person, app, and access level

Examples:
- input: I need Figma admin access
  expected: figma
