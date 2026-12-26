# Acme ITSM runtime — planned model calls

Fictional design for the Acme internal service desk. The source illustration
used the labels Code, decision model, SLM, and LLM. In this tool those map to general
classes: code, decision, small, and frontier. Any model your gateway can call
may be tested; the names below are classes, not required vendors.

Confidence below 0.6 routes a decision to a frontier model or a human.

## Tasks

### gateway-classify
- id: gateway-classify
- name: Gateway Pick one
- task_type: pick_one
- question: Is this a Service Request, Incident, Problem, or Change?
- choices: Service Request, Incident, Problem, Change
- quality_bar: 0.85
- confidence_threshold: 0.6
- fallback: frontier
- code_eligible: true
- volume: high
- latency_budget_ms: 400
- cost_sensitivity: high
- structured_output: true
- reasoning_depth: low
- description: Fuzzy request text arrives from chat. Pick the ticket type.

Examples:
- input: I need admin access to Figma
  expected: Service Request
- input: My laptop is slow
  expected: Incident
- input: The design app has been unusable since standup
  expected: Incident
- input: Please open a change window for the VPN release
  expected: Change

### policy-check
- id: policy-check
- name: Policy Yes/No
- task_type: yes_no
- question: Is this person allowed Figma admin under the access policy?
- quality_bar: 0.85
- confidence_threshold: 0.6
- fallback: frontier
- code_eligible: true
- volume: high
- structured_output: true
- reasoning_depth: low
- description: Compiled rules run as code. Plain-language or fuzzy context goes to a decision model.

Examples:
- input: {"text": "Design employee asks for Figma admin", "role": "designer", "employment": "employee"}
  expected: yes
- input: {"text": "Contractor asks for Figma admin", "role": "designer", "employment": "contractor"}
  expected: no
- input: {"text": "Manager approved Figma admin for the design lead", "role": "lead", "employment": "employee"}
  expected: yes
- input: Temporary Figma admin while the usual owner is out
  expected: yes

### playbook-rank
- id: playbook-rank
- name: Rank playbooks
- task_type: rank
- question: How well does each playbook answer the query?
- rubric: 0: No match, 1: Partly answers it, 2: Fully answers it
- quality_bar: 0.80
- fallback: frontier
- volume: high
- reasoning_depth: low
- description: Rank candidate playbooks. A score is a position on the rubric, not a confidence.

Examples:
- input: {"query": "How do I get Figma admin access?", "options": ["Figma access guide", "Figma licence FAQ", "Okta group guide"]}
  expected: {"ranking": ["Figma access guide", "Figma licence FAQ", "Okta group guide"]}
- input: {"query": "Laptop is slow on the office network", "options": ["Network latency playbook", "Figma access guide", "Disk cache playbook"]}
  expected: {"ranking": ["Network latency playbook", "Disk cache playbook", "Figma access guide"]}

### anchor-extraction
- id: anchor-extraction
- name: Extract anchors
- task_type: extraction
- question: Extract person, app, intent, and goal from the free-text request.
- fields: person, app, intent, goal
- quality_bar: 0.80
- fallback: frontier
- code_eligible: true
- volume: high
- structured_output: true
- description: Code matches known names. A small model extracts nouns, intent, and goal from free text.

Examples:
- input: Jordan Hale needs admin access to Figma
  expected: {"person": "Jordan Hale", "app": "Figma", "intent": "request_access", "goal": "obtain admin access"}
- input: Riley Chen says the laptop is slow
  expected: {"person": "Riley Chen", "app": "unknown-app", "intent": "report_incident", "goal": "restore performance"}

### handover-summary
- id: handover-summary
- name: Handover summary
- task_type: summarization
- question: Write the handover summary for the human owner.
- quality_bar: 0.70
- fallback: frontier
- volume: medium
- description: When every fitting playbook has been tried, write a short factual handover.

Examples:
- input: {"person": "Jordan Hale", "app": "Figma", "status": "unresolved", "text": "Admin grant failed; no free seat."}
  expected: {"text": "Handover for Jordan Hale: request involving Figma is unresolved. Steps tried are listed in the run record. Evidence is attached for the human owner."}
- input: {"person": "Riley Chen", "app": "laptop", "status": "unresolved", "text": "Cache clear and network reroute both failed."}
  expected: {"text": "Handover for Riley Chen: request involving laptop is unresolved. Steps tried are listed in the run record. Evidence is attached for the human owner."}

### root-cause
- id: root-cause
- name: Root cause diagnosis
- task_type: diagnosis
- question: Combine the mixed signals and name the root cause.
- quality_bar: 0.85
- fallback: human
- volume: low
- reasoning_depth: high
- description: Rare hard reasoning over app health, device health, and network latency. Mid and frontier reasoning models are the candidates; a small model is only a baseline.

Examples:
- input: {"text": "App health ok. Device CPU 20%. Network latency 180ms with packet loss on the office path."}
  expected: {"diagnosis": "Network path latency, not the laptop CPU, is the root cause."}
- input: {"text": "Device disk cache is full. App health degraded. Network latency normal."}
  expected: {"diagnosis": "Local disk cache is full; clearing the cache should restore speed."}
- input: {"text": "Figma admin grant returned success but Okta group membership is missing."}
  expected: {"diagnosis": "The Okta group membership did not apply after the grant call."}
