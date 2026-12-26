# Acme service desk runtime — model-evaluated decisions

This design lists only the steps that need a model. Code steps (facts, compiled
rules, risk, install, Definition of Done) are not model-evaluated.

Decision maps to the decision class, SLM to small, LLM to frontier. Fallbacks name a real model.
Handover to a human is a separate flag.

The runtime simulation lives beside this file. Plan, suggest, and loop load the
gold-input cases from `scenarios.yaml`.

## Tasks

### request-classify
- id: request-classify
- task_type: pick_one
- choices: Service Request, Incident
- quality_bar: 0.90
- fallback: openai/gpt-4o-mini
- question: Is this a Service Request or an Incident?

Examples:
- input: I need admin access to Figma
  expected: Service Request
- input: My laptop is slow
  expected: Incident

### intent-extract
- id: intent-extract
- task_type: extraction
- fields: intent, goal
- quality_bar: 0.80
- fallback: anthropic/claude-sonnet-4.6
- question: Extract intent and goal from the free-text request.

Examples:
- input: I need admin access to Figma
  expected: {"intent": "request_access", "goal": "obtain admin access"}

### anchor-extract
- id: anchor-extract
- task_type: extraction
- fields: person, app, device, group
- quality_bar: 0.80
- fallback: anthropic/claude-sonnet-4.6
- question: Extract person, app, device, and group nouns from the free text.

Examples:
- input: Jordan Hale needs admin access to Figma
  expected: {"person": "Jordan Hale", "app": "Figma", "device": "Hale Laptop", "group": "Figma Admins"}

### anchor-object
- id: anchor-object
- task_type: pick_one
- quality_bar: 0.85
- fallback: openai/gpt-4o-mini
- question: Which context-graph object does this anchor refer to?

Examples:
- input: Jordan needs Figma admin
  expected: p-jordan-hale

### anchor-intent
- id: anchor-intent
- task_type: pick_one
- choices: request_access, request_licence, install_software, report_incident, how_to, joiner, other
- quality_bar: 0.85
- fallback: openai/gpt-4o-mini
- question: Which intent is this request?

Examples:
- input: I need admin access to Figma
  expected: request_access

### knowledge-enough
- id: knowledge-enough
- task_type: pick_one
- choices: answer_from_knowledge, run_playbook
- quality_bar: 0.85
- fallback: openai/gpt-4o-mini
- question: Can Knowledge answer this how-to or known issue, or must a playbook run?

Examples:
- input: How do I reset MFA?
  expected: answer_from_knowledge
- input: I need admin access to Figma
  expected: run_playbook

### knowledge-answer
- id: knowledge-answer
- task_type: writing
- quality_bar: 0.75
- fallback: anthropic/claude-sonnet-4.6
- question: Answer the how-to or known issue from the Knowledge article.

Examples:
- input: How do I reset MFA?
  expected: {"text": "Open Okta, choose Reset MFA, and confirm the prompt on your registered device."}

### playbook-rank
- id: playbook-rank
- task_type: rank
- quality_bar: 0.80
- fallback: openai/gpt-4o-mini
- question: Rank every playbook in the library by fit.

Examples:
- input: {"query": "I need admin access to Figma", "options": ["figma-admin-access", "figma-licence", "wifi-drops"]}
  expected: {"ranking": ["figma-admin-access", "figma-licence", "wifi-drops"]}

### playbook-action
- id: playbook-action
- task_type: pick_one
- choices: run, clarify, hand_over
- quality_bar: 0.85
- fallback: openai/gpt-4o-mini
- question: Run, clarify, or hand over?

Examples:
- input: I need admin access to Figma
  expected: run
- input: Please place a legal hold on the Finance mailbox
  expected: hand_over

### policy-fuzzy
- id: policy-fuzzy
- task_type: pick_one
- choices: allow, needs_approval, limit, block, answer
- quality_bar: 0.90
- fallback: openai/gpt-4o-mini
- question: What is the rule outcome?

Examples:
- input: Temporary Figma admin while the usual owner is out
  expected: allow
- input: Contractor asks for Figma admin
  expected: block

### rule-why
- id: rule-why
- task_type: writing
- quality_bar: 0.70
- fallback: anthropic/claude-sonnet-4.6
- question: Write the plain-language why for the rule that fired.

Examples:
- input: Design employee Figma admin
  expected: {"text": "Design employees may receive Figma admin when a seat is free."}

### access-group
- id: access-group
- task_type: pick_one
- quality_bar: 0.85
- fallback: openai/gpt-4o-mini
- question: Which group or role grants the requested access?

Examples:
- input: Figma admin for a Design employee
  expected: g-design-figma-admins

### root-cause
- id: root-cause
- task_type: diagnosis
- quality_bar: 0.85
- fallback: openai/gpt-4.1
- handover_to_human: true
- question: Combine the mixed signals and name the root cause.

Examples:
- input: {"text": "App health ok. Device CPU 20%. Network latency 180ms with packet loss."}
  expected: {"diagnosis": "Network path latency, not the laptop CPU, is the root cause."}

### error-category
- id: error-category
- task_type: pick_one
- choices: timeout, permission, not_found, conflict, quota, dependency, unknown
- quality_bar: 0.85
- fallback: openai/gpt-4o-mini
- question: Which known failure category is this messy error message?

Examples:
- input: the directory said you cannot do that right now
  expected: permission

### unknown-error
- id: unknown-error
- task_type: diagnosis
- quality_bar: 0.75
- fallback: anthropic/claude-sonnet-4.6
- question: Diagnose this unknown error.

Examples:
- input: SCIM bridge status 599 zebra
  expected: {"diagnosis": "The grant API returned an undocumented status from the SCIM bridge."}

### dod-diagnose
- id: dod-diagnose
- task_type: diagnosis
- quality_bar: 0.75
- fallback: anthropic/claude-sonnet-4.6
- question: The Definition of Done is not met. Diagnose why.

Examples:
- input: Okta group membership is missing after the grant
  expected: {"diagnosis": "The Okta group membership did not apply after the grant call."}

### playbook-rerank
- id: playbook-rerank
- task_type: rank
- quality_bar: 0.80
- fallback: openai/gpt-4o-mini
- question: Re-rank the remaining playbooks given the diagnosis.

Examples:
- input: {"query": "Figma admin", "options": ["okta-group-add", "figma-viewer-access"]}
  expected: {"ranking": ["okta-group-add", "figma-viewer-access"]}

### handover-evidence
- id: handover-evidence
- task_type: yes_no
- quality_bar: 0.85
- fallback: openai/gpt-4o-mini
- question: Is the diagnosis backed by the collected evidence?

Examples:
- input: Cache clear and network reroute both failed. Signals attached.
  expected: yes

### handover-summary
- id: handover-summary
- task_type: summarization
- quality_bar: 0.70
- fallback: anthropic/claude-sonnet-4.6
- handover_to_human: true
- question: Write the handover summary for the human owner.

Examples:
- input: {"person": "Riley Chen", "app": "laptop", "status": "unresolved", "text": "Cache clear and network reroute both failed."}
  expected: {"text": "Handover for Riley Chen: request involving laptop is unresolved. Steps tried are listed in the run record. Evidence is attached for the human owner."}
