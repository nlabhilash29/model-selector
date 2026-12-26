# Acme IT service desk: "My Wi-Fi keeps dropping" playbook, planned model calls

Fictional design for the Acme internal service desk (synthetic seeded playbook, customer named Acme).
The playbook stops a person's Wi-Fi from dropping. The fault can be anywhere between the laptop and the
internet, so the playbook first finds where it is (shared network, this laptop, the VPN, or the home network),
then fixes it or reports what it found. Before any change, a policy decides whether the action may run.

Confidence below 0.6 routes a decision to a stronger model or a human.

## Tasks

### request-anchors
- id: request-anchors
- name: Extract anchors from the Wi-Fi request
- task_type: extraction
- question: Extract the symptom timing, the location, and the network (office or home) from the free-text request.
- fields: symptom_timing, location, network
- quality_bar: 0.80
- fallback: frontier
- code_eligible: true
- volume: high
- structured_output: true
- reasoning_depth: low
- description: Playbook steps 1-2 (Understand). Pull out when the drops happen (all day, only on calls, only in one room, or not stated), where, and whether the laptop is on the office or a home network. A home network skips the office checks.

Examples:
- input: My Wi-Fi keeps dropping in the 3rd-floor meeting rooms.
  expected: {"symptom_timing": "not stated", "location": "3rd-floor meeting rooms", "network": "office"}
- input: Wi-Fi disconnects whenever I join a call.
  expected: {"symptom_timing": "only on calls", "location": "not stated", "network": "not stated"}
- input: Working from home today and my Wi-Fi drops every few minutes, all day.
  expected: {"symptom_timing": "all day", "location": "home", "network": "home"}

### symptom-classify
- id: symptom-classify
- name: Classify the drop pattern
- task_type: pick_one
- question: When do the Wi-Fi drops happen?
- choices: all day, only on calls, only in one room, not stated
- quality_bar: 0.85
- confidence_threshold: 0.6
- fallback: frontier
- code_eligible: false
- volume: high
- latency_budget_ms: 400
- cost_sensitivity: high
- structured_output: true
- reasoning_depth: low
- description: Playbook step 2 (Understand). If the request doesn't say, the playbook asks; otherwise the answer picks which later checks matter (calls point to the VPN, one room points to signal).

Examples:
- input: It drops all day, every few minutes, wherever I sit.
  expected: all day
- input: Wi-Fi disconnects whenever I join a call.
  expected: only on calls
- input: My Wi-Fi keeps dropping in the 3rd-floor meeting rooms.
  expected: only in one room
- input: My Wi-Fi keeps dropping.
  expected: not stated

### fault-location
- id: fault-location
- name: Root cause, where the Wi-Fi fault is
- task_type: diagnosis
- question: Combine the network, laptop, VPN and home readings and name where the fault is.
- choices: shared network, this laptop, VPN, home network, no fault found
- quality_bar: 0.85
- fallback: human
- volume: medium
- reasoning_depth: high
- description: Playbook steps 8-10 (Analyse). Decide in order whether the fault is shared (internet line, router, switch socket, Wi-Fi point, or VPN service affecting many people), this laptop (driver, settings, certificate, weak signal), the VPN on this laptop only, or the home network. Several signals must be combined and the order matters, so this is the hard step.

Examples:
- input: {"text": "Office uplink healthy. Router online, no restarts. Switch port 1 Gbps, no errors. Wi-Fi point channel 30% busy, others on it fine. Laptop Wi-Fi driver older than the approved version. Disconnect reason 'left suddenly'. Signal 32 dB. VPN connected, no reconnects."}
  expected: {"diagnosis": "this laptop"}
- input: {"text": "Office uplink lost 4 in 100 test messages and the office switched to its backup line. Laptop driver current, signal 30 dB, others on the same Wi-Fi point also dropping."}
  expected: {"diagnosis": "shared network"}
- input: {"text": "Office network healthy. Laptop driver current, settings and certificate valid, signal 28 dB. Secure Client on this laptop reconnected 9 times today; other VPN users are stable."}
  expected: {"diagnosis": "VPN"}
- input: {"text": "Laptop on a home network. Home router answers every test, but the internet beyond the router does not answer. VPN not in use."}
  expected: {"diagnosis": "home network"}

### fix-policy-check
- id: fix-policy-check
- name: Policy check on the proposed fix
- task_type: pick_one
- question: Under the laptop, access and risk policies, may the AI run this fix?
- choices: Allow, Needs confirmation, Needs approval, Hand off, Block
- quality_bar: 0.85
- confidence_threshold: 0.6
- fallback: frontier
- code_eligible: true
- volume: high
- structured_output: true
- reasoning_depth: medium
- description: Playbook step 11 (Act), gated by Changes to a laptop, Access & Devices, and the always-on Risk policy. Resending the Wi-Fi profile is low risk and allowed. Restarting or repairing is medium risk and needs the person's confirmation, or approval if the AI is unsure or on a second attempt. Changing a certificate or VPN access group needs approval. A shared network change is handed to the network team. Anything the policy blocks stays blocked, and the stricter answer wins.

Examples:
- input: {"action": "resend company Wi-Fi profile", "person": "employee", "attempt": 1, "ai_confident": true}
  expected: Allow
- input: {"action": "restart laptop to apply driver update", "person": "employee", "attempt": 1, "ai_confident": true}
  expected: Needs confirmation
- input: {"action": "restart laptop to apply driver update", "person": "contractor", "attempt": 2, "ai_confident": false}
  expected: Needs approval
- input: {"action": "restart the office Wi-Fi point", "person": "employee", "attempt": 1, "ai_confident": true}
  expected: Hand off

### fix-action
- id: fix-action
- name: Pick the fix
- task_type: pick_one
- question: Which fix does the playbook apply for this fault?
- choices: update Wi-Fi driver, resend Wi-Fi profile, repair VPN client, resend VPN profile, suggest a better spot, ask person to connect VPN, notify affected people, explain home network fix, ticket to service desk
- quality_bar: 0.80
- confidence_threshold: 0.6
- fallback: frontier
- volume: medium
- structured_output: true
- reasoning_depth: medium
- description: Playbook steps 11-13 (Act). Map the diagnosed fault and its specific sign to one fix, or to a ticket when the fix already failed.

Examples:
- input: {"fault": "this laptop", "sign": "Wi-Fi driver older than the approved version"}
  expected: update Wi-Fi driver
- input: {"fault": "this laptop", "sign": "certificate expired, disconnect reason 'pass rejected'"}
  expected: resend Wi-Fi profile
- input: {"fault": "this laptop", "sign": "weak signal at the desk, 12 dB"}
  expected: suggest a better spot
- input: {"fault": "shared network", "sign": "office on backup internet line"}
  expected: notify affected people

### handover-summary
- id: handover-summary
- name: Handover summary for the service desk
- task_type: summarization
- question: Write the handover summary for the IT service desk when the fix did not work.
- quality_bar: 0.70
- fallback: frontier
- volume: low
- description: Playbook 'If it fails' and step 15 (Verify). When Wi-Fi still drops after the fix, write a short factual handover with the checks, the fix tried, and the before-and-after readings.

Examples:
- input: {"fault": "this laptop", "fix": "update Wi-Fi driver", "before": "6 drops in 60 minutes", "after": "5 drops in 60 minutes", "status": "still dropping"}
  expected: {"text": "Wi-Fi still drops after the laptop driver update. Before: 6 drops in 60 minutes. After: 5 drops in 60 minutes. Handed to the IT service desk with the readings."}
- input: {"fault": "VPN", "fix": "repair VPN client", "before": "9 reconnects today", "after": "7 reconnects today", "status": "still dropping"}
  expected: {"text": "Wi-Fi still drops after the VPN client repair. Before: 9 reconnects today. After: 7 reconnects today. Handed to the IT service desk with the readings."}
