# Parcel router

A warehouse agent that chooses a carrier lane for each parcel.

### choose-lane
- id: choose-lane
- task_type: pick_one
- choices: ground, air, hold
- question: Choose the lane for this parcel

Examples:
- input: overnight documents to the downtown office
  expected: air
- input: replacement bolts for the loading dock
  expected: ground

### needs-review
- id: needs-review
- task_type: yes_no
- question: Does this parcel need a manual review?

Examples:
- input: damaged seal on a cold-chain box
  expected: yes
- input: standard carton with a printed label
  expected: no

### extract-parcel
- id: extract-parcel
- task_type: extraction
- fields: destination, weight_kg
- question: Extract the destination and weight

Examples:
- input: ship 2 kg to dock 4
  expected: {"destination": "dock 4", "weight_kg": "2"}
