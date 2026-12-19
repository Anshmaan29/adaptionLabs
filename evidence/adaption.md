# Adaption workflow evidence

## Adaptive Data

The Adaption app imported the original Kisko training CSV and detected 1,262 instruction rows. The diagnostic displayed a platform quality estimate of 7/10. This estimate is distinct from classifier accuracy. Prompt and completion were mapped explicitly. Prompt rephrasing, deduplication, metadata injection, House Special, reasoning traces and expansion were disabled to preserve the meaning of short deliberately related conversations.

Blueprint was generated from a participant-side specification for strict A/B/H/Q labels, preserving role names, order, negation and Hinglish. It distinguishes an explicit pause from an unresolved recipient and forbids inferring consent from a quoted request. The app quoted 13 included credits. The job started on 19 December 2026 and initially estimated 26 minutes.

## Visualize

The question requested counts by completion and phenomenon. In the negation slice, it asked whether the gold matched the last role mentioned, with row IDs for both outcomes. Visualize reported 64 of 128 matched the last role and 64 matched the first, and recommended varying negation order within a construction. The full test includes same-word negation pairs and reports their exact pair score separately. Specific counts below are checked from the canonical training rows.

## AutoScientist

The last authenticated dashboard showed Adaptive Data still processing and Train disabled. The local control in the measured results used PEFT on the original Kisko corpus. Its weights were produced on the Mac.

## Independent audit

Exact whole-role matching reproduced the 64/64 split in the source CSV. For example, train-0191 selects the last-mentioned role and train-0107 selects the first-mentioned role. The 12 locked negation pairs are scored separately.
