# Canonical speaker assignment backend

State: CLOSED
Triage: complete
Scope: P09 backend and MCP
Authority: [ADR 0006](../../adr/0006-bind-reviewed-speakers-to-contacts-receipts.md)

## Current state and vision

The canonical assignment write is Level 0. Remote main includes revision-aware
Contacts Receipts lookup. The existing speaker review write stores local
contact keys. Advance VISION outcomes 3, 7, and 8 to Level 1 through API and MCP
round-trip tests that prove assignment correctness, audit lineage, and safe
handling of invalid or stale input.

## Problem Statement

An operator can identify a diarized speaker with a local contact and can look
up a canonical Contacts Receipts person separately. There is no reviewed,
revision-aware assignment that connects those operations. A caller also needs
the same durable result through both the API and MCP.

## Solution

Use one reviewed assignment contract for both entry points. Bind a diarized
label in an exact transcript revision to an accepted, current Contacts
Receipts person. Preserve reviewed decisions and expose the current assignment
in conversation identity review. Keep contact creation in Contacts Receipts.

## User Stories

1. As the operator, I want to assign a known speaker by API, so that I can identify a speaker without waiting for the picker.
2. As the operator, I want to assign a speaker through MCP, so that my assistant can carry out my reviewed decision.
3. As the operator, I want to assign a speaker in an older catalog conversation with verifiable diarization, so that I can work through existing recordings.
4. As the operator, I want to assign two split labels to one person, so that a diarization error does not create duplicate people.
5. As the operator, I want to defer a mixed label, so that I can review its spans separately.
6. As the operator, I want to create a missing person after checking for duplicates in Contacts Receipts, so that speaker review uses the canonical directory.
7. As the operator, I want to assign an accepted person before enrichment is complete, so that sparse contact details do not stall review.
8. As the operator, I want a stale or provisional person reference rejected, so that I review the exact eligible identity.
9. As the operator, I want a missing label or stale transcript revision rejected, so that the assignment cannot attach to the wrong utterances.
10. As the operator, I want to review a label again after re-transcription, so that a reused label does not inherit an identity.
11. As the operator, I want to correct or clear an assignment with a reason, so that I can fix an error and see the earlier decision.
12. As the operator, I want competing edits detected, so that separate sessions do not silently overwrite each other.
13. As an API or MCP caller, I want an exact retry to return the original result, so that a lost response does not duplicate a decision.
14. As an API or MCP caller, I want a changed request reusing an idempotency key rejected, so that each key identifies one decision.
15. As the operator, I want current assignments in conversation identity review, so that I can see the reviewed person for the selected transcript.
16. As the operator, I want historical readback during a provider outage, so that I can still inspect what I reviewed.
17. As the operator, I want later contact status reported separately, so that I can distinguish a merge or unavailable lookup from the historical decision.
18. As the operator, I want existing local assignments preserved, so that earlier review remains visible.
19. As the operator, I want to link an existing local assignment by reviewing the exact person, so that a name or email match stays a candidate until confirmed.
20. As the operator, I want old callers fenced from canonical history, so that a cleared assignment cannot be revived through the legacy route.

## Implementation Decisions

- Begin from a baseline containing the native Contacts Receipts resolver and
  reconcile it with the installed release. Confirm the MCP owner before wiring
  its adapter.
- The sole operator can submit reviewed actions through API and MCP under the
  existing service access boundary. Decisions carry operator attribution.
- A named write requires an accepted, current person reference in the authorized
  perspective. Preserve provider, perspective, kind, native ID, and reviewed
  revision. A failed assignment leaves a separately created person available.
- The assignment target binds the conversation, exact transcript revision, and
  existing diarized label. A new revision requires its own review.
- Confirm, correct, and clear append decisions with reason, predecessor,
  expected current version, and idempotency key. Current state follows the
  latest decision for that target.
- Readback keeps the reviewed reference and history. Current provider status is
  supplementary and can be unknown. Changing the identity requires review.
- Keep local assignments readable. New named writes require canonical
  references. Legacy defer remains available for labels without canonical
  history. Canonical corrections and clears use the versioned contract.

## Testing Decisions

- Exercise the public conversation API and MCP against a shared disposable
  catalog and a Contacts Receipts fixture. Assert response, readback, and
  persisted history across the two entry points.
- Follow the existing transcript API tests for revision-aware contact lookup
  and conversation identity review. Keep direct storage tests for concurrent
  commits or migration cases that the public seams cannot exercise reliably.
- Cover minimally populated accepted contacts, ineligible references, missing
  labels, transcript drift, split labels, mixed-label defer, competing edits,
  replay, provider outages, and legacy bypass attempts.
- Run applicable local regressions and a synthetic DOCX and TXT CLI smoke.
  Record commands, results, and source revision in the runbook.

## Out of Scope

Frontend picker, export rendering, biometric enrollment, voice matching,
contact enrichment, multi-user authentication, and deployment.

## Further Notes

The existing service hosts the lookup prerequisite. This spec tracks source
implementation and disposable-catalog acceptance. The roadmap and runbook
carry the planning status and validation record.

## Source acceptance

- [0106 Confirm and read back](0106-2026-12-02-confirm-canonical-speaker-assignment.md)
- [0107 Correct and clear](0107-2026-12-02-correct-and-clear-speaker-assignments.md)
- [0108 Bring legacy assignments into canonical review](0108-2026-12-02-link-legacy-speaker-assignments.md)

All three tickets are closed at Level 1. The
[execution ledger](0105-execution-ledger.json) records integration,
validation, the one code review, and the one TDD remediation pass. Source
acceptance is on the integration branch. Deployment and installed
acceptance remain outside this milestone.
