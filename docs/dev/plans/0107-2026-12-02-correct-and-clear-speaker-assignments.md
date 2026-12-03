# Correct and clear a reviewed speaker assignment

State: CLOSED
Triage: complete
Owner: Plan 0105 implementation lane
Scope: API and MCP corrections and clears
Blocked by: 0106-2026-12-02-confirm-canonical-speaker-assignment.md

## Acceptance criteria

- [x] Append corrections and clears through both transports with reason and
  predecessor, preserving historical readback during provider outages.
- [x] Enforce expected version and exact replay. Reject changed requests using
  the same idempotency key.
