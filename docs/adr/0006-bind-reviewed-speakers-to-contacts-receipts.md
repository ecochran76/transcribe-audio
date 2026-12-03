# ADR 0006: Bind reviewed speakers to Contacts Receipts identities

Status: Accepted

Contacts Receipts owns the canonical person record. Transcribe Audio owns the
reviewed speaker assignment for a catalog conversation. A human reviewer can
make that assignment directly. Speech Receipts can supply voice evidence for
the same review decision.

A whole-label assignment applies to an existing diarized label in one exact
transcript revision. Multiple labels in that revision can point to the same
person. Reviewers can defer mixed labels or handle the affected spans through
separate review. A new transcript revision requires review before inheriting
an assignment.

Confirmation requires an accepted, current person in the authorized Contacts
Receipts perspective. The binding retains the provider, perspective, entity
kind, native ID, and reviewed revision. A provisional, stale, or out-of-scope
reference cannot be confirmed. This preserves the exact identity reviewed
when labels or contact records change.

Corrections and clears append a decision that supersedes the previous one.
Each decision records the reviewer, reason, and prior decision. Writes require
the expected current assignment version. Replaying the same request returns
its original result.

Readback retains the original reviewed identity reference and can separately
report verified changes to the person record. If current status cannot be
verified, it is unknown. Changing the assigned identity requires a new
reviewed decision.

Existing local assignments and their history remain visible. Names and emails
can help find Contacts Receipts candidates. Linking an existing assignment to
a canonical person requires explicit review of that exact reference.

The first backend milestone serves a single operator. The API and MCP can
submit reviewed assignments on the operator's behalf through the same
assignment contract. Existing service access boundaries apply. Per-user
authentication and assignment permissions are deferred until multi-user
operation.

When a speaker has no existing canonical person, use Contacts Receipts'
deduplication and contact creation flow. A person can be eligible for
assignment before enrichment is complete, provided that Contacts Receipts
returns an accepted, current reference.

Contact creation and speaker assignment are separate operations. The caller
completes deduplication and creation in Contacts Receipts, then submits the
exact person reference to Transcribe Audio. A failed assignment leaves the
contact available for a later reviewed assignment. Biometric enrollment is a
separate Speech Receipts operation.

New named assignments use canonical Contacts Receipts references. The
legacy path can still defer labels without canonical assignment history.
Canonical labels, including those whose assignments were cleared, use the
versioned correction path.

The first milestone covers confirm, correct, clear, and readback, including
the current assignment in conversation identity review. Validate the round
trip with a disposable catalog and a Contacts Receipts fixture. Cover stale
contact and transcript revisions, competing edits, exact replay, and provider
outage. The frontend picker, export rendering, and Speech-assisted matching
are follow-on work.
