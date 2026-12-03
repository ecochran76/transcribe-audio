"""Reviewed, transcript-revision-scoped speaker identity decisions."""

import json
from http import HTTPStatus

from contacts_receipts_client import ContactsLookupError


def canonical_json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def initialize(connection):
    connection.execute("""
        CREATE TABLE IF NOT EXISTS canonical_speaker_decisions (
            conversation_key TEXT NOT NULL,
            document_id TEXT NOT NULL,
            transcript_revision TEXT NOT NULL,
            speaker_label TEXT NOT NULL,
            version INTEGER NOT NULL,
            request_id TEXT PRIMARY KEY,
            intent TEXT NOT NULL,
            decision TEXT NOT NULL,
            UNIQUE (conversation_key, document_id, transcript_revision, speaker_label, version)
        )
    """)


def decisions(connection, target):
    rows = connection.execute(
        """
        SELECT decision FROM canonical_speaker_decisions
        WHERE conversation_key = ? AND document_id = ? AND transcript_revision = ?
        ORDER BY speaker_label, version
        """,
        target,
    )
    return [json.loads(row["decision"]) for row in rows]


def conversation_history(connection, conversation_key):
    rows = connection.execute(
        """
        SELECT decision FROM canonical_speaker_decisions
        WHERE conversation_key = ?
        ORDER BY document_id, transcript_revision, speaker_label, version
        """,
        (conversation_key,),
    )
    return [json.loads(row["decision"]) for row in rows]


def historical_labels(connection, conversation_key):
    rows = connection.execute(
        "SELECT DISTINCT speaker_label FROM canonical_speaker_decisions WHERE conversation_key = ?",
        (conversation_key,),
    )
    return {row["speaker_label"] for row in rows}


def replay(connection, request_id, intent):
    row = connection.execute(
        "SELECT intent, decision FROM canonical_speaker_decisions WHERE request_id = ?",
        (request_id,),
    ).fetchone()
    if row is None:
        return None
    if row["intent"] != intent:
        raise ContactsLookupError("speaker_request_id_conflict", HTTPStatus.CONFLICT)
    return json.loads(row["decision"])


def append_decision(connection, target, *, request, identity, timestamp, intent):
    label = request["speaker_label"]
    previous = connection.execute(
        """
        SELECT version, request_id FROM canonical_speaker_decisions
        WHERE conversation_key = ? AND document_id = ? AND transcript_revision = ?
          AND speaker_label = ?
        ORDER BY version DESC LIMIT 1
        """,
        (*target, label),
    ).fetchone()
    version = previous["version"] if previous else 0
    if version != request["expected_version"]:
        raise ContactsLookupError("speaker_assignment_version_conflict", HTTPStatus.CONFLICT)
    decision = {
        "conversation_key": target[0],
        "document_id": target[1],
        "transcript_revision": target[2],
        "speaker_label": label,
        "version": version + 1,
        "request_id": request["request_id"],
        "action": request.get("action", "confirm"),
        "previous_request_id": previous["request_id"] if previous else None,
        "identity": identity,
        "reason": request["reason"],
        "reviewer": "operator",
        "recorded_at": timestamp,
    }
    connection.execute(
        "INSERT INTO canonical_speaker_decisions VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (*target, label, version + 1, request["request_id"], intent, canonical_json(decision)),
    )
    return decision


def decision_request(body):
    fields = ("request_id", "document_id", "transcript_revision", "speaker_label", "reason")
    for field in fields:
        if not isinstance(body.get(field), str) or not body[field].strip():
            raise ValueError(f"Missing or invalid {field}")
    action = body.get("action", "confirm")
    if action not in ("confirm", "correct", "clear"):
        raise ValueError("Expected a confirm, correct, or clear decision")
    version = body.get("expected_version")
    if type(version) is not int or (version != 0 if action == "confirm" else version < 1):
        raise ValueError("Invalid expected_version for the requested decision")
    result = {**{field: body[field] for field in fields}, "expected_version": version}
    # Keep the original confirmation intent replayable.
    if action != "confirm":
        result["action"] = action
    identity = body.get("identity")
    if action == "clear":
        if identity is not None:
            raise ValueError("A clear decision does not take an identity reference")
        return result
    if not isinstance(identity, dict):
        raise ValueError("Missing identity reference")
    identity_fields = ("provider", "perspective", "kind", "id", "revision")
    for field in identity_fields:
        if not isinstance(identity.get(field), str) or not identity[field].strip():
            raise ValueError(f"Missing or invalid identity {field}")
    if identity["provider"] != "contacts-receipts" or identity["kind"] != "entity":
        raise ValueError("Expected a Contacts Receipts entity reference")
    result["identity"] = {field: identity[field] for field in identity_fields}
    return result
