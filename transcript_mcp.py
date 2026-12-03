"""Local stdio adapter for the Transcribe Audio conversation API."""

import argparse
import json
import os
from typing import Any
from urllib.error import HTTPError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from mcp.server.fastmcp import FastMCP


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        return None


def create_server(api_origin, token):
    origin = urlsplit(api_origin)
    if (
        origin.scheme != "http"
        or origin.hostname not in {"localhost", "127.0.0.1", "::1"}
        or origin.username is not None
        or origin.path not in {"", "/"}
        or origin.query
        or origin.fragment
    ):
        raise ValueError("Expected a loopback HTTP API origin")
    server = FastMCP("transcribe-audio")
    opener = build_opener(ProxyHandler({}), NoRedirect())

    def call(document_id, resource, body=None, *, query=None):
        path = f"/api/conversations/{quote(document_id, safe='')}/{resource}"
        if query:
            path += "?" + urlencode(query)
        request = Request(api_origin.rstrip("/") + path)
        if body is not None or query:
            request.add_header("Authorization", f"Bearer {token}")
        if body is not None:
            request.data = json.dumps(body).encode("utf-8")
            request.add_header("Content-Type", "application/json")
        try:
            with opener.open(request, timeout=15) as response:
                return json.load(response)
        except HTTPError as exc:
            with exc:
                error = json.load(exc)
            raise ValueError(f"Transcribe Audio HTTP {exc.code}: {error.get('error')}") from None

    @server.tool()
    def speaker_assignment_read(conversation_document_id: str) -> dict[str, Any]:
        """Read speaker assignments and the current transcript revision."""
        return call(conversation_document_id, "identity-review")

    @server.tool()
    def speaker_assignment_history(
        conversation_document_id: str, check_person_request_id: str | None = None,
    ) -> dict[str, Any]:
        """Read reviewed decisions across revisions and optionally check one person's status."""
        query = {"check_person_request_id": check_person_request_id} if check_person_request_id else None
        return call(conversation_document_id, "speaker-assignments", query=query)

    @server.tool()
    def speaker_assignment_confirm(
        conversation_document_id: str,
        document_id: str,
        transcript_revision: str,
        speaker_label: str,
        identity: dict[str, str],
        reason: str,
        request_id: str,
    ) -> dict[str, Any]:
        """Confirm the operator's reviewed Contacts Receipts person for a speaker."""
        return call(conversation_document_id, "speaker-assignments", {
            "document_id": document_id,
            "transcript_revision": transcript_revision,
            "speaker_label": speaker_label,
            "identity": identity,
            "reason": reason,
            "request_id": request_id,
            "expected_version": 0,
        })

    @server.tool()
    def speaker_assignment_correct(
        conversation_document_id: str,
        document_id: str,
        transcript_revision: str,
        speaker_label: str,
        identity: dict[str, str],
        reason: str,
        request_id: str,
        expected_version: int,
    ) -> dict[str, Any]:
        """Append the operator's reviewed correction to a speaker assignment."""
        return call(conversation_document_id, "speaker-assignments", {
            "action": "correct",
            "document_id": document_id,
            "transcript_revision": transcript_revision,
            "speaker_label": speaker_label,
            "identity": identity,
            "reason": reason,
            "request_id": request_id,
            "expected_version": expected_version,
        })

    @server.tool()
    def speaker_assignment_clear(
        conversation_document_id: str,
        document_id: str,
        transcript_revision: str,
        speaker_label: str,
        reason: str,
        request_id: str,
        expected_version: int,
    ) -> dict[str, Any]:
        """Append a clear decision for the reviewed speaker assignment."""
        return call(conversation_document_id, "speaker-assignments", {
            "action": "clear",
            "document_id": document_id,
            "transcript_revision": transcript_revision,
            "speaker_label": speaker_label,
            "reason": reason,
            "request_id": request_id,
            "expected_version": expected_version,
        })

    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-origin", default="http://127.0.0.1:18876")
    args = parser.parse_args()
    create_server(args.api_origin, os.environ.get("TRANSCRIBE_CONTACTS_ACCESS_TOKEN", "")).run()


if __name__ == "__main__":
    main()
