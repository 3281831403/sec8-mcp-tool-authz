"""Public contract tests for the MCP tool authorization handler."""

from __future__ import annotations

import json

import pytest

from mcpauthz import (
    AuthzError,
    PolicyError,
    authorize,
    encode_result,
    new_state,
    parse_call,
    parse_policy,
    run_calls,
)

POLICY_TEXT = (
    "token tok-1 read,net\n"
    "token tok-read read\n"
    "tool fs.read read\n"
    "tool net.get net\n"
    "limit 2\n"
)
POLICY = parse_policy(POLICY_TEXT)


def call(request_id=1, name="fs.read", arguments=None, token="tok-1",
         jsonrpc="2.0", method="tools/call"):
    document = {
        "jsonrpc": jsonrpc,
        "id": request_id,
        "method": method,
        "params": {
            "name": name,
            "arguments": {"path": "/srv/a"} if arguments is None else arguments,
        },
        "auth": {"token": token},
    }
    return json.dumps(document)


def test_envelope_fields_are_strict() -> None:
    parsed = parse_call(call())
    assert (parsed.request_id, parsed.name, parsed.token) == (1, "fs.read", "tok-1")
    for bad in (
        call(jsonrpc="1.0"),
        call(request_id="7"),
        call(request_id=True),
        call(request_id=0),
        call(method="tools/callx"),
        call(name="FS.read"),
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call"}),
    ):
        with pytest.raises(AuthzError):
            parse_call(bad)


def test_tokens_must_exist_and_hold_the_scope() -> None:
    state = new_state()
    unknown = authorize(state, parse_call(call(token="tok-9")), POLICY)
    assert unknown == "token is not known"
    wrong_scope = authorize(
        state, parse_call(call(name="net.get", arguments={"url": "https://a"}, token="tok-read")), POLICY
    )
    assert wrong_scope == "token lacks the required scope"
    good = authorize(state, parse_call(call()), POLICY)
    assert good is None
    assert state.accepted == 1


def test_path_arguments_are_confined() -> None:
    state = new_state()
    traversal = authorize(
        state, parse_call(call(arguments={"path": "/srv/../etc/passwd"})), POLICY
    )
    assert traversal == "path traversal is not permitted"
    boundary = authorize(
        state, parse_call(call(request_id=2, arguments={"path": "/srvil/a"})), POLICY
    )
    assert boundary == "path is outside the sandbox root"
    accepted = authorize(
        state, parse_call(call(request_id=3, arguments={"path": "/srv/a"})), POLICY
    )
    assert accepted is None
    extra = authorize(
        state,
        parse_call(call(request_id=4, arguments={"path": "/srv/a", "mode": "rw"})),
        POLICY,
    )
    assert extra is not None


def test_call_budget_is_enforced() -> None:
    policy = parse_policy(POLICY_TEXT.replace("limit 2", "limit 1"))
    state = new_state()
    assert authorize(state, parse_call(call(1)), policy) is None
    second = authorize(state, parse_call(call(2)), policy)
    assert second == "call budget exhausted"
    assert (state.accepted, state.rejected) == (1, 1)


def test_audit_chain_and_summary() -> None:
    lines = [call(1), call(2, name="net.get", arguments={"url": "https://a"})]
    report = run_calls(lines, POLICY)
    assert report.entries[0].prev == ""
    assert report.entries[1].prev == report.entries[0].digest
    assert report.entries[0].digest != report.entries[1].digest
    summary = encode_result(report)
    assert summary.startswith("accepted=2 rejected=0 calls=2 head=")
    assert summary.endswith(report.head)
    with pytest.raises(PolicyError):
        parse_policy("token tok-1 read\nlimit 99")