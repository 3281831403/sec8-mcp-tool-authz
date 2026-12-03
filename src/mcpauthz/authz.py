"""MCP tool call authorization with a chained audit trail.

A call passes four stages: JSON-RPC envelope parsing, token authentication,
tool and argument authorization, and audit chain update.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field

SCOPE_ORDER = ("read", "net")
MAX_REQUEST_ID = 2_147_483_647
TOKEN = re.compile(r"tok-[a-z0-9]+\Z")
TOOL = re.compile(r"[a-z]+\.[a-z]+\Z")


class AuthzError(ValueError):
    """Raised when a call cannot be parsed."""


class PolicyError(ValueError):
    """Raised when the authorization policy is malformed."""


@dataclass(frozen=True)
class Call:
    request_id: int
    name: str
    arguments: dict
    token: str


@dataclass(frozen=True)
class Entry:
    request_id: int
    name: str
    scope: str
    prev: str
    digest: str


@dataclass
class AuthzState:
    used: dict = field(default_factory=dict)
    audit: list = field(default_factory=list)
    head: str = ""
    accepted: int = 0
    rejected: int = 0


@dataclass(frozen=True)
class Policy:
    tokens: dict
    tools: dict
    limit: int = 8


@dataclass(frozen=True)
class Report:
    entries: tuple
    accepted: int
    rejected: int
    head: str


def _reject_json_constant(_value):
    """Reject non-standard JSON constants (NaN / Infinity / -Infinity)."""
    raise AuthzError("call is not valid JSON")


def parse_call(text):
    """Parse one JSON-RPC tools/call request."""
    if not isinstance(text, str):
        raise AuthzError("call must be text")
    try:
        document = json.loads(text, parse_constant=_reject_json_constant)
    except json.JSONDecodeError:
        raise AuthzError("call is not valid JSON")
    if not isinstance(document, dict):
        raise AuthzError("call must be a JSON object")
    if document.get("jsonrpc") != "2.0":
        raise AuthzError("jsonrpc must be the string 2.0")
    request_id = document.get("id")
    if type(request_id) is not int or not 1 <= request_id <= MAX_REQUEST_ID:
        raise AuthzError("id must be an integer from 1 to 2147483647")
    if document.get("method") != "tools/call":
        raise AuthzError("method must be tools/call")
    params = document.get("params")
    if not isinstance(params, dict):
        raise AuthzError("params must be an object")
    name = params.get("name")
    arguments = params.get("arguments")
    if not isinstance(name, str) or not TOOL.match(name):
        raise AuthzError("tool name is malformed")
    if not isinstance(arguments, dict):
        raise AuthzError("arguments must be an object")
    auth = document.get("auth")
    if not isinstance(auth, dict) or not isinstance(auth.get("token"), str):
        raise AuthzError("a token is required")
    token = auth["token"]
    if not TOKEN.match(token):
        raise AuthzError("token is malformed")
    return Call(
        request_id=request_id, name=name, arguments=arguments, token=token
    )


def parse_policy(text):
    """Parse the token, tool and budget policy."""
    if not isinstance(text, str):
        raise PolicyError("policy must be text")
    tokens = {}
    tools = {}
    limit = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        keyword = parts[0]
        if keyword == "token":
            if len(parts) != 3:
                raise PolicyError("token needs an id and a scope list")
            if not TOKEN.match(parts[1]):
                raise PolicyError("token id is malformed")
            if parts[1] in tokens:
                raise PolicyError("duplicate token line")
            scopes = tuple(parts[2].split(","))
            for scope in scopes:
                if scope not in SCOPE_ORDER:
                    raise PolicyError("unknown scope: %s" % scope)
            if len(set(scopes)) != len(scopes):
                raise PolicyError("scopes must be unique")
            if scopes != tuple(sorted(scopes, key=SCOPE_ORDER.index)):
                raise PolicyError("scopes must follow the canonical order")
            tokens[parts[1]] = scopes
            continue
        if keyword == "tool":
            if len(parts) != 3:
                raise PolicyError("tool needs a name and a scope")
            if not TOOL.match(parts[1]):
                raise PolicyError("tool name is malformed")
            if parts[1] in tools:
                raise PolicyError("duplicate tool line")
            if parts[2] not in SCOPE_ORDER:
                raise PolicyError("unknown required scope")
            tools[parts[1]] = parts[2]
            continue
        if keyword != "limit":
            raise PolicyError("unknown policy keyword: %s" % keyword)
        if len(parts) != 2:
            raise PolicyError("limit takes one value")
        if limit is not None:
            raise PolicyError("duplicate limit line")
        if not parts[1].isdigit() or not 1 <= int(parts[1]) <= 16:
            raise PolicyError("limit is out of range")
        limit = int(parts[1])
    if not tokens or not tools:
        raise PolicyError("policy needs token and tool lines")
    return Policy(
        tokens=tokens,
        tools=tools,
        limit=8 if limit is None else limit,
    )


def new_state():
    """Return a fresh authorization state."""
    return AuthzState()


def _check_arguments(call):
    if call.name == "fs.read":
        if set(call.arguments) != {"path"}:
            return "fs.read takes only a path"
        path = call.arguments["path"]
        if not isinstance(path, str):
            return "path must be text"
        if ".." in path:
            return "path traversal is not permitted"
        if not path.startswith("/srv/"):
            return "path is outside the sandbox root"
        return None
    if call.name == "net.get":
        if set(call.arguments) != {"url"}:
            return "net.get takes only a url"
        url = call.arguments["url"]
        if not isinstance(url, str) or not url.startswith("https"):
            return "url must use https"
        return None
    return "tool is not known"


def _digest(prev, call):
    payload = json.dumps(
        {"id": call.request_id, "name": call.name, "arguments": call.arguments},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256((prev + payload).encode("utf-8")).hexdigest()[:16]


def _reject(state, call, reason):
    state.rejected += 1
    return reason


def authorize(state, call, policy):
    """Authorize one call and append it to the audit chain.

    Checks run in the mandated order: per-token budget, token existence,
    tool existence, token scope, and finally argument shape. Only a call
    that passes every stage increments the counter and extends the chain.
    """
    if not isinstance(state, AuthzState):
        raise AuthzError("authorize needs an authorization state")
    if not isinstance(policy, Policy):
        raise AuthzError("authorize needs a policy")
    if state.used.get(call.token, 0) >= policy.limit:
        return _reject(state, call, "call budget exhausted")
    scopes = policy.tokens.get(call.token)
    if scopes is None:
        return _reject(state, call, "token is not known")
    required = policy.tools.get(call.name)
    if required is None:
        return _reject(state, call, "tool is not known")
    if required not in scopes:
        return _reject(state, call, "token lacks the required scope")
    problem = _check_arguments(call)
    if problem is not None:
        return _reject(state, call, problem)
    state.used[call.token] = state.used.get(call.token, 0) + 1
    prev = state.head
    digest = _digest(prev, call)
    state.head = digest
    state.audit.append(
        Entry(
            request_id=call.request_id, name=call.name, scope=required,
            prev=prev, digest=digest,
        )
    )
    state.accepted += 1
    return None


def run_calls(lines, policy):
    """Parse and authorize a whole call stream."""
    policy_doc = policy if isinstance(policy, Policy) else parse_policy(policy)
    state = new_state()
    for line in lines:
        authorize(state, parse_call(line), policy_doc)
    return Report(
        entries=tuple(state.audit),
        accepted=state.accepted,
        rejected=state.rejected,
        head=state.head,
    )


def encode_result(report):
    """Render the authorization summary as one stable line.

    The third field is the audit entry count, which equals the number of
    accepted calls because every accepted call writes exactly one entry.
    """
    return "accepted=%d rejected=%d calls=%d head=%s" % (
        report.accepted,
        report.rejected,
        len(report.entries),
        report.head or "-",
    )


def format_audit(report):
    """Render each audit entry as one line."""
    return "\n".join(
        "id=%d tool=%s scope=%s prev=%s digest=%s"
        % (entry.request_id, entry.name, entry.scope, entry.prev, entry.digest)
        for entry in report.entries
    )


__all__ = [
    "AuthzError",
    "AuthzState",
    "Call",
    "Entry",
    "Policy",
    "PolicyError",
    "Report",
    "authorize",
    "encode_result",
    "format_audit",
    "new_state",
    "parse_call",
    "parse_policy",
    "run_calls",
]