"""letta-turn-guard: a lost reply must not become a second turn for a stateful Letta agent.

The blocking call `client.agents.messages.create(...)` in letta-client 1.12.1 repeats the POST up to
two more times after a timeout, a 5xx or a 409, and sends no idempotency key. This module turns those
retries off, writes every turn to a local SQLite file before it leaves, and after a lost reply looks
in the agent's history before it does anything else. If the history cannot settle the question, it
says so and does not send again.

Standard library only (Python 3.11+). Works with a synchronous `letta_client.Letta`.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import re
import sqlite3
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Literal, Sequence

PENDING = "PENDING"  # written down, or known not to have arrived: may be sent
IN_FLIGHT = "IN_FLIGHT"  # a request left and nobody has recorded its outcome
UNKNOWN = "UNKNOWN"  # the outcome could not be established
COMMITTED = "COMMITTED"  # the server has it
CONFLICT = "CONFLICT"  # the server holds a different approval decision

# These change what the call returns or how it runs, and the guard cannot follow them.
FORBIDDEN_KWARGS = frozenset({"agent_id", "messages", "input", "streaming", "background"})
# These do not change what the agent is asked to do.
TRANSPORT_KWARGS = frozenset({"timeout", "extra_headers"})


class TurnGuardError(Exception):
    """Base exception for letta-turn-guard."""


class PayloadMismatchError(TurnGuardError):
    """A turn_key or approval_request_id was reused with different content."""


class PendingApprovalError(TurnGuardError):
    """The agent refuses new turns until a tool approval request is answered."""

    def __init__(self, agent_id: str, pending: Sequence["PendingApproval"], message: str | None = None) -> None:
        self.agent_id = agent_id
        self.pending = list(pending)
        ids = ", ".join(p.approval_request_id for p in self.pending) or "unknown"
        super().__init__(message or f"Agent {agent_id} is waiting for an answer to approval request(s): {ids}")


class DeliveryUncertainError(TurnGuardError):
    """It is not known whether the server has the message. Nothing more was sent."""

    def __init__(self, message: str, *, retry_after_seconds: float | None = None) -> None:
        self.retry_after_seconds = retry_after_seconds
        super().__init__(message)


class ApprovalConflictError(TurnGuardError):
    """The approval request already has a different answer on the server."""

    def __init__(self, approval_request_id: str, requested: str, remote: str) -> None:
        self.approval_request_id = approval_request_id
        self.requested = requested
        self.remote = remote
        super().__init__(f"Approval {approval_request_id}: asked for {requested!r}, the server already has {remote!r}")


@dataclass(frozen=True)
class PendingApproval:
    """An approval request without an answer."""

    approval_request_id: str
    tool_call_ids: tuple[str, ...]
    created_at: datetime | None
    age_seconds: float | None


@dataclass(frozen=True)
class TurnResult:
    agent_id: str
    turn_key: str
    otid: str
    status: Literal["sent", "replayed_local", "reconciled_remote"]
    attempts: int
    recovered_approvals: tuple[str, ...] = ()
    response: Any = None
    remote_message_id: str | None = None


@dataclass(frozen=True)
class ApprovalResult:
    agent_id: str
    approval_request_id: str
    approve: bool
    status: Literal["sent", "replayed_local", "reconciled_remote"]
    attempts: int
    response: Any = None


@dataclass(frozen=True)
class _Delivery:
    status: Literal["sent", "reconciled_remote"]
    attempts: int
    response: Any
    found: str | None


class _HistoryTooLong(TurnGuardError):
    pass


def deterministic_otid(agent_id: str, turn_key: str) -> str:
    """The same (agent_id, turn_key) always gives the same offline threading id."""
    if not agent_id or not agent_id.strip():
        raise ValueError("agent_id must be non-empty")
    if not turn_key or not turn_key.strip():
        raise ValueError("turn_key must be non-empty")
    return "ltg-" + hashlib.sha256(f"{agent_id}\x00{turn_key}".encode()).hexdigest()[:32]


def _digest(payload: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _get(obj: Any, name: str) -> Any:
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def _parse_time(value: Any) -> datetime | None:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
    if not isinstance(value, datetime):
        return None
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


# --- approvals in the history ---------------------------------------------------------------------


def _tool_call_ids(msg: Any) -> tuple[str, ...]:
    calls = list(_get(msg, "tool_calls") or []) + [_get(msg, "tool_call")]
    ids = [_get(c, "tool_call_id") for c in calls if c is not None]
    return tuple(dict.fromkeys(i for i in ids if isinstance(i, str) and i))


def _decision_in(msg: Any, approval_request_id: str, tool_call_ids: Sequence[str]) -> str | None:
    """What this message answers to the request: 'approved', 'denied', 'other', or None if it is not an answer."""
    if _get(msg, "message_type") != "approval_response_message":
        return None
    items = list(_get(msg, "approvals") or [])
    wanted = set(tool_call_ids)
    if _get(msg, "approval_request_id") != approval_request_id:
        # Newer clients may answer by tool call id only.
        items = [i for i in items if _get(i, "tool_call_id") in wanted | {approval_request_id}]
        if not items:
            return None
    # An item without `approve` is a tool result that a client produced on its own side.
    votes = {_get(i, "approve") for i in items} if items else {_get(msg, "approve")}
    if votes == {True}:
        return "approved"
    if votes == {False}:
        return "denied"
    return "other"


def find_unresolved_approvals(messages: Sequence[Any], *, now: datetime | None = None) -> list[PendingApproval]:
    """Approval requests in `messages` that no message in `messages` answers."""
    now = now or datetime.now(timezone.utc)
    unresolved = []
    for msg in messages:
        request_id = _get(msg, "id")
        if _get(msg, "message_type") != "approval_request_message" or not request_id:
            continue
        ids = _tool_call_ids(msg)
        if any(_decision_in(other, request_id, ids) for other in messages):
            continue
        created = _parse_time(_get(msg, "date"))
        age = (now - created).total_seconds() if created else None
        unresolved.append(PendingApproval(request_id, ids, created, age))
    return unresolved


# --- errors ---------------------------------------------------------------------------------------


def _status_code(exc: BaseException) -> int | None:
    code = getattr(exc, "status_code", None)
    return code if isinstance(code, int) else None


def _error_text(exc: BaseException) -> str:
    return f"{exc} {getattr(exc, 'body', '')}"


def _outcome(exc: BaseException) -> Literal["not_sent", "answered", "unknown"]:
    """What an exception says about the request that raised it."""
    code = _status_code(exc)
    if code is not None:
        # A 5xx or 408 can come from a proxy while the agent is still working.
        return "unknown" if code == 408 or code >= 500 else "answered"
    cause: BaseException | None = exc
    while cause is not None:
        if type(cause).__name__ in ("ConnectError", "ConnectTimeout", "PoolTimeout"):
            return "not_sent"
        cause = cause.__cause__
    return "unknown"


def _is_pending_approval(exc: BaseException) -> bool:
    return _status_code(exc) == 409 and "PENDING_APPROVAL" in _error_text(exc)


def _pending_request_id(exc: BaseException) -> str | None:
    match = re.search(r"['\"]pending_request_id['\"]\s*:\s*['\"]([^'\"]+)['\"]", _error_text(exc))
    return match.group(1) if match else None


def _is_nothing_to_approve(exc: BaseException) -> bool:
    return "no tool call is currently awaiting approval" in _error_text(exc).lower()


# --- the guard ------------------------------------------------------------------------------------


class TurnGuard:
    """Sends turns and approval answers, and keeps a local record of what left and what is known to have arrived.

    settle_seconds: how long an unanswered request may still be running on the server. Before that, a missing
        message proves nothing: the server writes the user message only when the first step ends. Keep it
        longer than your client timeout and your slowest first step.
    confirm_wait_seconds: how long one call keeps looking in the history after a lost reply.
    """

    def __init__(
        self,
        client: Any,
        db_path: str | Path,
        *,
        settle_seconds: float = 900.0,
        confirm_wait_seconds: float = 30.0,
        poll_seconds: float = 2.0,
        max_attempts: int = 3,
        backoff_seconds: float = 0.5,
        max_scan: int = 2000,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], datetime] | None = None,
    ) -> None:
        if max_attempts < 1 or max_scan < 1:
            raise ValueError("max_attempts and max_scan must be >= 1")
        if settle_seconds <= 0 or poll_seconds <= 0:
            raise ValueError("settle_seconds and poll_seconds must be > 0")
        if confirm_wait_seconds < 0 or backoff_seconds < 0:
            raise ValueError("confirm_wait_seconds and backoff_seconds must be >= 0")
        self._reader = client
        self._writer = client.with_options(max_retries=0)
        self.db_path = Path(db_path)
        self.settle_seconds = settle_seconds
        self.confirm_wait_seconds = confirm_wait_seconds
        self.poll_seconds = poll_seconds
        self.max_attempts = max_attempts
        self.backoff_seconds = backoff_seconds
        self.max_scan = max_scan
        self._sleep = sleep_fn
        self._clock = clock_fn or (lambda: datetime.now(timezone.utc))
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with _connect(self.db_path) as conn:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS outbox (
                    kind TEXT NOT NULL, agent_id TEXT NOT NULL, key TEXT NOT NULL,
                    payload_hash TEXT NOT NULL, status TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0,
                    anchor TEXT, remote_message_id TEXT, last_error TEXT,
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                    PRIMARY KEY (kind, agent_id, key))"""
            )

    # --- public API -------------------------------------------------------------------------------

    def send_turn(
        self,
        agent_id: str,
        turn_key: str,
        content: str,
        *,
        role: Literal["user", "system"] = "user",
        on_pending_approval: Literal["fail", "deny_stale"] = "fail",
        stale_after_seconds: float = 3600.0,
        deny_reason: str = "Denied automatically: nobody answered this approval request in time",
        extra_create_kwargs: dict[str, Any] | None = None,
    ) -> TurnResult:
        """Send one turn. The same turn_key never starts a second turn while the first may still exist."""
        if not isinstance(content, str) or not content.strip():
            raise ValueError("content must be a non-empty string")
        if on_pending_approval not in ("fail", "deny_stale"):
            raise ValueError("on_pending_approval must be 'fail' or 'deny_stale'")
        kwargs = dict(extra_create_kwargs or {})
        if FORBIDDEN_KWARGS & kwargs.keys():
            raise ValueError(f"not supported in extra_create_kwargs: {sorted(FORBIDDEN_KWARGS & kwargs.keys())}")

        otid = deterministic_otid(agent_id, turn_key)
        hashed = {k: v for k, v in kwargs.items() if k not in TRANSPORT_KWARGS}
        rec = self._register("turn", agent_id, turn_key, {"role": role, "content": content, "kwargs": hashed})
        if rec["status"] == COMMITTED:
            return TurnResult(agent_id, turn_key, otid, "replayed_local", rec["attempts"],
                              remote_message_id=rec["remote_message_id"])
        if rec["attempts"] == 0:
            self._set_anchor(agent_id, turn_key, self._newest_message_id(agent_id))

        def send() -> Any:
            message = {"role": role, "content": content, "otid": otid}
            return self._writer.agents.messages.create(agent_id=agent_id, messages=[message], **kwargs)

        def lookup() -> str | None:
            anchor = self._load("turn", agent_id, turn_key)["anchor"]
            for msg in self._messages_after(agent_id, anchor):
                if _get(msg, "otid") == otid:
                    return str(_get(msg, "id"))
            return None

        recovered: list[str] = []
        while True:
            try:
                done = self._deliver("turn", agent_id, turn_key, send, lookup)
                break
            except Exception as exc:
                if not _is_pending_approval(exc):
                    raise
                blocking = self._blocking_approvals(agent_id, _pending_request_id(exc))
                if on_pending_approval == "fail" or recovered:
                    raise PendingApprovalError(agent_id, blocking) from exc
                denied = self._deny_if_stale(agent_id, blocking, stale_after_seconds, deny_reason)
                recovered.append(denied.approval_request_id)

        self._update("turn", agent_id, turn_key, status=COMMITTED, remote_message_id=done.found, last_error=None)
        return TurnResult(agent_id, turn_key, otid, done.status, done.attempts, tuple(recovered), done.response, done.found)

    def submit_approval(
        self,
        agent_id: str,
        approval_request_id: str,
        *,
        approve: bool,
        tool_call_ids: Sequence[str] = (),
        reason: str | None = None,
    ) -> ApprovalResult:
        """Answer an approval request. Reports success only for the decision that the server really holds."""
        if not approval_request_id or not approval_request_id.strip():
            raise ValueError("approval_request_id must be non-empty")
        if not isinstance(approve, bool):
            raise ValueError("approve must be True or False")
        ids = tuple(dict.fromkeys(tool_call_ids))
        wanted = "approved" if approve else "denied"
        rec = self._register("approval", agent_id, approval_request_id, {"approve": approve, "ids": sorted(ids)})
        if rec["status"] == COMMITTED:
            return ApprovalResult(agent_id, approval_request_id, approve, "replayed_local", rec["attempts"])

        message: dict[str, Any] = {"type": "approval", "approval_request_id": approval_request_id, "approve": approve}
        if reason is not None:
            message["reason"] = reason
        if ids:
            extra = {} if reason is None else {"reason": reason}
            message["approvals"] = [{"type": "approval", "tool_call_id": i, "approve": approve, **extra} for i in ids]

        def send() -> Any:
            return self._writer.agents.messages.create(agent_id=agent_id, messages=[message])

        def lookup() -> str | None:
            # Oldest first: the first answer is the one that counted.
            for msg in self._messages_after(agent_id, approval_request_id):
                decision = _decision_in(msg, approval_request_id, ids)
                if decision:
                    return decision
            return None

        # Letta answers 200 to an approval that somebody else has already settled, whatever they decided,
        # and starts one more run. So look before sending, and look again after.
        remote = lookup()
        if remote is not None:
            done = _Delivery("reconciled_remote", rec["attempts"], None, remote)
        else:
            try:
                done = self._deliver("approval", agent_id, approval_request_id, send, lookup)
            except Exception as exc:
                if not _is_nothing_to_approve(exc):
                    raise
                self._update("approval", agent_id, approval_request_id, status=UNKNOWN, last_error=str(exc))
                raise DeliveryUncertainError(
                    f"Letta says that nothing is waiting for approval, and the history has no answer to "
                    f"{approval_request_id}. Not reported as {wanted}."
                ) from exc
            if done.found is None:
                ok, remote = self._check(lookup)
                done = _Delivery(done.status, done.attempts, done.response, remote if ok else None)

        if done.found not in (None, wanted):
            self._update("approval", agent_id, approval_request_id, status=CONFLICT, last_error=f"server: {done.found}")
            raise ApprovalConflictError(approval_request_id, wanted, done.found)
        self._update("approval", agent_id, approval_request_id, status=COMMITTED, last_error=None)
        return ApprovalResult(agent_id, approval_request_id, approve, done.status, done.attempts, done.response)

    def inspect_pending_approvals(self, agent_id: str) -> list[PendingApproval]:
        """Unanswered approval requests among the newest 100 messages, newest first."""
        return find_unresolved_approvals(self._newest_messages(agent_id, 100), now=self._clock())

    def mark_not_delivered(self, agent_id: str, turn_key: str) -> None:
        """A person has checked that the agent never got this turn. The next send_turn may send it."""
        with _connect(self.db_path) as conn:
            changed = conn.execute(
                "UPDATE outbox SET status = ?, updated_at = ? WHERE kind = 'turn' AND agent_id = ? AND key = ? "
                "AND status IN (?, ?)",
                (PENDING, self._now(), agent_id, turn_key, IN_FLIGHT, UNKNOWN),
            ).rowcount
        if changed != 1:
            raise TurnGuardError(f"No undecided turn {turn_key!r} for {agent_id}")

    # --- delivery ---------------------------------------------------------------------------------

    def _deliver(
        self, kind: str, agent_id: str, key: str, send: Callable[[], Any], lookup: Callable[[], str | None]
    ) -> _Delivery:
        rec = self._load(kind, agent_id, key)
        if rec["status"] != PENDING:
            # Ask about running work first. Asked the other way round, a run could finish in between.
            idle = self._agent_is_idle(agent_id)
            ok, found = self._check(lookup)
            if found is not None:
                return _Delivery("reconciled_remote", rec["attempts"], None, found)
            waited = (self._clock() - _parse_time(rec["updated_at"])).total_seconds()
            if waited < self.settle_seconds:
                raise DeliveryUncertainError(
                    f"{kind} {key!r} was sent {waited:.0f}s ago and is not in the history yet. Not sending again.",
                    retry_after_seconds=self.settle_seconds - waited,
                )
            if not ok or not idle:
                raise DeliveryUncertainError(
                    f"{kind} {key!r}: the agent is still running, or its state could not be read. Not sending again.",
                    retry_after_seconds=self.poll_seconds,
                )

        for attempt in range(1, self.max_attempts + 1):
            sent = self._claim(kind, agent_id, key, rec)
            try:
                return _Delivery("sent", sent, send(), None)
            except Exception as exc:
                outcome = _outcome(exc)
                error = f"{type(exc).__name__}: {exc}"[:500]
                if outcome == "unknown":
                    self._update(kind, agent_id, key, status=UNKNOWN, last_error=error)
                    found = self._wait_for(lookup)
                    if found is None:
                        raise DeliveryUncertainError(
                            f"{kind} {key!r}: the reply was lost ({error}) and the history does not show it yet. "
                            "It may still be running. Not sending again.",
                            retry_after_seconds=self.settle_seconds,
                        ) from exc
                    return _Delivery("reconciled_remote", sent, None, found)
                if outcome == "answered":
                    # A later step can fail after the first one was saved.
                    ok, found = self._check(lookup)
                    if found is not None:
                        return _Delivery("reconciled_remote", sent, None, found)
                    if not ok:
                        self._update(kind, agent_id, key, status=UNKNOWN, last_error=error)
                        raise DeliveryUncertainError(
                            f"{kind} {key!r}: got {error}, and the history could not be read.",
                            retry_after_seconds=self.settle_seconds,
                        ) from exc
                self._update(kind, agent_id, key, status=PENDING, last_error=error)
                rec = self._load(kind, agent_id, key)
                may_retry = outcome == "not_sent" or _status_code(exc) == 429
                if not may_retry or attempt == self.max_attempts:
                    raise
                self._sleep(self.backoff_seconds * 2 ** (attempt - 1))
        raise AssertionError("unreachable")

    def _wait_for(self, lookup: Callable[[], str | None]) -> str | None:
        waited = 0.0
        while True:
            _, found = self._check(lookup)
            if found is not None or waited >= self.confirm_wait_seconds:
                return found
            pause = min(self.poll_seconds, self.confirm_wait_seconds - waited)
            self._sleep(pause)
            waited += pause

    @staticmethod
    def _check(lookup: Callable[[], str | None]) -> tuple[bool, str | None]:
        """(could we read the history, what we found). A failed read is not the same as an empty history."""
        try:
            return True, lookup()
        except Exception:
            return False, None

    # --- approvals --------------------------------------------------------------------------------

    def _blocking_approvals(self, agent_id: str, request_id: str | None) -> list[PendingApproval]:
        """The request that blocks the agent. Letta names it in the 409 body."""
        unresolved = self.inspect_pending_approvals(agent_id)
        if request_id is None:
            return unresolved[:1]
        named = [p for p in unresolved if p.approval_request_id == request_id]
        return named or [PendingApproval(request_id, (), None, None)]

    def _deny_if_stale(
        self, agent_id: str, blocking: list[PendingApproval], stale_after_seconds: float, reason: str
    ) -> ApprovalResult:
        if stale_after_seconds <= 0:
            raise ValueError("stale_after_seconds must be > 0")
        item = blocking[0] if blocking else None
        if item is None or item.age_seconds is None or item.age_seconds < stale_after_seconds:
            raise PendingApprovalError(
                agent_id, blocking,
                f"Agent {agent_id} waits for an approval that is newer than {stale_after_seconds:.0f}s or of unknown "
                f"age: {item.approval_request_id if item else 'unknown'}. Not denying it.",
            )
        return self.submit_approval(
            agent_id, item.approval_request_id, approve=False, tool_call_ids=item.tool_call_ids, reason=reason
        )

    # --- reading from Letta -----------------------------------------------------------------------

    def _newest_messages(self, agent_id: str, limit: int) -> list[Any]:
        return list(self._reader.agents.messages.list(agent_id=agent_id, order="desc", limit=limit).items or [])

    def _newest_message_id(self, agent_id: str) -> str | None:
        newest = self._newest_messages(agent_id, 10)
        return str(_get(newest[0], "id")) if newest else None

    def _messages_after(self, agent_id: str, anchor: str | None) -> Iterator[Any]:
        """Everything newer than `anchor`, oldest first. The SDK page fetches the next pages by itself."""
        after = {} if anchor is None else {"after": anchor}
        page = self._reader.agents.messages.list(agent_id=agent_id, order="asc", limit=100, **after)
        for count, msg in enumerate(page):
            if count >= self.max_scan:
                raise _HistoryTooLong(f"more than {self.max_scan} messages after {anchor}")
            yield msg

    def _agent_is_idle(self, agent_id: str) -> bool:
        try:
            return not self._reader.runs.list(agent_id=agent_id, active=True, limit=1).items
        except Exception:
            return False

    # --- local record -----------------------------------------------------------------------------

    def _now(self) -> str:
        return self._clock().isoformat()

    def _register(self, kind: str, agent_id: str, key: str, payload: dict[str, Any]) -> dict[str, Any]:
        digest, now = _digest(payload), self._now()
        with _connect(self.db_path) as conn:
            conn.execute(
                "INSERT OR IGNORE INTO outbox (kind, agent_id, key, payload_hash, status, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (kind, agent_id, key, digest, PENDING, now, now),
            )
        rec = self._load(kind, agent_id, key)
        if rec["payload_hash"] != digest:
            raise PayloadMismatchError(f"{kind} {key!r} for {agent_id} was already recorded with different content")
        return rec

    def _load(self, kind: str, agent_id: str, key: str) -> dict[str, Any]:
        with _connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM outbox WHERE kind = ? AND agent_id = ? AND key = ?", (kind, agent_id, key)
            ).fetchone()
        return dict(row)

    def _set_anchor(self, agent_id: str, turn_key: str, anchor: str | None) -> None:
        """The turn, if it arrives, comes after this message. Never move it once any worker has sent the turn."""
        with _connect(self.db_path) as conn:
            conn.execute(
                "UPDATE outbox SET anchor = ? WHERE kind = 'turn' AND agent_id = ? AND key = ? AND attempts = 0",
                (anchor, agent_id, turn_key),
            )

    def _claim(self, kind: str, agent_id: str, key: str, seen: dict[str, Any]) -> int:
        """Only one worker can move the record on from the state it saw."""
        with _connect(self.db_path) as conn:
            won = conn.execute(
                "UPDATE outbox SET status = ?, attempts = attempts + 1, updated_at = ? "
                "WHERE kind = ? AND agent_id = ? AND key = ? AND status = ? AND attempts = ?",
                (IN_FLIGHT, self._now(), kind, agent_id, key, seen["status"], seen["attempts"]),
            ).rowcount
        if won != 1:
            raise DeliveryUncertainError(
                f"{kind} {key!r}: another worker is sending it", retry_after_seconds=self.poll_seconds
            )
        return seen["attempts"] + 1

    def _update(self, kind: str, agent_id: str, key: str, **fields: Any) -> None:
        columns = ", ".join(f"{name} = ?" for name in fields)
        with _connect(self.db_path) as conn:
            conn.execute(
                f"UPDATE outbox SET {columns}, updated_at = ? WHERE kind = ? AND agent_id = ? AND key = ?",
                (*fields.values(), self._now(), kind, agent_id, key),
            )


@contextlib.contextmanager
def _connect(path: Path) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(str(path), timeout=30.0)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=FULL")
        conn.row_factory = sqlite3.Row
        with conn:
            yield conn
    finally:
        conn.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="letta_turn_guard", description="Show turns and approvals in a guard file.")
    parser.add_argument("db", help="path to the SQLite file")
    parser.add_argument("--open", action="store_true", help="only what is not settled")
    args = parser.parse_args(argv)
    if not Path(args.db).is_file():
        print(f"no such file: {args.db}", file=sys.stderr)
        return 2
    with _connect(Path(args.db)) as conn:
        rows = [dict(r) for r in conn.execute("SELECT * FROM outbox ORDER BY updated_at DESC")]
    if args.open:
        rows = [r for r in rows if r["status"] != COMMITTED]
    print(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
