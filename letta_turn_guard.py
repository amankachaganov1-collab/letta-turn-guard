"""letta-turn-guard: Idempotent turn outbox and orphaned-approval recovery for letta-client.

Solves two production failure modes in letta-client 1.12.1:
1. Blind retries (DEFAULT_MAX_RETRIES=2, _idempotency_header=None) on 5xx / timeout
   after POST /v1/agents/{agent_id}/messages already committed on the server, causing
   duplicate user turns and repeated stateful tool/memory mutations.
2. Blind retries on HTTP 409 Conflict (PENDING_APPROVAL) when an earlier client crashed
   before responding to an approval_request_message, leaving the agent permanently blocked.

Zero runtime dependencies (Python 3.11+ stdlib + SQLite WAL). Duck-typed for letta_client.Letta.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import sqlite3
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Literal, Sequence


class TurnGuardError(Exception):
    """Base exception for letta-turn-guard."""


class PayloadMismatchError(TurnGuardError):
    """Raised when a turn_key or approval_request_id is reused with different parameters."""


class PendingApprovalError(TurnGuardError):
    """Raised (fail-closed) when an agent is blocked on an unresolved tool approval request."""

    def __init__(
        self,
        agent_id: str,
        pending: list["PendingApproval"],
        message: str | None = None,
    ) -> None:
        self.agent_id = agent_id
        self.pending = pending
        ids = ", ".join(p.approval_request_id for p in pending) or "unknown"
        super().__init__(
            message
            or f"Agent {agent_id} is blocked on unresolved approval request(s): {ids}"
        )


class DeliveryUncertainError(TurnGuardError):
    """Raised when retries are exhausted without confirming delivery on the server."""


@dataclass(frozen=True)
class PendingApproval:
    """An unresolved approval_request_message discovered in agent history."""

    approval_request_id: str
    tool_call_ids: tuple[str, ...]
    created_at: datetime | None
    age_seconds: float | None


@dataclass(frozen=True)
class TurnResult:
    """Outcome of an idempotent turn submission."""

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
    """Outcome of an idempotent approval submission."""

    agent_id: str
    approval_request_id: str
    approve: bool
    otid: str
    status: Literal["sent", "replayed_local", "reconciled_remote"]
    attempts: int
    response: Any = None


def deterministic_otid(namespace: str, agent_id: str, key: str) -> str:
    """Build a stable Offline Threading ID (otid) from (namespace, agent_id, key)."""
    if not agent_id or not agent_id.strip():
        raise ValueError("agent_id must be non-empty")
    if not key or not key.strip():
        raise ValueError("key must be non-empty")
    digest = hashlib.sha256(
        f"{namespace}\x00{agent_id}\x00{key}".encode("utf-8")
    ).hexdigest()[:32]
    return f"ltg-{namespace}-{digest}"


def _payload_digest(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _parse_iso_datetime(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    if isinstance(value, str):
        text = value.strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            return None
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    return None


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _extract_tool_call_ids(msg: Any) -> tuple[str, ...]:
    ids: list[str] = []
    tool_calls = _get_field(msg, "tool_calls")
    if isinstance(tool_calls, (list, tuple)):
        for tc in tool_calls:
            tcid = _get_field(tc, "tool_call_id")
            if isinstance(tcid, str) and tcid and tcid not in ids:
                ids.append(tcid)
    single = _get_field(msg, "tool_call")
    if single is not None:
        tcid = _get_field(single, "tool_call_id")
        if isinstance(tcid, str) and tcid and tcid not in ids:
            ids.append(tcid)
    return tuple(ids)


def find_unresolved_approvals(
    messages: Sequence[Any],
    *,
    now: datetime | None = None,
) -> list[PendingApproval]:
    """Identify approval_request_message entries without a matching approval_response_message."""
    ref_now = now or datetime.now(timezone.utc)
    resolved_request_ids: set[str] = set()
    resolved_tool_call_ids: set[str] = set()

    for msg in messages:
        mtype = _get_field(msg, "message_type")
        if mtype == "approval_response_message":
            req_id = _get_field(msg, "approval_request_id")
            if isinstance(req_id, str) and req_id:
                resolved_request_ids.add(req_id)
            approvals = _get_field(msg, "approvals")
            if isinstance(approvals, (list, tuple)):
                for item in approvals:
                    tcid = _get_field(item, "tool_call_id")
                    if isinstance(tcid, str) and tcid:
                        resolved_tool_call_ids.add(tcid)

    unresolved: list[PendingApproval] = []
    for msg in messages:
        if _get_field(msg, "message_type") != "approval_request_message":
            continue
        msg_id = _get_field(msg, "id")
        if not isinstance(msg_id, str) or not msg_id:
            continue
        if msg_id in resolved_request_ids:
            continue
        tc_ids = _extract_tool_call_ids(msg)
        if tc_ids and all(tcid in resolved_tool_call_ids for tcid in tc_ids):
            continue
        created_at = _parse_iso_datetime(_get_field(msg, "date"))
        age_seconds = (
            max(0.0, (ref_now - created_at).total_seconds())
            if created_at is not None
            else None
        )
        unresolved.append(
            PendingApproval(
                approval_request_id=msg_id,
                tool_call_ids=tc_ids,
                created_at=created_at,
                age_seconds=age_seconds,
            )
        )
    return unresolved


def _error_status_code(exc: BaseException) -> int | None:
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status
    resp = getattr(exc, "response", None)
    if resp is not None:
        code = getattr(resp, "status_code", None)
        if isinstance(code, int):
            return code
    return None


def _error_text(exc: BaseException) -> str:
    parts = [str(exc)]
    body = getattr(exc, "body", None)
    if body is not None:
        parts.append(str(body))
    return " ".join(parts).lower()


def _is_conflict_error(exc: BaseException) -> bool:
    return _error_status_code(exc) == 409


def _is_no_pending_approval_error(exc: BaseException) -> bool:
    code = _error_status_code(exc)
    if code not in (400, 404, 409, 422):
        return False
    text = _error_text(exc)
    return (
        "no tool call is currently awaiting approval" in text
        or "no pending approval" in text
        or "not awaiting approval" in text
    )


def _is_retryable_transport_or_server_error(exc: BaseException) -> bool:
    code = _error_status_code(exc)
    if code is not None:
        return code in (408, 429) or code >= 500
    name = type(exc).__name__.lower()
    if any(
        tok in name
        for tok in ("timeout", "connection", "network", "transport", "remoteprotocol")
    ):
        return True
    return isinstance(exc, (TimeoutError, ConnectionError))


def _disable_sdk_retries(client: Any) -> Any:
    """Force max_retries=0 on letta-client so Stainless cannot blind-retry POSTs."""
    with_options = getattr(client, "with_options", None)
    if callable(with_options):
        return with_options(max_retries=0)
    return client


def _fetch_recent_messages(client: Any, agent_id: str, limit: int) -> list[Any]:
    page = client.agents.messages.list(agent_id=agent_id, order="desc", limit=limit)
    items = getattr(page, "items", None)
    if items is not None:
        return list(items)
    if isinstance(page, list):
        return page
    return list(page)


class TurnGuard:
    """SQLite WAL outbox + otid reconciler + orphaned-approval guard for letta-client."""

    def __init__(
        self,
        client: Any,
        db_path: str | Path,
        *,
        max_attempts: int = 3,
        reconcile_limit: int = 50,
        backoff_seconds: float = 0.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], datetime] | None = None,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if reconcile_limit < 1:
            raise ValueError("reconcile_limit must be >= 1")
        if backoff_seconds < 0:
            raise ValueError("backoff_seconds must be >= 0")

        self._raw_client = client
        self._client = _disable_sdk_retries(client)
        self.db_path = Path(db_path)
        self.max_attempts = max_attempts
        self.reconcile_limit = reconcile_limit
        self.backoff_seconds = backoff_seconds
        self._sleep = sleep_fn
        self._clock = clock_fn or (lambda: datetime.now(timezone.utc))
        self._init_db()

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=FULL")
            conn.row_factory = sqlite3.Row
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS turn_outbox (
                    agent_id TEXT NOT NULL,
                    turn_key TEXT NOT NULL,
                    otid TEXT NOT NULL UNIQUE,
                    payload_hash TEXT NOT NULL,
                    status TEXT NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    remote_message_id TEXT,
                    last_error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (agent_id, turn_key)
                );

                CREATE TABLE IF NOT EXISTS approval_outbox (
                    agent_id TEXT NOT NULL,
                    approval_request_id TEXT NOT NULL,
                    approve INTEGER NOT NULL,
                    otid TEXT NOT NULL UNIQUE,
                    payload_hash TEXT NOT NULL,
                    status TEXT NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (agent_id, approval_request_id)
                );
                """
            )

    def _now_iso(self) -> str:
        return self._clock().isoformat()

    def _find_otid_on_server(self, agent_id: str, otid: str) -> str | None:
        messages = _fetch_recent_messages(self._client, agent_id, self.reconcile_limit)
        for msg in messages:
            if _get_field(msg, "otid") == otid:
                mid = _get_field(msg, "id")
                return str(mid) if mid is not None else otid
        return None

    def _find_approval_on_server(
        self, agent_id: str, approval_request_id: str, otid: str
    ) -> bool:
        messages = _fetch_recent_messages(self._client, agent_id, self.reconcile_limit)
        for msg in messages:
            if _get_field(msg, "otid") == otid:
                return True
            if (
                _get_field(msg, "message_type") == "approval_response_message"
                and _get_field(msg, "approval_request_id") == approval_request_id
            ):
                return True
        return False

    def inspect_pending_approvals(self, agent_id: str) -> list[PendingApproval]:
        """Return unresolved approval_request_message entries from the agent's recent history."""
        messages = _fetch_recent_messages(self._client, agent_id, self.reconcile_limit)
        return find_unresolved_approvals(messages, now=self._clock())

    def submit_approval(
        self,
        agent_id: str,
        approval_request_id: str,
        *,
        approve: bool,
        tool_call_ids: Sequence[str] = (),
        reason: str | None = None,
    ) -> ApprovalResult:
        """Submit a tool approval/denial decision at most once with deterministic otid."""
        if not approval_request_id or not approval_request_id.strip():
            raise ValueError("approval_request_id must be non-empty")

        otid = deterministic_otid("apr", agent_id, approval_request_id)
        sorted_tc_ids = tuple(dict.fromkeys(tool_call_ids))
        approval_msg: dict[str, Any] = {
            "type": "approval",
            "approval_request_id": approval_request_id,
            "approve": bool(approve),
            "otid": otid,
        }
        if reason is not None:
            approval_msg["reason"] = reason
        if sorted_tc_ids:
            approval_msg["approvals"] = [
                {
                    "type": "approval",
                    "tool_call_id": tcid,
                    "approve": bool(approve),
                    **({"reason": reason} if reason is not None else {}),
                }
                for tcid in sorted_tc_ids
            ]

        phash = _payload_digest(
            {
                "approval_request_id": approval_request_id,
                "approve": bool(approve),
                "tool_call_ids": list(sorted_tc_ids),
                "reason": reason,
            }
        )
        now_iso = self._now_iso()

        with self._connect() as conn:
            row = conn.execute(
                "SELECT approve, payload_hash, status, attempts FROM approval_outbox "
                "WHERE agent_id = ? AND approval_request_id = ?",
                (agent_id, approval_request_id),
            ).fetchone()
            if row is not None:
                if bool(row["approve"]) != bool(approve) or row["payload_hash"] != phash:
                    raise PayloadMismatchError(
                        f"Conflicting approval decision for {approval_request_id}: "
                        f"stored approve={bool(row['approve'])}, requested approve={bool(approve)}"
                    )
                if row["status"] == "COMMITTED":
                    return ApprovalResult(
                        agent_id=agent_id,
                        approval_request_id=approval_request_id,
                        approve=bool(approve),
                        otid=otid,
                        status="replayed_local",
                        attempts=int(row["attempts"]),
                    )
            else:
                conn.execute(
                    "INSERT INTO approval_outbox "
                    "(agent_id, approval_request_id, approve, otid, payload_hash, status, attempts, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, 'PENDING', 0, ?, ?)",
                    (
                        agent_id,
                        approval_request_id,
                        1 if approve else 0,
                        otid,
                        phash,
                        now_iso,
                        now_iso,
                    ),
                )

        # Before sending on a resumed PENDING row, reconcile against server history first.
        if row is not None and int(row["attempts"]) > 0:
            if self._find_approval_on_server(agent_id, approval_request_id, otid):
                self._mark_approval_committed(agent_id, approval_request_id, int(row["attempts"]))
                return ApprovalResult(
                    agent_id=agent_id,
                    approval_request_id=approval_request_id,
                    approve=bool(approve),
                    otid=otid,
                    status="reconciled_remote",
                    attempts=int(row["attempts"]),
                )

        attempts = int(row["attempts"]) if row is not None else 0
        last_exc: BaseException | None = None

        for idx in range(self.max_attempts):
            attempts += 1
            self._record_approval_attempt(agent_id, approval_request_id, attempts)
            try:
                resp = self._client.agents.messages.create(
                    agent_id=agent_id,
                    messages=[approval_msg],
                )
                self._mark_approval_committed(agent_id, approval_request_id, attempts)
                return ApprovalResult(
                    agent_id=agent_id,
                    approval_request_id=approval_request_id,
                    approve=bool(approve),
                    otid=otid,
                    status="sent",
                    attempts=attempts,
                    response=resp,
                )
            except Exception as exc:
                last_exc = exc
                self._record_approval_error(agent_id, approval_request_id, str(exc))

                if _is_no_pending_approval_error(exc):
                    # Verify whether our approval (or another client) already resolved it.
                    if self._find_approval_on_server(agent_id, approval_request_id, otid):
                        self._mark_approval_committed(agent_id, approval_request_id, attempts)
                        return ApprovalResult(
                            agent_id=agent_id,
                            approval_request_id=approval_request_id,
                            approve=bool(approve),
                            otid=otid,
                            status="reconciled_remote",
                            attempts=attempts,
                        )
                    pending = self.inspect_pending_approvals(agent_id)
                    if all(p.approval_request_id != approval_request_id for p in pending):
                        self._mark_approval_committed(agent_id, approval_request_id, attempts)
                        return ApprovalResult(
                            agent_id=agent_id,
                            approval_request_id=approval_request_id,
                            approve=bool(approve),
                            otid=otid,
                            status="reconciled_remote",
                            attempts=attempts,
                        )
                    raise

                if _is_retryable_transport_or_server_error(exc):
                    if self._find_approval_on_server(agent_id, approval_request_id, otid):
                        self._mark_approval_committed(agent_id, approval_request_id, attempts)
                        return ApprovalResult(
                            agent_id=agent_id,
                            approval_request_id=approval_request_id,
                            approve=bool(approve),
                            otid=otid,
                            status="reconciled_remote",
                            attempts=attempts,
                        )
                    if idx + 1 < self.max_attempts and self.backoff_seconds > 0:
                        self._sleep(self.backoff_seconds * (2**idx))
                    continue

                raise

        raise DeliveryUncertainError(
            f"Approval {approval_request_id} for {agent_id} failed after {attempts} attempt(s): {last_exc}"
        ) from last_exc

    def recover_pending_approvals(
        self,
        agent_id: str,
        *,
        stale_after_seconds: float,
        deny_reason: str = "Auto-denied stale orphaned approval after client disconnect",
    ) -> list[ApprovalResult]:
        """Deny only unresolved approvals strictly older than stale_after_seconds."""
        if stale_after_seconds < 0:
            raise ValueError("stale_after_seconds must be >= 0")

        pending = self.inspect_pending_approvals(agent_id)
        if not pending:
            return []

        fresh = [
            p
            for p in pending
            if p.age_seconds is None or p.age_seconds < stale_after_seconds
        ]
        if fresh:
            raise PendingApprovalError(
                agent_id,
                fresh,
                message=(
                    f"Agent {agent_id} has non-stale pending approval(s) "
                    f"(threshold={stale_after_seconds}s): "
                    + ", ".join(p.approval_request_id for p in fresh)
                ),
            )

        results: list[ApprovalResult] = []
        for item in pending:
            res = self.submit_approval(
                agent_id,
                item.approval_request_id,
                approve=False,
                tool_call_ids=item.tool_call_ids,
                reason=deny_reason,
            )
            results.append(res)
        return results

    def send_turn(
        self,
        agent_id: str,
        turn_key: str,
        content: str,
        *,
        role: Literal["user", "system"] = "user",
        on_pending_approval: Literal["fail", "deny_stale"] = "fail",
        stale_after_seconds: float = 300.0,
        deny_reason: str = "Auto-denied stale orphaned approval after client disconnect",
        extra_create_kwargs: dict[str, Any] | None = None,
    ) -> TurnResult:
        """Send a user turn at most once using deterministic otid + history reconciliation."""
        if not isinstance(content, str) or not content.strip():
            raise ValueError("content must be a non-empty string")
        if on_pending_approval not in ("fail", "deny_stale"):
            raise ValueError("on_pending_approval must be 'fail' or 'deny_stale'")
        if stale_after_seconds < 0:
            raise ValueError("stale_after_seconds must be >= 0")

        otid = deterministic_otid("turn", agent_id, turn_key)
        kwargs = dict(extra_create_kwargs or {})
        kwargs.pop("messages", None)
        kwargs.pop("input", None)
        phash = _payload_digest({"role": role, "content": content, "kwargs": kwargs})
        now_iso = self._now_iso()

        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_hash, status, attempts, remote_message_id FROM turn_outbox "
                "WHERE agent_id = ? AND turn_key = ?",
                (agent_id, turn_key),
            ).fetchone()
            if row is not None:
                if row["payload_hash"] != phash:
                    raise PayloadMismatchError(
                        f"turn_key {turn_key!r} for {agent_id} already exists with different payload"
                    )
                if row["status"] == "COMMITTED":
                    return TurnResult(
                        agent_id=agent_id,
                        turn_key=turn_key,
                        otid=otid,
                        status="replayed_local",
                        attempts=int(row["attempts"]),
                        remote_message_id=row["remote_message_id"],
                    )
            else:
                conn.execute(
                    "INSERT INTO turn_outbox "
                    "(agent_id, turn_key, otid, payload_hash, status, attempts, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, 'PENDING', 0, ?, ?)",
                    (agent_id, turn_key, otid, phash, now_iso, now_iso),
                )

        # Crash-recovery check: if a prior process already attempted this turn, check server first!
        if row is not None and int(row["attempts"]) > 0:
            found_id = self._find_otid_on_server(agent_id, otid)
            if found_id is not None:
                self._mark_turn_committed(agent_id, turn_key, int(row["attempts"]), found_id)
                return TurnResult(
                    agent_id=agent_id,
                    turn_key=turn_key,
                    otid=otid,
                    status="reconciled_remote",
                    attempts=int(row["attempts"]),
                    remote_message_id=found_id,
                )

        attempts = int(row["attempts"]) if row is not None else 0
        recovered_approvals: list[str] = []
        last_exc: BaseException | None = None
        message_payload: dict[str, Any] = {
            "role": role,
            "content": content,
            "otid": otid,
        }

        for idx in range(self.max_attempts):
            attempts += 1
            self._record_turn_attempt(agent_id, turn_key, attempts)
            try:
                resp = self._client.agents.messages.create(
                    agent_id=agent_id,
                    messages=[message_payload],
                    **kwargs,
                )
                remote_id = self._extract_response_message_id(resp, otid)
                self._mark_turn_committed(agent_id, turn_key, attempts, remote_id)
                return TurnResult(
                    agent_id=agent_id,
                    turn_key=turn_key,
                    otid=otid,
                    status="sent",
                    attempts=attempts,
                    recovered_approvals=tuple(recovered_approvals),
                    response=resp,
                    remote_message_id=remote_id,
                )
            except Exception as exc:
                last_exc = exc
                self._record_turn_error(agent_id, turn_key, str(exc))

                if _is_conflict_error(exc):
                    pending = self.inspect_pending_approvals(agent_id)
                    if not pending:
                        # Active run or other 409 conflict: fail closed without blind 409 storm.
                        raise
                    if on_pending_approval == "fail":
                        raise PendingApprovalError(agent_id, pending) from exc
                    if recovered_approvals:
                        # Already attempted stale-approval recovery once in this call: fail closed.
                        raise PendingApprovalError(agent_id, pending) from exc
                    cleared = self.recover_pending_approvals(
                        agent_id,
                        stale_after_seconds=stale_after_seconds,
                        deny_reason=deny_reason,
                    )
                    recovered_approvals.extend(r.approval_request_id for r in cleared)
                    continue

                if _is_retryable_transport_or_server_error(exc):
                    found_id = self._find_otid_on_server(agent_id, otid)
                    if found_id is not None:
                        self._mark_turn_committed(agent_id, turn_key, attempts, found_id)
                        return TurnResult(
                            agent_id=agent_id,
                            turn_key=turn_key,
                            otid=otid,
                            status="reconciled_remote",
                            attempts=attempts,
                            recovered_approvals=tuple(recovered_approvals),
                            remote_message_id=found_id,
                        )
                    if idx + 1 < self.max_attempts and self.backoff_seconds > 0:
                        self._sleep(self.backoff_seconds * (2**idx))
                    continue

                raise

        raise DeliveryUncertainError(
            f"Turn {turn_key!r} for {agent_id} failed after {attempts} attempt(s): {last_exc}"
        ) from last_exc

    @staticmethod
    def _extract_response_message_id(resp: Any, fallback_otid: str) -> str:
        messages = _get_field(resp, "messages")
        if isinstance(messages, (list, tuple)):
            for msg in messages:
                if _get_field(msg, "otid") == fallback_otid:
                    mid = _get_field(msg, "id")
                    if mid is not None:
                        return str(mid)
            if messages:
                mid = _get_field(messages[0], "id")
                if mid is not None:
                    return str(mid)
        return fallback_otid

    def _record_turn_attempt(self, agent_id: str, turn_key: str, attempts: int) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE turn_outbox SET status = 'IN_FLIGHT', attempts = ?, updated_at = ? "
                "WHERE agent_id = ? AND turn_key = ?",
                (attempts, self._now_iso(), agent_id, turn_key),
            )

    def _record_turn_error(self, agent_id: str, turn_key: str, error: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE turn_outbox SET status = 'FAILED', last_error = ?, updated_at = ? "
                "WHERE agent_id = ? AND turn_key = ?",
                (error[:1000], self._now_iso(), agent_id, turn_key),
            )

    def _mark_turn_committed(
        self, agent_id: str, turn_key: str, attempts: int, remote_message_id: str | None
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE turn_outbox SET status = 'COMMITTED', attempts = ?, "
                "remote_message_id = ?, last_error = NULL, updated_at = ? "
                "WHERE agent_id = ? AND turn_key = ?",
                (attempts, remote_message_id, self._now_iso(), agent_id, turn_key),
            )

    def _record_approval_attempt(
        self, agent_id: str, approval_request_id: str, attempts: int
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE approval_outbox SET status = 'IN_FLIGHT', attempts = ?, updated_at = ? "
                "WHERE agent_id = ? AND approval_request_id = ?",
                (attempts, self._now_iso(), agent_id, approval_request_id),
            )

    def _record_approval_error(
        self, agent_id: str, approval_request_id: str, error: str
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE approval_outbox SET status = 'FAILED', last_error = ?, updated_at = ? "
                "WHERE agent_id = ? AND approval_request_id = ?",
                (error[:1000], self._now_iso(), agent_id, approval_request_id),
            )

    def _mark_approval_committed(
        self, agent_id: str, approval_request_id: str, attempts: int
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE approval_outbox SET status = 'COMMITTED', attempts = ?, "
                "last_error = NULL, updated_at = ? "
                "WHERE agent_id = ? AND approval_request_id = ?",
                (attempts, self._now_iso(), agent_id, approval_request_id),
            )

    def summary(self) -> dict[str, Any]:
        """Return counts and recent rows from the SQLite outbox."""
        with self._connect() as conn:
            turns = [
                dict(r)
                for r in conn.execute(
                    "SELECT agent_id, turn_key, otid, status, attempts, remote_message_id, last_error, updated_at "
                    "FROM turn_outbox ORDER BY updated_at DESC"
                ).fetchall()
            ]
            approvals = [
                dict(r)
                for r in conn.execute(
                    "SELECT agent_id, approval_request_id, approve, otid, status, attempts, last_error, updated_at "
                    "FROM approval_outbox ORDER BY updated_at DESC"
                ).fetchall()
            ]
        return {
            "turns_total": len(turns),
            "turns_committed": sum(1 for t in turns if t["status"] == "COMMITTED"),
            "approvals_total": len(approvals),
            "approvals_committed": sum(1 for a in approvals if a["status"] == "COMMITTED"),
            "turns": turns,
            "approvals": approvals,
        }


def _cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="letta-turn-guard",
        description="Inspect local SQLite WAL outbox state for letta-turn-guard.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    st = sub.add_parser("status", help="Print outbox status as JSON")
    st.add_argument("--db", required=True, help="Path to SQLite outbox database")
    args = parser.parse_args(argv)

    if args.cmd == "status":
        guard = TurnGuard(client=object(), db_path=args.db)
        print(json.dumps(guard.summary(), indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(_cli(sys.argv[1:]))
