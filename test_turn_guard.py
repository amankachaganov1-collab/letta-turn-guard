"""Unit and live letta-client 1.12.1 MockTransport tests for letta-turn-guard."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
from letta_client import APIConnectionError, ConflictError, Letta

from letta_turn_guard import (
    DeliveryUncertainError,
    PayloadMismatchError,
    PendingApprovalError,
    TurnGuard,
    deterministic_otid,
    find_unresolved_approvals,
)


def _ok_turn_body(otid: str | None = None, msg_id: str = "msg-ok-1") -> dict[str, Any]:
    msg: dict[str, Any] = {
        "id": msg_id,
        "date": "2026-12-30T00:00:00Z",
        "message_type": "assistant_message",
        "content": "Done.",
    }
    if otid is not None:
        msg["otid"] = otid
    return {
        "messages": [msg],
        "stop_reason": {"stop_reason": "end_turn"},
        "usage": {
            "completion_tokens": 5,
            "prompt_tokens": 10,
            "step_count": 1,
            "total_tokens": 15,
        },
    }


def _make_letta(handler: Any, *, max_retries: int = 2) -> Letta:
    return Letta(
        api_key="test-key",
        base_url="http://mock.letta.local",
        max_retries=max_retries,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def test_502_after_commit_reconciles_by_otid_without_duplicate_post(tmp_path: Path) -> None:
    """When server commits the turn then drops with 502, TurnGuard reconciles via history and never re-POSTs."""
    post_bodies: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST":
            body = json.loads(req.content)
            post_bodies.append(body)
            otid = body["messages"][0]["otid"]
            # Simulate server committing the user message before gateway returns 502.
            history.append(
                {
                    "id": "msg-user-committed-1",
                    "date": "2026-12-30T00:00:01Z",
                    "message_type": "user_message",
                    "content": body["messages"][0]["content"],
                    "otid": otid,
                }
            )
            return httpx.Response(502, json={"detail": "Gateway timeout after commit"})
        if req.method == "GET":
            return httpx.Response(200, json=history)
        return httpx.Response(404)

    # Deliberately pass a client with default max_retries=2 to prove TurnGuard disables blind SDK retries.
    client = _make_letta(handler, max_retries=2)
    guard = TurnGuard(client, tmp_path / "outbox.db", max_attempts=3)

    res = guard.send_turn("agent-1", "order-42-refund", "Refund order #42")
    assert res.status == "reconciled_remote"
    assert res.attempts == 1
    assert res.remote_message_id == "msg-user-committed-1"
    assert len(post_bodies) == 1
    assert post_bodies[0]["messages"][0]["otid"] == deterministic_otid(
        "turn", "agent-1", "order-42-refund"
    )

    # Second call replays locally without hitting the network at all.
    replay = guard.send_turn("agent-1", "order-42-refund", "Refund order #42")
    assert replay.status == "replayed_local"
    assert len(post_bodies) == 1


def test_502_before_commit_retries_safely_with_same_otid(tmp_path: Path) -> None:
    """When server rejects with 502 before committing, TurnGuard sees empty history and retries with identical otid."""
    post_otids: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST":
            body = json.loads(req.content)
            otid = body["messages"][0]["otid"]
            post_otids.append(otid)
            if len(post_otids) == 1:
                return httpx.Response(502, json={"detail": "Upstream unreachable before commit"})
            return httpx.Response(200, json=_ok_turn_body(otid=otid, msg_id="msg-ok-2"))
        if req.method == "GET":
            return httpx.Response(200, json=[])
        return httpx.Response(404)

    guard = TurnGuard(_make_letta(handler, max_retries=2), tmp_path / "outbox.db", max_attempts=3)
    res = guard.send_turn("agent-1", "turn-retry-1", "Check invoice status")
    assert res.status == "sent"
    assert res.attempts == 2
    assert len(post_otids) == 2
    assert post_otids[0] == post_otids[1]


def test_409_pending_approval_fails_closed_after_single_post(tmp_path: Path) -> None:
    """Default on_pending_approval='fail' stops after 1 POST even when the pending approval is stale."""
    post_count = 0
    now = datetime(2026, 12, 30, 12, 0, 0, tzinfo=timezone.utc)
    history = [
        {
            "id": "msg-apr-req-99",
            "date": (now - timedelta(seconds=900)).isoformat(),
            "message_type": "approval_request_message",
            "tool_call": {
                "name": "charge_card",
                "arguments": '{"amount": 50}',
                "tool_call_id": "tc-charge-1",
            },
        }
    ]

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal post_count
        if req.method == "POST":
            post_count += 1
            return httpx.Response(409, json={"detail": "PENDING_APPROVAL"})
        if req.method == "GET":
            return httpx.Response(200, json=history)
        return httpx.Response(404)

    guard = TurnGuard(
        _make_letta(handler, max_retries=2),
        tmp_path / "outbox.db",
        clock_fn=lambda: now,
    )
    with pytest.raises(PendingApprovalError) as exc_info:
        guard.send_turn("agent-1", "turn-blocked", "Continue task")

    assert post_count == 1
    assert len(exc_info.value.pending) == 1
    assert exc_info.value.pending[0].approval_request_id == "msg-apr-req-99"
    assert exc_info.value.pending[0].tool_call_ids == ("tc-charge-1",)


def test_409_deny_stale_recovers_parallel_tool_approval_and_delivers_turn(tmp_path: Path) -> None:
    """Stale orphaned parallel approval is denied once and the blocked turn succeeds."""
    now = datetime(2026, 12, 30, 12, 0, 0, tzinfo=timezone.utc)
    stale_ts = (now - timedelta(seconds=900)).isoformat()
    blocked = True
    posted_payloads: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = [
        {
            "id": "msg-apr-stale-1",
            "date": stale_ts,
            "message_type": "approval_request_message",
            "tool_calls": [
                {"name": "run_sql", "arguments": "{}", "tool_call_id": "tc-1"},
                {"name": "send_email", "arguments": "{}", "tool_call_id": "tc-2"},
            ],
        }
    ]

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal blocked
        if req.method == "GET":
            return httpx.Response(200, json=history)
        if req.method == "POST":
            body = json.loads(req.content)
            posted_payloads.append(body)
            first = body["messages"][0]
            if first.get("type") == "approval":
                assert first["approve"] is False
                assert first["approval_request_id"] == "msg-apr-stale-1"
                assert first["otid"] == deterministic_otid("apr", "agent-1", "msg-apr-stale-1")
                assert [a["tool_call_id"] for a in first["approvals"]] == ["tc-1", "tc-2"]
                blocked = False
                history.append(
                    {
                        "id": "msg-apr-resp-1",
                        "date": now.isoformat(),
                        "message_type": "approval_response_message",
                        "approval_request_id": "msg-apr-stale-1",
                        "approve": False,
                        "otid": first["otid"],
                    }
                )
                return httpx.Response(200, json=_ok_turn_body(otid=first["otid"], msg_id="msg-apr-resp-1"))
            if blocked:
                return httpx.Response(409, json={"detail": "PENDING_APPROVAL"})
            return httpx.Response(200, json=_ok_turn_body(otid=first["otid"], msg_id="msg-turn-unblocked"))
        return httpx.Response(404)

    guard = TurnGuard(
        _make_letta(handler, max_retries=2),
        tmp_path / "outbox.db",
        clock_fn=lambda: now,
    )
    res = guard.send_turn(
        "agent-1",
        "turn-after-orphan",
        "Summarize today's logs",
        on_pending_approval="deny_stale",
        stale_after_seconds=300.0,
    )
    assert res.status == "sent"
    assert res.recovered_approvals == ("msg-apr-stale-1",)
    assert res.remote_message_id == "msg-turn-unblocked"
    assert len(posted_payloads) == 3  # 1st turn (409) -> deny approval -> 2nd turn (200)


def test_409_deny_stale_refuses_to_auto_deny_fresh_approval(tmp_path: Path) -> None:
    """An approval younger than stale_after_seconds must NOT be auto-denied."""
    now = datetime(2026, 12, 30, 12, 0, 0, tzinfo=timezone.utc)
    fresh_ts = (now - timedelta(seconds=30)).isoformat()
    posts: list[dict[str, Any]] = []
    history = [
        {
            "id": "msg-apr-fresh-1",
            "date": fresh_ts,
            "message_type": "approval_request_message",
            "tool_call": {"name": "delete_file", "arguments": "{}", "tool_call_id": "tc-fresh"},
        }
    ]

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "GET":
            return httpx.Response(200, json=history)
        if req.method == "POST":
            posts.append(json.loads(req.content))
            return httpx.Response(409, json={"detail": "PENDING_APPROVAL"})
        return httpx.Response(404)

    guard = TurnGuard(
        _make_letta(handler, max_retries=2),
        tmp_path / "outbox.db",
        clock_fn=lambda: now,
    )
    with pytest.raises(PendingApprovalError) as exc_info:
        guard.send_turn(
            "agent-1",
            "turn-fresh-block",
            "Ping",
            on_pending_approval="deny_stale",
            stale_after_seconds=300.0,
        )
    assert len(posts) == 1  # Never posted a deny
    assert exc_info.value.pending[0].approval_request_id == "msg-apr-fresh-1"


def test_submit_approval_reconciles_no_tool_call_awaiting_error(tmp_path: Path) -> None:
    """If an approval already cleared on the server, 'No tool call is currently awaiting approval' reconciles cleanly."""
    history = [
        {
            "id": "msg-apr-req-7",
            "date": "2026-12-30T11:00:00Z",
            "message_type": "approval_request_message",
            "tool_call": {"name": "deploy", "arguments": "{}", "tool_call_id": "tc-7"},
        },
        {
            "id": "msg-apr-resp-7",
            "date": "2026-12-30T11:00:05Z",
            "message_type": "approval_response_message",
            "approval_request_id": "msg-apr-req-7",
            "approve": True,
        },
    ]

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST":
            return httpx.Response(
                400,
                json={"detail": "No tool call is currently awaiting approval"},
            )
        if req.method == "GET":
            return httpx.Response(200, json=history)
        return httpx.Response(404)

    guard = TurnGuard(_make_letta(handler), tmp_path / "outbox.db")
    res = guard.submit_approval("agent-1", "msg-apr-req-7", approve=True, tool_call_ids=("tc-7",))
    assert res.status == "reconciled_remote"
    assert res.attempts == 1


def test_submit_approval_rejects_decision_flip(tmp_path: Path) -> None:
    """Attempting to flip approve=True to approve=False for the same approval_request_id raises PayloadMismatchError."""
    posts = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal posts
        posts += 1
        return httpx.Response(200, json=_ok_turn_body())

    guard = TurnGuard(_make_letta(handler), tmp_path / "outbox.db")
    first = guard.submit_approval("agent-1", "msg-apr-1", approve=True, tool_call_ids=("tc-1",))
    assert first.status == "sent"
    replay = guard.submit_approval("agent-1", "msg-apr-1", approve=True, tool_call_ids=("tc-1",))
    assert replay.status == "replayed_local"
    assert posts == 1

    with pytest.raises(PayloadMismatchError):
        guard.submit_approval("agent-1", "msg-apr-1", approve=False, tool_call_ids=("tc-1",))


def test_submit_approval_503_backoff_and_exhaustion(tmp_path: Path) -> None:
    """Persistent 503 on submit_approval sleeps with backoff and raises DeliveryUncertainError."""
    posts = 0
    sleeps: list[float] = []

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal posts
        if req.method == "POST":
            posts += 1
            return httpx.Response(503, json={"detail": "Service unavailable"})
        if req.method == "GET":
            return httpx.Response(200, json=[])
        return httpx.Response(404)

    guard = TurnGuard(
        _make_letta(handler),
        tmp_path / "outbox.db",
        max_attempts=3,
        backoff_seconds=0.1,
        sleep_fn=sleeps.append,
    )
    with pytest.raises(DeliveryUncertainError):
        guard.submit_approval("agent-1", "msg-apr-down", approve=False, tool_call_ids=("tc-x",))
    assert posts == 3
    assert sleeps == [0.1, 0.2]


def test_turn_key_payload_mismatch_raises(tmp_path: Path) -> None:
    """Reusing turn_key with different content fails closed."""
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_ok_turn_body())

    guard = TurnGuard(_make_letta(handler), tmp_path / "outbox.db")
    guard.send_turn("agent-1", "k1", "Pay $10")
    with pytest.raises(PayloadMismatchError):
        guard.send_turn("agent-1", "k1", "Pay $999")


def test_crash_recovery_across_fresh_guard_instance(tmp_path: Path) -> None:
    """A brand-new TurnGuard after process crash reconciles an IN_FLIGHT turn before sending anything."""
    db_file = tmp_path / "crash.db"
    posts = 0
    history: list[dict[str, Any]] = []

    def crash_handler(req: httpx.Request) -> httpx.Response:
        nonlocal posts
        if req.method == "POST":
            posts += 1
            body = json.loads(req.content)
            history.append(
                {
                    "id": "msg-committed-before-crash",
                    "date": "2026-12-30T12:00:00Z",
                    "message_type": "user_message",
                    "content": body["messages"][0]["content"],
                    "otid": body["messages"][0]["otid"],
                }
            )
            raise httpx.ReadTimeout("Simulated mid-step socket drop")
        if req.method == "GET":
            # Simulate reconcile also failing before process dies on first run
            raise httpx.ConnectError("Network down during crash")
        return httpx.Response(404)

    g1 = TurnGuard(_make_letta(crash_handler), db_file, max_attempts=1)
    with pytest.raises(APIConnectionError):
        g1.send_turn("agent-1", "crash-turn-1", "Update customer tier")
    assert posts == 1

    # Process restarts with healthy network: must reconcile via GET without issuing a 2nd POST!
    def recovered_handler(req: httpx.Request) -> httpx.Response:
        nonlocal posts
        if req.method == "POST":
            posts += 1
            return httpx.Response(200, json=_ok_turn_body())
        if req.method == "GET":
            return httpx.Response(200, json=history)
        return httpx.Response(404)

    g2 = TurnGuard(_make_letta(recovered_handler), db_file, max_attempts=3)
    res = g2.send_turn("agent-1", "crash-turn-1", "Update customer tier")
    assert res.status == "reconciled_remote"
    assert res.remote_message_id == "msg-committed-before-crash"
    assert posts == 1


def test_409_active_run_without_pending_approval_reraises_immediately(tmp_path: Path) -> None:
    """A 409 conflict with no pending approvals in history must not loop or invent approvals."""
    posts = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal posts
        if req.method == "POST":
            posts += 1
            return httpx.Response(409, json={"detail": "Conversation is busy: active run"})
        if req.method == "GET":
            return httpx.Response(200, json=[])
        return httpx.Response(404)

    guard = TurnGuard(_make_letta(handler, max_retries=2), tmp_path / "outbox.db")
    with pytest.raises(ConflictError):
        guard.send_turn("agent-1", "busy-1", "Hello", on_pending_approval="deny_stale")
    assert posts == 1


def test_400_client_error_does_not_retry(tmp_path: Path) -> None:
    """Deterministic 4xx errors fail immediately after 1 attempt."""
    posts = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal posts
        posts += 1
        return httpx.Response(422, json={"detail": "Validation error"})

    guard = TurnGuard(_make_letta(handler), tmp_path / "outbox.db", max_attempts=3)
    with pytest.raises(Exception):
        guard.send_turn("agent-1", "bad-1", "Hello")
    assert posts == 1


def test_exhausted_503_raises_delivery_uncertain_with_backoff(tmp_path: Path) -> None:
    """Persistent 503 with empty history exhausts max_attempts, sleeps with backoff, and raises DeliveryUncertainError."""
    posts = 0
    sleeps: list[float] = []

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal posts
        if req.method == "POST":
            posts += 1
            return httpx.Response(503, json={"detail": "Service unavailable"})
        if req.method == "GET":
            return httpx.Response(200, json=[])
        return httpx.Response(404)

    guard = TurnGuard(
        _make_letta(handler),
        tmp_path / "outbox.db",
        max_attempts=3,
        backoff_seconds=0.25,
        sleep_fn=sleeps.append,
    )
    with pytest.raises(DeliveryUncertainError):
        guard.send_turn("agent-1", "down-1", "Hello")
    assert posts == 3
    assert sleeps == [0.25, 0.5]


def test_find_unresolved_approvals_ignores_resolved_entries() -> None:
    now = datetime(2026, 12, 30, 12, 0, 0, tzinfo=timezone.utc)
    messages = [
        {
            "id": "apr-done",
            "date": "2026-12-30T11:00:00Z",
            "message_type": "approval_request_message",
            "tool_call": {"tool_call_id": "tc-done"},
        },
        {
            "id": "resp-done",
            "date": "2026-12-30T11:01:00Z",
            "message_type": "approval_response_message",
            "approval_request_id": "apr-done",
            "approve": True,
        },
        {
            "id": "apr-open",
            "date": "2026-12-30T11:50:00Z",
            "message_type": "approval_request_message",
            "tool_calls": [{"tool_call_id": "tc-open-1"}, {"tool_call_id": "tc-open-2"}],
        },
    ]
    unresolved = find_unresolved_approvals(messages, now=now)
    assert len(unresolved) == 1
    assert unresolved[0].approval_request_id == "apr-open"
    assert unresolved[0].tool_call_ids == ("tc-open-1", "tc-open-2")
    assert unresolved[0].age_seconds == pytest.approx(600.0)


def test_validation_guards_and_deterministic_otid(tmp_path: Path) -> None:
    assert deterministic_otid("turn", "a1", "k1") == deterministic_otid("turn", "a1", "k1")
    assert deterministic_otid("turn", "a1", "k1") != deterministic_otid("turn", "a1", "k2")
    assert deterministic_otid("turn", "a1", "k1") != deterministic_otid("turn", "a2", "k1")

    with pytest.raises(ValueError):
        deterministic_otid("turn", "", "k1")
    with pytest.raises(ValueError):
        deterministic_otid("turn", "a1", "  ")
    with pytest.raises(ValueError):
        TurnGuard(object(), tmp_path / "x.db", max_attempts=0)
    with pytest.raises(ValueError):
        TurnGuard(object(), tmp_path / "x.db", reconcile_limit=0)
    with pytest.raises(ValueError):
        TurnGuard(object(), tmp_path / "x.db", backoff_seconds=-1.0)

    guard = TurnGuard(object(), tmp_path / "x.db")
    with pytest.raises(ValueError):
        guard.send_turn("agent-1", "k1", "   ")
    with pytest.raises(ValueError):
        guard.send_turn("agent-1", "k1", "hi", on_pending_approval="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        guard.recover_pending_approvals("agent-1", stale_after_seconds=-5.0)
    with pytest.raises(ValueError):
        guard.submit_approval("agent-1", "", approve=True)


def test_cli_status_prints_valid_json(tmp_path: Path) -> None:
    db_file = tmp_path / "cli.db"

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_ok_turn_body())

    guard = TurnGuard(_make_letta(handler), db_file)
    guard.send_turn("agent-1", "cli-k1", "Hello CLI")

    proc = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("letta_turn_guard.py")), "status", "--db", str(db_file)],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    assert data["turns_total"] == 1
    assert data["turns_committed"] == 1
    assert data["turns"][0]["turn_key"] == "cli-k1"


def test_raw_letta_client_repro_502_duplicates_and_409_storm() -> None:
    """Prove the baseline failure mode directly on real letta-client 1.12.1."""
    posts_502: list[dict[str, Any]] = []

    def handler_502(req: httpx.Request) -> httpx.Response:
        posts_502.append(
            {
                "headers": dict(req.headers),
                "body": json.loads(req.content),
            }
        )
        if len(posts_502) < 3:
            return httpx.Response(502, json={"detail": "Bad Gateway after commit"})
        return httpx.Response(200, json=_ok_turn_body())

    raw = _make_letta(handler_502, max_retries=2)
    raw.agents.messages.create(agent_id="agent-1", input="Refund invoice #42")
    assert len(posts_502) == 3
    assert not any("idempotency" in k.lower() for k in posts_502[0]["headers"])
    assert "otid" not in json.dumps(posts_502[0]["body"])

    posts_409: list[str] = []

    def handler_409(req: httpx.Request) -> httpx.Response:
        posts_409.append(str(req.url))
        return httpx.Response(
            409,
            json={"detail": "CONFLICT: PENDING_APPROVAL waiting for tool call"},
        )

    raw_409 = _make_letta(handler_409, max_retries=2)
    with pytest.raises(ConflictError):
        raw_409.agents.messages.create(agent_id="agent-1", input="Status update?")
    assert len(posts_409) == 3
