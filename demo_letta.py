"""Runnable before/after demo against real letta-client 1.12.1 (offline MockTransport)."""

from __future__ import annotations

import json
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
from letta_client import ConflictError, Letta

from letta_turn_guard import TurnGuard


def _ok_body(otid: str | None = None, msg_id: str = "msg-done") -> dict:
    msg = {
        "id": msg_id,
        "date": "2026-12-30T12:00:00Z",
        "message_type": "assistant_message",
        "content": "Completed.",
    }
    if otid:
        msg["otid"] = otid
    return {
        "messages": [msg],
        "stop_reason": {"stop_reason": "end_turn"},
        "usage": {
            "completion_tokens": 4,
            "prompt_tokens": 12,
            "step_count": 1,
            "total_tokens": 16,
        },
    }


def main() -> int:
    print("=== Scenario 1: 502 after server commits turn ===")
    raw_posts = 0

    def raw_502_handler(req: httpx.Request) -> httpx.Response:
        nonlocal raw_posts
        raw_posts += 1
        if raw_posts < 3:
            return httpx.Response(502, json={"detail": "Bad Gateway after server committed turn"})
        return httpx.Response(200, json=_ok_body())

    raw_client = Letta(
        api_key="demo",
        base_url="http://mock.letta.local",
        http_client=httpx.Client(transport=httpx.MockTransport(raw_502_handler)),
    )
    raw_client.agents.messages.create(agent_id="agent-demo", input="Refund invoice #42")
    print(f"BEFORE (raw letta-client): POST count = {raw_posts} (3 duplicate turns injected, no otid)")

    guarded_posts = 0
    history: list[dict] = []

    def guarded_502_handler(req: httpx.Request) -> httpx.Response:
        nonlocal guarded_posts
        if req.method == "POST":
            guarded_posts += 1
            body = json.loads(req.content)
            otid = body["messages"][0]["otid"]
            history.append(
                {
                    "id": "msg-committed-42",
                    "date": "2026-12-30T12:00:01Z",
                    "message_type": "user_message",
                    "content": body["messages"][0]["content"],
                    "otid": otid,
                }
            )
            return httpx.Response(502, json={"detail": "Bad Gateway after server committed turn"})
        return httpx.Response(200, json=history)

    with tempfile.TemporaryDirectory(prefix="ltg_demo_") as td:
        db = Path(td) / "outbox.db"
        g_client = Letta(
            api_key="demo",
            base_url="http://mock.letta.local",
            http_client=httpx.Client(transport=httpx.MockTransport(guarded_502_handler)),
        )
        guard = TurnGuard(g_client, db)
        res = guard.send_turn("agent-demo", "refund-42", "Refund invoice #42")
        print(
            f"AFTER  (TurnGuard):        POST count = {guarded_posts}, status = {res.status}, "
            f"reconciled_id = {res.remote_message_id}"
        )
        assert guarded_posts == 1 and res.status == "reconciled_remote"

    print("\n=== Scenario 2: 409 PENDING_APPROVAL after earlier client disconnect ===")
    raw_409_posts = 0

    def raw_409_handler(req: httpx.Request) -> httpx.Response:
        nonlocal raw_409_posts
        raw_409_posts += 1
        return httpx.Response(409, json={"detail": "CONFLICT: PENDING_APPROVAL"})

    raw_409_client = Letta(
        api_key="demo",
        base_url="http://mock.letta.local",
        http_client=httpx.Client(transport=httpx.MockTransport(raw_409_handler)),
    )
    try:
        raw_409_client.agents.messages.create(agent_id="agent-demo", input="Next step")
    except ConflictError:
        print(f"BEFORE (raw letta-client): POST count = {raw_409_posts} (blind 409 retries, then ConflictError)")

    now = datetime(2026, 12, 30, 12, 0, 0, tzinfo=timezone.utc)
    blocked = True
    apr_history = [
        {
            "id": "msg-orphan-apr-1",
            "date": (now - timedelta(minutes=20)).isoformat(),
            "message_type": "approval_request_message",
            "tool_calls": [{"name": "run_sql", "arguments": "{}", "tool_call_id": "tc-sql-1"}],
        }
    ]

    def guarded_409_handler(req: httpx.Request) -> httpx.Response:
        nonlocal blocked
        if req.method == "GET":
            return httpx.Response(200, json=apr_history)
        body = json.loads(req.content)
        first = body["messages"][0]
        if first.get("type") == "approval":
            blocked = False
            apr_history.append(
                {
                    "id": "msg-orphan-denied-1",
                    "date": now.isoformat(),
                    "message_type": "approval_response_message",
                    "approval_request_id": first["approval_request_id"],
                    "approve": False,
                    "otid": first["otid"],
                }
            )
            return httpx.Response(200, json=_ok_body(otid=first["otid"], msg_id="msg-orphan-denied-1"))
        if blocked:
            return httpx.Response(409, json={"detail": "CONFLICT: PENDING_APPROVAL"})
        return httpx.Response(200, json=_ok_body(otid=first["otid"], msg_id="msg-turn-2"))

    with tempfile.TemporaryDirectory(prefix="ltg_demo2_") as td:
        db2 = Path(td) / "outbox2.db"
        g2_client = Letta(
            api_key="demo",
            base_url="http://mock.letta.local",
            http_client=httpx.Client(transport=httpx.MockTransport(guarded_409_handler)),
        )
        guard2 = TurnGuard(g2_client, db2, clock_fn=lambda: now)
        res2 = guard2.send_turn(
            "agent-demo",
            "next-step-2",
            "Next step",
            on_pending_approval="deny_stale",
            stale_after_seconds=300.0,
        )
        print(
            f"AFTER  (TurnGuard):        status = {res2.status}, "
            f"recovered_approvals = {res2.recovered_approvals}, message_id = {res2.remote_message_id}"
        )
        assert res2.status == "sent" and res2.recovered_approvals == ("msg-orphan-apr-1",)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
