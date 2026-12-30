"""What happens to one refund when the reply is lost: the plain letta-client, then the same client behind TurnGuard.

    python demo_letta.py

Offline. The client is the real letta-client. The server is a small stand-in that stores the user message
when the first step ends, which is what the source of Letta 0.16.8 does.
"""

from __future__ import annotations

import json
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
from letta_client import ConflictError, Letta, __version__

from letta_turn_guard import ApprovalConflictError, DeliveryUncertainError, TurnGuard

AGENT = "agent-demo"


class StandIn:
    """Loses every reply. Runs every turn it receives."""

    def __init__(self):
        self.now = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
        self.history = [{"id": "message-0", "message_type": "system_message", "content": "."}]
        self.running, self.posts = [], 0

    def finish_first_steps(self):
        for message in self.running:
            self.history.append({"id": f"message-{len(self.history)}", "message_type": "user_message", **message})
        self.running = []

    def sleep(self, seconds):
        self.now += timedelta(seconds=seconds)

    def refunds(self):
        return sum(m["content"] == "Refund invoice 42" for m in self.history)

    def __call__(self, request):
        if request.method == "POST":
            self.posts += 1
            sent = json.loads(request.content)
            message = (sent.get("messages") or [{"content": sent.get("input")}])[0]
            self.running.append({"content": message["content"], "otid": message.get("otid")})
            return httpx.Response(504, json={"detail": "gateway timeout"}, headers={"retry-after-ms": "1"})
        if "/runs" in request.url.path:
            return httpx.Response(200, json=[{"id": "run-1", "agent_id": AGENT}] if self.running else [])
        items = self.history
        if "after" in request.url.params:
            items = items[[m["id"] for m in items].index(request.url.params["after"]) + 1 :]
        return httpx.Response(200, json=items[::-1] if request.url.params["order"] == "desc" else items)


def connect(server):
    http = httpx.Client(transport=httpx.MockTransport(server))
    return Letta(api_key="demo", base_url="http://letta.demo", http_client=http)


def lost_reply(folder: Path) -> None:
    print("The reply to one refund is lost, and the agent is still working")
    server = StandIn()
    try:
        connect(server).agents.messages.create(agent_id=AGENT, input="Refund invoice 42")
    except Exception:
        pass
    server.finish_first_steps()
    print(f"  letta-client alone     {server.posts} requests, {server.refunds()} refund turns in the agent's memory")
    assert server.refunds() == 3

    server = StandIn()

    def send():
        guard = TurnGuard(connect(server), folder / "turns.db", sleep_fn=server.sleep, clock_fn=lambda: server.now)
        return guard.send_turn(AGENT, "refund-42", "Refund invoice 42").status

    try:
        send()
    except DeliveryUncertainError:
        print(f"  with TurnGuard         {server.posts} request, then DeliveryUncertainError: not sending again")
    server.finish_first_steps()
    status = send()
    print(f"  the same call later    {server.posts} request, {server.refunds()} refund turn, status {status}")
    assert (server.posts, server.refunds(), status) == (1, 1, "reconciled_remote")


def blocked_agent() -> None:
    print("The agent waits for an approval")
    posts = []

    def server(request):
        posts.append(request)
        return httpx.Response(409, json={"detail": {"code": "PENDING_APPROVAL"}}, headers={"retry-after-ms": "1"})

    try:
        connect(server).agents.messages.create(agent_id=AGENT, input="Next step")
    except ConflictError:
        print(f"  letta-client alone     {len(posts)} requests that cannot succeed, then ConflictError")
    assert len(posts) == 3


def denied_by_somebody_else(folder: Path) -> None:
    print("A colleague has denied a payment, and we approve it")

    def server(request):
        call = {"name": "pay", "arguments": "{}", "tool_call_id": "call-1"}
        answer = {"type": "approval", "tool_call_id": "call-1", "approve": False}
        history = [
            {"id": "message-1", "message_type": "approval_request_message", "tool_call": call, "tool_calls": [call]},
            {"id": "message-2", "message_type": "approval_response_message", "approval_request_id": "message-1", "approvals": [answer]},
        ]
        return httpx.Response(200, json=history[1:] if "after" in request.url.params else history)

    guard = TurnGuard(connect(server), folder / "approvals.db")
    try:
        guard.submit_approval(AGENT, "message-1", approve=True, tool_call_ids=["call-1"])
    except ApprovalConflictError as exc:
        print(f"  with TurnGuard         ApprovalConflictError: we asked for {exc.requested}, Letta has {exc.remote}")
    else:
        raise AssertionError("a denied payment was reported as approved")


if __name__ == "__main__":
    print(f"letta-client {__version__}, local stand-in for the server\n")
    with tempfile.TemporaryDirectory(prefix="demo_") as tmp:
        lost_reply(Path(tmp))
        blocked_agent()
        denied_by_somebody_else(Path(tmp))
