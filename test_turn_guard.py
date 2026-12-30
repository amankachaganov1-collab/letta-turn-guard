"""Tests on the real letta-client. Only the network is replaced: FakeLetta answers like the server 0.16.8 source reads.

What it copies from the server: the user message is stored when the first step ends, not when the request
arrives; an approval answer keeps no otid; an approval that is already settled gets a 200 whatever it says.
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest
from letta_client import APIConnectionError, BadRequestError, ConflictError, Letta, RateLimitError, UnprocessableEntityError

import letta_turn_guard
from letta_turn_guard import (
    ApprovalConflictError,
    DeliveryUncertainError,
    PayloadMismatchError,
    PendingApprovalError,
    TurnGuard,
    TurnGuardError,
    deterministic_otid,
    find_unresolved_approvals,
)

AGENT = "agent-1"
START = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)


class Clock:
    def __init__(self):
        self.now, self.sleeps, self.on_sleep = START, [], None

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += timedelta(seconds=seconds)
        if self.on_sleep:
            self.on_sleep()


class FakeLetta:
    def __init__(self):
        self.clock = Clock()
        self.history = [{"id": "message-system", "message_type": "system_message", "content": "You are an agent."}]
        self.posts, self.active, self.script = [], False, []
        self.messages_down = self.runs_down = False
        self.after_messages_read = None

    def add(self, **msg):
        msg.setdefault("id", f"message-{len(self.history)}")
        msg.setdefault("date", self.clock.now.isoformat())
        self.history.append(msg)
        return msg["id"]

    def save(self, message):
        """The first step has ended: the user message and the agent's answer are stored."""
        self.add(message_type="user_message", content=message["content"], otid=message["otid"])
        self.add(message_type="assistant_message", content="Done.")

    def request_approval(self, *tool_ids, request_id="message-request", age=0):
        calls = [{"name": "pay", "arguments": "{}", "tool_call_id": t} for t in tool_ids]
        date = (self.clock.now - timedelta(seconds=age)).isoformat()
        return self.add(id=request_id, message_type="approval_request_message", tool_call=calls[0], tool_calls=calls, date=date)

    def answer(self, *votes, request_id="message-request"):
        """votes: (tool_call_id, approve) pairs."""
        self.add(message_type="approval_response_message", approval_request_id=request_id, approve=votes[0][1],
                 approvals=[{"type": "approval", "tool_call_id": t, "approve": a} for t, a in votes])

    @staticmethod
    def ok():
        return httpx.Response(200, json={
            "messages": [{"id": "message-reply", "date": START.isoformat(), "message_type": "assistant_message", "content": "ok"}],
            "stop_reason": {"stop_reason": "end_turn"},
            "usage": {"completion_tokens": 1, "prompt_tokens": 1, "step_count": 1, "total_tokens": 2},
        })

    def normal(self, message, _request):
        if message.get("type") == "approval":
            self.answer(*[(a["tool_call_id"], a["approve"]) for a in message["approvals"]], request_id=message["approval_request_id"])
        else:
            self.save(message)
        return self.ok()

    def __call__(self, request):
        if request.method == "POST":
            message = json.loads(request.content)["messages"][0]
            self.posts.append(message)
            step = self.script.pop(0) if self.script else self.normal
            return step(message, request)
        if request.url.path.startswith("/v1/runs"):
            assert request.url.params["agent_id"] == AGENT and request.url.params["active"] == "true"
            if self.runs_down:
                return httpx.Response(403, json={"detail": "no"})
            return httpx.Response(200, json=[{"id": "run-1", "agent_id": AGENT}] if self.active else [])
        if self.messages_down:
            return httpx.Response(403, json={"detail": "no"})
        query, items = request.url.params, list(self.history)
        if "after" in query:
            ids = [m["id"] for m in items]
            items = items[ids.index(query["after"]) + 1 :]
        if query.get("order") == "desc":
            items.reverse()
        response = httpx.Response(200, json=items[: int(query["limit"])])
        if self.after_messages_read:
            self.after_messages_read()
        return response


def lost(message, request):
    raise httpx.ReadTimeout("read timed out", request=request)


def fails(status, body="error"):
    return lambda message, request: httpx.Response(status, json={"detail": body})


def blocked_by(request_id):
    return fails(409, {"code": "PENDING_APPROVAL", "message": "waiting", "pending_request_id": request_id})


@pytest.fixture
def server():
    return FakeLetta()


@pytest.fixture
def new_guard(server, tmp_path):
    def make(**options):
        http = httpx.Client(transport=httpx.MockTransport(server))
        client = Letta(api_key="test", base_url="http://letta.test", http_client=http)
        return TurnGuard(client, tmp_path / "turns.db", sleep_fn=server.clock.sleep, clock_fn=server.clock, **options)

    return make


def status_of(guard, kind="turn"):
    with letta_turn_guard._connect(guard.db_path) as conn:
        return conn.execute("SELECT status FROM outbox WHERE kind = ?", (kind,)).fetchone()[0]


# --- the problem, without the guard ---------------------------------------------------------------


@pytest.mark.parametrize("status", [502, 409])
def test_plain_client_sends_three_times_and_no_key(status):
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(status, json={"detail": "x"}, headers={"retry-after-ms": "1"})

    client = Letta(api_key="t", base_url="http://letta.test", http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    with pytest.raises(Exception):
        client.agents.messages.create(agent_id=AGENT, input="Refund invoice 42")
    assert len(seen) == 3
    assert not any("idempotency" in name.lower() for name in seen[0].headers)
    assert "otid" not in seen[0].content.decode()


# --- lost replies ---------------------------------------------------------------------------------


@pytest.mark.parametrize("failure", [lost, fails(502), fails(408), fails(504)])
def test_lost_reply_but_the_turn_is_in_the_history(server, new_guard, failure):
    def step(message, request):
        server.save(message)
        return failure(message, request)

    server.script = [step]
    result = new_guard().send_turn(AGENT, "refund-42", "Refund invoice 42")
    assert (result.status, result.attempts, len(server.posts)) == ("reconciled_remote", 1, 1)
    assert result.remote_message_id == server.history[1]["id"]
    assert server.posts[0] == {"role": "user", "content": "Refund invoice 42", "otid": deterministic_otid(AGENT, "refund-42")}


def test_first_step_ends_while_we_wait(server, new_guard):
    server.script = [lost]
    server.clock.on_sleep = lambda: len(server.clock.sleeps) == 4 and server.save(server.posts[0])
    result = new_guard().send_turn(AGENT, "k", "Refund")
    assert (result.status, len(server.posts), server.clock.sleeps) == ("reconciled_remote", 1, [2.0] * 4)


@pytest.mark.parametrize("failure", [lost, fails(500), fails(502), fails(504), fails(408)])
def test_first_step_still_running_is_not_sent_again(server, new_guard, failure):
    server.script = [failure]
    with pytest.raises(DeliveryUncertainError) as first:
        new_guard().send_turn(AGENT, "k", "Refund")
    assert first.value.retry_after_seconds == 900
    assert sum(server.clock.sleeps) == 30
    server.clock.now += timedelta(seconds=600)
    with pytest.raises(DeliveryUncertainError) as second:
        new_guard().send_turn(AGENT, "k", "Refund")
    assert 0 < second.value.retry_after_seconds < 300
    assert len(server.posts) == 1
    server.save(server.posts[0])
    assert new_guard().send_turn(AGENT, "k", "Refund").status == "reconciled_remote"
    assert len(server.posts) == 1


def test_sent_again_only_after_settling_with_an_idle_agent(server, new_guard):
    server.script = [lost]
    with pytest.raises(DeliveryUncertainError):
        new_guard().send_turn(AGENT, "k", "Refund")
    server.clock.now += timedelta(seconds=901)
    result = new_guard().send_turn(AGENT, "k", "Refund")
    assert (result.status, result.attempts, len(server.posts)) == ("sent", 2, 2)
    assert server.posts[0] == server.posts[1]


@pytest.mark.parametrize("trouble", ["active", "runs_down", "messages_down"])
def test_after_settling_any_doubt_still_blocks(server, new_guard, trouble):
    server.script = [lost]
    with pytest.raises(DeliveryUncertainError):
        new_guard().send_turn(AGENT, "k", "Refund")
    server.clock.now += timedelta(hours=5)
    setattr(server, trouble, True)
    with pytest.raises(DeliveryUncertainError):
        new_guard().send_turn(AGENT, "k", "Refund")
    assert len(server.posts) == 1


def test_run_that_ends_between_the_two_checks(server, new_guard):
    server.script = [lost]
    with pytest.raises(DeliveryUncertainError):
        new_guard().send_turn(AGENT, "k", "Refund")
    server.clock.now += timedelta(hours=5)
    server.active = True

    def finish():
        if server.active:
            server.active = False
            server.save(server.posts[0])

    server.after_messages_read = finish
    with pytest.raises(DeliveryUncertainError):
        new_guard().send_turn(AGENT, "k", "Refund")
    assert new_guard().send_turn(AGENT, "k", "Refund").status == "reconciled_remote"
    assert len(server.posts) == 1


def test_process_dies_while_waiting_for_the_reply(server, new_guard):
    def die(message, request):
        raise KeyboardInterrupt

    server.script = [die]
    with pytest.raises(KeyboardInterrupt):
        new_guard().send_turn(AGENT, "k", "Refund")
    with pytest.raises(DeliveryUncertainError):
        new_guard().send_turn(AGENT, "k", "Refund")
    server.save(server.posts[0])
    assert new_guard().send_turn(AGENT, "k", "Refund").status == "reconciled_remote"
    assert len(server.posts) == 1


def test_turn_is_found_far_back_in_a_busy_history(server, new_guard):
    for i in range(130):
        server.add(message_type="assistant_message", content="old")

    def step(message, request):
        for i in range(150):
            server.add(message_type="assistant_message", content="another conversation")
        server.save(message)
        for i in range(150):
            server.add(message_type="assistant_message", content="step")
        return lost(message, request)

    server.script = [step]
    assert new_guard().send_turn(AGENT, "k", "Refund").status == "reconciled_remote"


def test_history_too_long_to_read_is_not_an_empty_history(server, new_guard):
    def step(message, request):
        for i in range(60):
            server.add(message_type="assistant_message", content="step")
        return lost(message, request)

    server.script = [step]
    with pytest.raises(DeliveryUncertainError):
        new_guard(max_scan=50).send_turn(AGENT, "k", "Refund")
    server.clock.now += timedelta(hours=5)
    with pytest.raises(DeliveryUncertainError):
        new_guard(max_scan=50).send_turn(AGENT, "k", "Refund")
    assert len(server.posts) == 1


# --- requests that certainly did not arrive -------------------------------------------------------


@pytest.mark.parametrize("error", [httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout])
def test_no_connection_is_retried_with_backoff(server, new_guard, error):
    def refuse(message, request):
        raise error("no", request=request)

    server.script = [refuse, refuse]
    result = new_guard().send_turn(AGENT, "k", "Refund")
    assert (result.status, result.attempts, server.clock.sleeps) == ("sent", 3, [0.5, 1.0])


def test_no_connection_at_all_raises_the_sdk_error_and_can_be_repeated(server, new_guard):
    def refuse(message, request):
        raise httpx.ConnectError("refused", request=request)

    server.script = [refuse] * 3
    with pytest.raises(APIConnectionError):
        new_guard().send_turn(AGENT, "k", "Refund")
    assert len(server.posts) == 3
    assert new_guard().send_turn(AGENT, "k", "Refund").status == "sent"


def test_rate_limit_is_retried(server, new_guard):
    server.script = [fails(429)]
    assert new_guard().send_turn(AGENT, "k", "Refund").attempts == 2
    server.script = [fails(429)] * 2
    with pytest.raises(RateLimitError):
        new_guard(max_attempts=2).send_turn(AGENT, "k2", "Refund")


def test_refused_turn_is_not_retried_but_may_be_sent_later(server, new_guard):
    server.script = [fails(422)]
    with pytest.raises(UnprocessableEntityError):
        new_guard().send_turn(AGENT, "k", "Refund")
    assert (len(server.posts), server.clock.sleeps) == (1, [])
    assert new_guard().send_turn(AGENT, "k", "Refund").status == "sent"


def test_error_in_a_later_step_does_not_hide_a_saved_turn(server, new_guard):
    def step(message, request):
        server.save(message)
        return httpx.Response(400, json={"detail": "context window exceeded in step 3"})

    server.script = [step]
    result = new_guard().send_turn(AGENT, "k", "Refund")
    assert (result.status, len(server.posts)) == ("reconciled_remote", 1)


def test_refused_and_history_unreadable_is_uncertain(server, new_guard):
    def step(message, request):
        server.messages_down = True
        return httpx.Response(400, json={"detail": "bad"})

    server.script = [step]
    with pytest.raises(DeliveryUncertainError):
        new_guard().send_turn(AGENT, "k", "Refund")
    server.messages_down = False
    with pytest.raises(DeliveryUncertainError):
        new_guard().send_turn(AGENT, "k", "Refund")
    assert len(server.posts) == 1


def test_nothing_is_sent_when_the_history_cannot_be_read_first(server, new_guard):
    server.messages_down = True
    with pytest.raises(Exception):
        new_guard().send_turn(AGENT, "k", "Refund")
    assert server.posts == []


# --- workers and local record ---------------------------------------------------------------------


def test_second_worker_while_the_first_is_waiting(server, new_guard):
    second = []

    def step(message, request):
        with pytest.raises(DeliveryUncertainError) as err:
            new_guard().send_turn(AGENT, "k", "Refund")
        second.append(err.value)
        server.save(message)
        return server.ok()

    server.script = [step]
    assert new_guard().send_turn(AGENT, "k", "Refund").status == "sent"
    assert (len(second), len(server.posts)) == (1, 1)


def test_two_workers_that_saw_the_same_unsent_turn(server, new_guard, monkeypatch):
    slow, fast = new_guard(), new_guard()
    claim = slow._claim

    def late_claim(*args):
        fast.send_turn(AGENT, "k", "Refund")
        return claim(*args)

    monkeypatch.setattr(slow, "_claim", late_claim)
    with pytest.raises(DeliveryUncertainError):
        slow.send_turn(AGENT, "k", "Refund")
    assert len(server.posts) == 1
    assert new_guard().send_turn(AGENT, "k", "Refund").status == "replayed_local"


def test_late_worker_does_not_move_the_starting_point(server, new_guard, monkeypatch):
    slow, fast = new_guard(), new_guard(confirm_wait_seconds=0)
    newest = slow._newest_message_id

    def late(agent_id):
        server.script = [lost]
        with pytest.raises(DeliveryUncertainError):
            fast.send_turn(AGENT, "k", "Refund")
        server.save(server.posts[0])
        return newest(agent_id)

    monkeypatch.setattr(slow, "_newest_message_id", late)
    assert slow.send_turn(AGENT, "k", "Refund").status == "reconciled_remote"
    assert len(server.posts) == 1


def test_finished_turn_is_answered_from_the_local_record(server, new_guard):
    first = new_guard().send_turn(AGENT, "k", "Refund")
    server.messages_down = server.runs_down = True
    again = new_guard().send_turn(AGENT, "k", "Refund")
    assert (first.status, again.status, len(server.posts)) == ("sent", "replayed_local", 1)
    assert first.response.messages[0].content == "ok"


def test_same_key_with_other_content(server, new_guard):
    guard = new_guard()
    guard.send_turn(AGENT, "k", "Pay 10", extra_create_kwargs={"max_steps": 3, "timeout": 5})
    guard.send_turn(AGENT, "k", "Pay 10", extra_create_kwargs={"max_steps": 3, "timeout": 50})
    for args, extra in ((("Pay 999",), {"max_steps": 3}), (("Pay 10",), {"max_steps": 4})):
        with pytest.raises(PayloadMismatchError):
            guard.send_turn(AGENT, "k", *args, extra_create_kwargs=extra)
    with pytest.raises(PayloadMismatchError):
        guard.send_turn(AGENT, "k", "Pay 10", role="system", extra_create_kwargs={"max_steps": 3})


def test_mark_not_delivered_is_a_human_decision(server, new_guard):
    guard = new_guard()
    server.script = [lost]
    with pytest.raises(DeliveryUncertainError):
        guard.send_turn(AGENT, "k", "Refund")
    guard.mark_not_delivered(AGENT, "k")
    assert guard.send_turn(AGENT, "k", "Refund").status == "sent"
    for key in ("k", "never-seen"):
        with pytest.raises(TurnGuardError):
            guard.mark_not_delivered(AGENT, key)
    assert status_of(guard) == "COMMITTED"


# --- a turn that is blocked by an approval --------------------------------------------------------


def test_blocked_turn_fails_after_one_request(server, new_guard):
    server.request_approval("call-1", age=9000)
    server.script = [blocked_by("message-request")]
    with pytest.raises(PendingApprovalError) as err:
        new_guard().send_turn(AGENT, "k", "Continue")
    assert len(server.posts) == 1
    pending = err.value.pending[0]
    assert (pending.approval_request_id, pending.tool_call_ids, pending.age_seconds) == ("message-request", ("call-1",), 9000)


def test_stale_request_is_denied_once_and_the_turn_goes_through(server, new_guard):
    server.request_approval("call-1", "call-2", age=9000)
    server.script = [blocked_by("message-request")]
    result = new_guard().send_turn(AGENT, "k", "Continue", on_pending_approval="deny_stale")
    assert (result.status, result.recovered_approvals, len(server.posts)) == ("sent", ("message-request",), 3)
    denial = server.posts[1]
    assert denial["approve"] is False
    assert [(a["tool_call_id"], a["approve"]) for a in denial["approvals"]] == [("call-1", False), ("call-2", False)]


def test_only_the_request_that_letta_names_is_denied(server, new_guard):
    server.request_approval("call-old", request_id="message-old", age=99000)
    server.request_approval("call-new", request_id="message-new", age=9000)
    server.script = [blocked_by("message-old")]
    new_guard().send_turn(AGENT, "k", "Continue", on_pending_approval="deny_stale")
    assert [p["approval_request_id"] for p in server.posts if p.get("type") == "approval"] == ["message-old"]


@pytest.mark.parametrize("age, named", [(3500, "message-request"), (9000, "message-not-in-history")])
def test_fresh_or_undated_request_is_never_denied(server, new_guard, age, named):
    server.request_approval("call-1", age=age)
    server.script = [blocked_by(named)]
    with pytest.raises(PendingApprovalError) as err:
        new_guard().send_turn(AGENT, "k", "Continue", on_pending_approval="deny_stale")
    assert len(server.posts) == 1
    assert err.value.pending[0].approval_request_id == named


def test_only_one_denial_per_turn(server, new_guard):
    server.request_approval("call-1", age=9000)

    def denied_and_blocked_by_another(message, request):
        server.request_approval("call-2", request_id="message-second", age=9000)
        return server.normal(message, request)

    server.script = [blocked_by("message-request"), denied_and_blocked_by_another, blocked_by("message-second")]
    with pytest.raises(PendingApprovalError):
        new_guard().send_turn(AGENT, "k", "Continue", on_pending_approval="deny_stale")
    assert len(server.posts) == 3


def test_busy_agent_is_not_mistaken_for_an_approval(server, new_guard):
    server.request_approval("call-1", age=9000)
    server.script = [fails(409, "CONVERSATION_BUSY")]
    with pytest.raises(ConflictError):
        new_guard().send_turn(AGENT, "k", "Hello", on_pending_approval="deny_stale")
    assert len(server.posts) == 1


# --- approval answers -----------------------------------------------------------------------------


def approve(guard, decision=True, ids=("call-1",), **options):
    return guard.submit_approval(AGENT, "message-request", approve=decision, tool_call_ids=ids, **options)


def test_approval_is_sent_once_and_cannot_be_flipped(server, new_guard):
    server.request_approval("call-1")
    guard = new_guard()
    assert approve(guard, reason="ok").status == "sent"
    assert server.posts[0]["reason"] == server.posts[0]["approvals"][0]["reason"] == "ok"
    assert approve(guard).status == "replayed_local"
    with pytest.raises(PayloadMismatchError):
        approve(guard, decision=False)
    assert len(server.posts) == 1


def test_somebody_else_denied_before_us(server, new_guard):
    server.request_approval("call-1")
    server.answer(("call-1", False))
    for _ in range(2):
        with pytest.raises(ApprovalConflictError) as err:
            approve(new_guard())
        assert (err.value.requested, err.value.remote) == ("approved", "denied")
    assert server.posts == []


def test_somebody_else_denied_while_we_were_sending(server, new_guard):
    server.request_approval("call-1")

    def step(message, request):
        server.answer(("call-1", False))
        return server.ok()  # Letta answers 200 here, whatever we asked for

    server.script = [step]
    guard = new_guard()
    with pytest.raises(ApprovalConflictError):
        approve(guard)
    assert status_of(guard, "approval") == "CONFLICT"


def test_first_answer_counts(server, new_guard):
    server.request_approval("call-1")
    server.answer(("call-1", False))
    server.answer(("call-1", True))
    with pytest.raises(ApprovalConflictError):
        approve(new_guard())


def test_same_decision_by_somebody_else_is_enough(server, new_guard):
    server.request_approval("call-1")
    server.answer(("call-1", True))
    assert approve(new_guard()).status == "reconciled_remote"
    assert server.posts == []


@pytest.mark.parametrize("request_id", ["message-request", None])
def test_lost_reply_to_an_approval(server, new_guard, request_id):
    server.request_approval("call-1")

    def step(message, request):
        server.answer(("call-1", True), request_id=request_id)
        return lost(message, request)

    server.script = [step]
    assert approve(new_guard()).status == "reconciled_remote"
    assert len(server.posts) == 1


@pytest.mark.parametrize("votes", [[("call-1", True), ("call-2", False)], [("call-1", True), ("call-2", None)]])
def test_partly_approved_is_not_approved(server, new_guard, votes):
    server.request_approval("call-1", "call-2")
    server.add(message_type="approval_response_message", approval_request_id="message-request", approve=True,
               approvals=[{"type": "approval" if a is not None else "tool", "tool_call_id": t, "approve": a} for t, a in votes])
    with pytest.raises(ApprovalConflictError) as err:
        approve(new_guard(), ids=("call-1", "call-2"))
    assert err.value.remote == "other"


def test_answer_to_another_request_is_ignored(server, new_guard):
    server.request_approval("call-1")
    server.answer(("call-9", False), request_id="message-other")
    assert approve(new_guard()).status == "sent"


def test_nothing_to_approve_and_no_trace_is_not_a_success(server, new_guard):
    server.request_approval("call-1")
    text = "Cannot process approval response: No tool call is currently awaiting approval. Please send a regular message."
    server.script = [fails(400, text)]
    guard = new_guard()
    with pytest.raises(DeliveryUncertainError):
        approve(guard)
    assert status_of(guard, "approval") == "UNKNOWN"


def test_wrong_tool_ids_raise_the_sdk_error(server, new_guard):
    server.request_approval("call-1")
    server.script = [fails(400, "Invalid tool call IDs")]
    with pytest.raises(BadRequestError):
        approve(new_guard())


def test_unresolved_approvals(server):
    server.request_approval("a", request_id="done")
    server.answer(("a", True), request_id="done")
    server.request_approval("b", "c", request_id="open", age=60)
    found = find_unresolved_approvals(server.history, now=START)
    assert [(p.approval_request_id, p.tool_call_ids, p.age_seconds) for p in found] == [("open", ("b", "c"), 60)]


# --- small things ---------------------------------------------------------------------------------


def test_otid_depends_on_agent_and_key():
    assert deterministic_otid("a", "k") == deterministic_otid("a", "k")
    assert len({deterministic_otid("a", "k"), deterministic_otid("a", "k2"), deterministic_otid("a2", "k")}) == 3
    for args in (("", "k"), ("a", " ")):
        with pytest.raises(ValueError):
            deterministic_otid(*args)


@pytest.mark.parametrize("options", [
    {"max_attempts": 0}, {"max_scan": 0}, {"settle_seconds": 0}, {"poll_seconds": 0},
    {"confirm_wait_seconds": -1}, {"backoff_seconds": -1},
])
def test_bad_settings(new_guard, options):
    with pytest.raises(ValueError):
        new_guard(**options)


def test_bad_arguments(server, new_guard):
    guard = new_guard()
    server.request_approval("call-1", age=9000)
    server.script = [blocked_by("message-request")]
    bad_calls = [
        lambda: guard.send_turn(AGENT, "k", "  "),
        lambda: guard.send_turn(AGENT, "k", "hi", on_pending_approval="maybe"),
        lambda: guard.submit_approval(AGENT, "", approve=True),
        lambda: guard.submit_approval(AGENT, "x", approve="no"),
        lambda: guard.send_turn(AGENT, "k", "hi", on_pending_approval="deny_stale", stale_after_seconds=0),
    ]
    bad_calls += [
        lambda name=name: guard.send_turn(AGENT, "k", "hi", extra_create_kwargs={name: True})
        for name in ("streaming", "background", "messages", "input")
    ]
    for call in bad_calls:
        with pytest.raises(ValueError):
            call()


def test_command_line(server, new_guard, tmp_path):
    guard = new_guard()
    guard.send_turn(AGENT, "done", "Hello")
    server.script = [lost]
    with pytest.raises(DeliveryUncertainError):
        guard.send_turn(AGENT, "open", "Hello")

    def run(*args):
        script = Path(letta_turn_guard.__file__)
        return subprocess.run([sys.executable, str(script), *map(str, args)], capture_output=True, text=True)

    assert {r["key"] for r in json.loads(run(guard.db_path).stdout)} == {"done", "open"}
    assert [r["status"] for r in json.loads(run(guard.db_path, "--open").stdout)] == ["UNKNOWN"]
    assert run(tmp_path / "typo.db").returncode == 2
    assert not (tmp_path / "typo.db").exists()
