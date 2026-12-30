# letta-turn-guard

A lost reply must not become a second turn in the memory of a [Letta](https://github.com/letta-ai/letta) agent.

`client.agents.messages.create(...)` in letta-client 1.12.1 repeats the POST up to two more times after a timeout, a 5xx or
a 409. It sends no idempotency key. If the agent was already working on the first request, it gets the same message three
times, keeps all three, and can call the same tool three times.

```
letta-client 1.12.1, local stand-in for the server

The reply to one refund is lost, and the agent is still working
  letta-client alone     3 requests, 3 refund turns in the agent's memory
  with TurnGuard         1 request, then DeliveryUncertainError: not sending again
  the same call later    1 request, 1 refund turn, status reconciled_remote
The agent waits for an approval
  letta-client alone     3 requests that cannot succeed, then ConflictError
A colleague has denied a payment, and we approve it
  with TurnGuard         ApprovalConflictError: we asked for approved, Letta has denied
```

This is the output of `python demo_letta.py`. It runs offline.

## Use

One file, standard library only, Python 3.11+. Copy `letta_turn_guard.py` into your project.

```python
from letta_client import Letta
from letta_turn_guard import DeliveryUncertainError, TurnGuard

guard = TurnGuard(Letta(api_key="..."), "turns.db")

try:
    result = guard.send_turn("agent-123", turn_key="refund-42", content="Refund invoice 42")
    print(result.status)  # sent, reconciled_remote or replayed_local
except DeliveryUncertainError as exc:
    print(f"Not known yet. Call again with the same turn_key in {exc.retry_after_seconds:.0f}s")
```

`turn_key` names the intent, not the text. Two real messages that both say "Continue" need two keys.

`python letta_turn_guard.py turns.db --open` lists what is not settled.

## What it does

1. Turns the SDK retries off for sending, and writes the turn to a local SQLite file before it leaves.
2. After a lost reply, looks for its own `otid` among the messages that came after the last one it saw before sending.
   It looks for up to 30 seconds.
3. If the turn is there, returns `reconciled_remote`. If it is not, raises `DeliveryUncertainError` and does not send again.
4. A later call with the same key looks again. It sends a second time only if 15 minutes have passed, Letta reports no
   active run for the agent, and the history was read and has no such turn.

**Why an empty history is not enough.** In the server source (0.16.8) the user message is stored when the first step ends,
not when the request arrives. While the model is thinking, the history looks as if nothing came.

A refused connection or a 429 is retried, because the turn certainly did not start. Other 4xx answers are raised as they are.

## Approvals

An agent that waits for a tool approval answers every new turn with `409 PENDING_APPROVAL`, for as long as nobody replies
([letta#3206](https://github.com/letta-ai/letta/issues/3206), closed by the stale bot).

- `send_turn` stops after one request and raises `PendingApprovalError` with the request and tool call ids.
- With `on_pending_approval="deny_stale"` it denies the one request that Letta names, if it is older than
  `stale_after_seconds` (one hour by default). It never denies a request that is newer or has no known age.
- `submit_approval` reports success only for the decision that is in the history. If somebody else decided otherwise, it
  raises `ApprovalConflictError`. In 0.16.8 the server answers 200 to an approval that was settled a few messages ago,
  whatever it says, so the status code alone proves nothing.

## When not to use it

Letta has its own answer for one case. With `client.conversations.messages.create(..., background=True)` and your own `otid`,
the server recognises a repeated request and returns the stream of the first one. If you can use that, use it. This guard is
for the blocking call on an agent.

## Limits

- Tested against the real letta-client 1.12.1 with a local stand-in for the server. **Never run against a live Letta server
  or Letta Cloud.** What I say about the server comes from reading the source of 0.16.8, the last public release I found.
  Letta Cloud may behave differently. It can also switch the SDK retries off with an `x-should-retry: false` header.
- It does not promise exactly once. After 15 quiet minutes with no active run it sends again. If your first step can take
  longer, raise `settle_seconds`. If the server does not track runs, only the clock protects you.
- An uncertain turn needs a later call or a person. `mark_not_delivered` is for the person who has checked.
- It protects the turn, not the tools inside it. If the agent decides to refund twice in one turn, this does not help.
- Workers must share the same SQLite file, so one machine.
- `replayed_local` does not return the old response, only that the turn was delivered.
- Synchronous client only. No streaming.
- Every new turn costs one extra read of the history, and every approval costs two.

## Check it

```
pip install letta-client==1.12.1 pytest
pytest -q              # 64 tests
python break_it.py     # breaks the code in 56 places, the tests must notice each one
python demo_letta.py
```

Not affiliated with Letta. Built with an AI coding agent. MIT license.
