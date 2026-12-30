# letta-turn-guard

Deterministic `otid` outbox, post-commit reconciliation, and orphaned `PENDING_APPROVAL` recovery for [`letta-client`](https://github.com/letta-ai/letta-python) (`1.12.1`).

## Why this exists

In `letta-client 1.12.1`, the generated HTTP client uses `DEFAULT_MAX_RETRIES = 2`, `_idempotency_header = None`, and `_should_retry()` automatically retries `408`, `409`, `429`, and `>=500`.

Two production failure modes follow directly from that behavior:

1. **Duplicate turns after `502` / read timeout:** calling `client.agents.messages.create(agent_id=..., input="...")` sends no `otid` and no idempotency header. If the server commits the turn before a proxy returns `502` or the 60s read timeout fires, `letta-client` blind-retries `POST /v1/agents/{agent_id}/messages` up to 3 times — injecting duplicate turns into persistent agent memory and re-running stateful tools.
2. **Permanent `409 PENDING_APPROVAL` deadlock:** if a client disconnects before answering an `approval_request_message` (see `letta-ai/letta#3206`), every subsequent `messages.create` returns `409 Conflict`. `letta-client` burns 3 blind retries with backoff and raises `ConflictError` instead of inspecting unresolved approvals.

## What `TurnGuard` does

- Forces `client.with_options(max_retries=0)` so the SDK never blind-retries state-mutating `POST` requests behind the caller's back.
- Persists every turn and approval intent in a local **SQLite WAL** ledger (`turn_outbox`, `approval_outbox`) with a deterministic SHA-256 `otid` (`ltg-turn-<32hex>`, `ltg-apr-<32hex>`).
- On `5xx` or transport timeout, **reconciles first** via `client.agents.messages.list(agent_id=..., order="desc")` before deciding whether to retry with the same `otid`.
- On `409 Conflict`, stops immediately (no retry storm), inspects unresolved `approval_request_message` records (single and parallel `tool_calls`), and either:
  - fails closed with `PendingApprovalError` (`on_pending_approval="fail"`, default), or
  - explicitly denies only approvals older than `stale_after_seconds` (`on_pending_approval="deny_stale"`), refusing to touch fresh approvals.
- Guards `submit_approval` against duplicate sends, decision flips (`approve=True` -> `False` raises `PayloadMismatchError`), and post-commit `"No tool call is currently awaiting approval"` responses.

## Quick start

```python
from letta_client import Letta
from letta_turn_guard import TurnGuard

client = Letta(api_key="...")
guard = TurnGuard(client, db_path="./letta_outbox.db")

result = guard.send_turn(
    agent_id="agent-123",
    turn_key="invoice-42-refund",
    content="Refund invoice #42",
    on_pending_approval="fail",  # or "deny_stale" with stale_after_seconds=300
)
print(result.status, result.otid, result.remote_message_id)
```

Inspect local outbox state from the CLI:

```bash
python letta_turn_guard.py status --db ./letta_outbox.db
```

## Verify locally

```bash
pip install letta-client pytest
pytest -v
python break_it.py
python demo_letta.py
```

Zero runtime dependencies outside the Python 3.11+ standard library (`letta-client` is only used by callers and tests).

## License

MIT
