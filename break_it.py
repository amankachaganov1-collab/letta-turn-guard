"""Break the guard on purpose, one line at a time. Every break must make the tests fail.

    python break_it.py
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TARGET = "letta_turn_guard.py"

# (what breaks, text in the source, replacement)
BREAKS: list[tuple[str, str, str]] = [
    # sending twice
    ("SDK retries stay on", "client.with_options(max_retries=0)", "client.with_options(max_retries=2)"),
    ("a 5xx counts as a clear answer", "code == 408 or code >= 500", "code == 408"),
    ("a 408 counts as a clear answer", "code == 408 or code >= 500", "code >= 500"),
    ("a lost reply counts as not sent", '            return "not_sent"\n        cause = cause.__cause__\n    return "unknown"',
     '            return "not_sent"\n        cause = cause.__cause__\n    return "not_sent"'),
    ("no history check after a lost reply", "found = self._wait_for(lookup)", "found = None"),
    ("one look instead of waiting", "waited >= self.confirm_wait_seconds:", "True:"),
    ("an undecided turn is sent at once", 'if rec["status"] != PENDING:', "if False:"),
    ("no settling time", "if waited < self.settle_seconds:", "if False:"),
    ("a running agent does not stop a resend", "if not ok or not idle:", "if not ok:"),
    ("an unreadable history does not stop a resend", "if not ok or not idle:", "if not idle:"),
    ("unreadable runs count as idle", "        except Exception:\n            return False\n\n    # --- local record",
     "        except Exception:\n            return True\n\n    # --- local record"),
    ("history is read before the running check",
     "            idle = self._agent_is_idle(agent_id)\n            ok, found = self._check(lookup)",
     "            ok, found = self._check(lookup)\n            idle = self._agent_is_idle(agent_id)"),
    ("two workers can claim one turn", "if won != 1:", "if False:"),
    ("claim ignores the state it saw", "AND key = ? AND status = ? AND attempts = ?\",\n                (IN_FLIGHT, self._now(), kind, agent_id, key, seen[\"status\"], seen[\"attempts\"])",
     "AND key = ?\",\n                (IN_FLIGHT, self._now(), kind, agent_id, key)"),
    ("a late worker moves the starting point", "AND key = ? AND attempts = 0", "AND key = ?"),
    ("the starting point is not stored", 'SET anchor = ? WHERE', "SET anchor = NULL AND ? WHERE"),
    ("a failed read is an empty history", "        except Exception:\n            return False, None", "        except Exception:\n            return True, None"),
    ("only part of a long history is read", "raise _HistoryTooLong(f\"more than {self.max_scan} messages after {anchor}\")", "return"),
    ("a finished turn is sent again", 'if rec["status"] == COMMITTED:\n            return TurnResult(', "if False:\n            return TurnResult("),
    ("a finished turn is not recorded", "status=COMMITTED, remote_message_id=done.found", "status=PENDING, remote_message_id=done.found"),
    # requests that did not arrive
    ("a refused connection is uncertain", '("ConnectError", "ConnectTimeout", "PoolTimeout")', '("ConnectTimeout", "PoolTimeout")'),
    ("a rate limit is not retried", 'outcome == "not_sent" or _status_code(exc) == 429', 'outcome == "not_sent"'),
    ("every refusal is retried", 'may_retry = outcome == "not_sent" or _status_code(exc) == 429', "may_retry = True"),
    ("a refused turn stays undecided", "self._update(kind, agent_id, key, status=PENDING, last_error=error)", "self._update(kind, agent_id, key, status=UNKNOWN, last_error=error)"),
    ("no backoff", "self.backoff_seconds * 2 ** (attempt - 1)", "0"),
    ("a late error hides a saved turn",
     '                    ok, found = self._check(lookup)\n                    if found is not None:\n                        return _Delivery("reconciled_remote", sent, None, found)\n                    if not ok:',
     "                    ok, found = self._check(lookup)\n                    if not ok:"),
    ("a refusal with an unreadable history is final", "                    if not ok:\n                        self._update", "                    if False:\n                        self._update"),
    # identity
    ("otid ignores the agent", 'f"{agent_id}\\x00{turn_key}"', 'f"{turn_key}"'),
    ("otid ignores the key", 'f"{agent_id}\\x00{turn_key}"', 'f"{agent_id}"'),
    ("otid is not sent", '"content": content, "otid": otid}', '"content": content}'),
    ("other content under the same key is accepted", 'if rec["payload_hash"] != digest:', "if False:"),
    ("role is not part of the content", '{"role": role, "content": content, "kwargs": hashed}', '{"content": content, "kwargs": hashed}'),
    ("a longer timeout looks like other content", "if k not in TRANSPORT_KWARGS", "if k"),
    ("streaming is let through", 'frozenset({"agent_id", "messages", "input", "streaming", "background"})', 'frozenset({"agent_id", "messages", "input", "background"})'),
    ("a person can reopen a finished turn", '"AND status IN (?, ?)",\n                (PENDING, self._now(), agent_id, turn_key, IN_FLIGHT, UNKNOWN)', '"AND ? != ?",\n                (PENDING, self._now(), agent_id, turn_key, IN_FLIGHT, UNKNOWN)'),
    # approvals
    ("a different decision is reported as ours", "if done.found not in (None, wanted):", "if False:"),
    ("no look before answering", "        remote = lookup()\n        if remote is not None:", "        remote = None\n        if remote is not None:"),
    ("no look after answering", "                ok, remote = self._check(lookup)\n                done = _Delivery(", "                ok, remote = False, None\n                done = _Delivery("),
    ("'nothing to approve' counts as success", "                if not _is_nothing_to_approve(exc):\n                    raise\n", "                if not _is_nothing_to_approve(exc):\n                    raise\n                return ApprovalResult(agent_id, approval_request_id, approve, \"sent\", 1)\n"),
    ("answers by tool call id are missed", "in wanted | {approval_request_id}]", "in {approval_request_id}]"),
    ("answers to other requests count", 'if _get(msg, "approval_request_id") != approval_request_id:', "if False:"),
    ("partly approved counts as approved", "if votes == {True}:", "if True in votes:"),
    ("a decision can be flipped", '{"approve": approve, "ids": sorted(ids)}', '{"ids": sorted(ids)}'),
    ("an answered approval is sent again", 'if rec["status"] == COMMITTED:\n            return ApprovalResult(', "if False:\n            return ApprovalResult("),
    ("the reason is dropped", 'message["reason"] = reason', "pass"),
    # blocked turns
    ("a fresh approval is denied", "item.age_seconds < stale_after_seconds:", "False:"),
    ("an approval of unknown age is denied", "item is None or item.age_seconds is None or item.age_seconds < stale_after_seconds",
     "item is None or (item.age_seconds or 1e9) < stale_after_seconds"),
    ("stale requests are approved", "item.approval_request_id, approve=False,", "item.approval_request_id, approve=True,"),
    ("denying is the default", 'on_pending_approval: Literal["fail", "deny_stale"] = "fail"', 'on_pending_approval: Literal["fail", "deny_stale"] = "deny_stale"'),
    ("denials repeat without end", 'if on_pending_approval == "fail" or recovered:', 'if on_pending_approval == "fail" or len(recovered) > 5:'),
    ("another request is denied than the named one", "return named or [", "return unresolved[:1] or ["),
    ("a busy agent looks like an approval", '_status_code(exc) == 409 and "PENDING_APPROVAL" in _error_text(exc)', "_status_code(exc) == 409"),
    ("only the first parallel tool call is seen", 'list(_get(msg, "tool_calls") or []) + [_get(msg, "tool_call")]', '[_get(msg, "tool_call")]'),
    ("answered requests count as open", "if any(_decision_in(other, request_id, ids) for other in messages):", "if False:"),
    # command line
    ("--open shows everything", 'if r["status"] != COMMITTED]', "]"),
    ("a typo creates an empty file", "if not Path(args.db).is_file():", "if False:"),
]


def try_break(item: tuple[str, str, str]) -> tuple[str, str]:
    name, old, new = item
    source = (ROOT / TARGET).read_text(encoding="utf-8")
    if source.count(old) < 1:
        return name, "NOT FOUND"
    with tempfile.TemporaryDirectory(prefix="break_") as tmp:
        shutil.copy2(ROOT / "test_turn_guard.py", tmp)
        (Path(tmp) / TARGET).write_text(source.replace(old, new, 1), encoding="utf-8")
        command = [sys.executable, "-m", "pytest", "-q", "-x", "--tb=no", "-p", "no:cacheprovider"]
        run = subprocess.run(command, cwd=tmp, capture_output=True, text=True, timeout=180)
    # 1 means that tests ran and failed. Anything else is not a caught break.
    return name, {0: "MISSED", 1: "caught"}.get(run.returncode, f"BAD RUN {run.returncode}")


def main() -> int:
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 2) as pool:
        results = list(pool.map(try_break, BREAKS))
    for name, verdict in results:
        print(f"{verdict:9} {name}")
    bad = [name for name, verdict in results if verdict != "caught"]
    print(f"\n{len(results)} breaks, {len(results) - len(bad)} caught")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
