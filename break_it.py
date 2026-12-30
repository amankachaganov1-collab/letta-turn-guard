"""Mutation test harness for letta-turn-guard: every targeted break must fail pytest."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TARGET = "letta_turn_guard.py"

MUTATIONS: list[tuple[str, str, str]] = [
    (
        "disable_max_retries_zero",
        "return with_options(max_retries=0)",
        "return with_options(max_retries=2)",
    ),
    (
        "otid_ignores_agent_id",
        'f"{namespace}\\x00{agent_id}\\x00{key}".encode("utf-8")',
        'f"{namespace}\\x00{key}".encode("utf-8")',
    ),
    (
        "otid_ignores_key",
        'f"{namespace}\\x00{agent_id}\\x00{key}".encode("utf-8")',
        'f"{namespace}\\x00{agent_id}".encode("utf-8")',
    ),
    (
        "skip_local_turn_replay",
        'if row["status"] == "COMMITTED":\n                    return TurnResult(',
        'if row["status"] == "NEVER":\n                    return TurnResult(',
    ),
    (
        "skip_turn_payload_mismatch_check",
        'if row["payload_hash"] != phash:\n                    raise PayloadMismatchError(',
        'if False and row["payload_hash"] != phash:\n                    raise PayloadMismatchError(',
    ),
    (
        "skip_approval_decision_flip_check",
        'if bool(row["approve"]) != bool(approve) or row["payload_hash"] != phash:',
        'if False and (bool(row["approve"]) != bool(approve) or row["payload_hash"] != phash):',
    ),
    (
        "skip_crash_recovery_pre_check",
        'if row is not None and int(row["attempts"]) > 0:\n            found_id = self._find_otid_on_server(agent_id, otid)',
        'if False and row is not None and int(row["attempts"]) > 0:\n            found_id = self._find_otid_on_server(agent_id, otid)',
    ),
    (
        "skip_post_5xx_otid_reconcile",
        'if _is_retryable_transport_or_server_error(exc):\n                    found_id = self._find_otid_on_server(agent_id, otid)',
        'if _is_retryable_transport_or_server_error(exc):\n                    found_id = None',
    ),
    (
        "break_409_detection",
        "return _error_status_code(exc) == 409",
        "return _error_status_code(exc) == 418",
    ),
    (
        "deny_fresh_approvals_mistakenly",
        "if p.age_seconds is None or p.age_seconds < stale_after_seconds",
        "if False and (p.age_seconds is None or p.age_seconds < stale_after_seconds)",
    ),
    (
        "auto_approve_instead_of_deny_stale",
        "approve=False,\n                tool_call_ids=item.tool_call_ids,",
        "approve=True,\n                tool_call_ids=item.tool_call_ids,",
    ),
    (
        "skip_on_pending_approval_fail_mode",
        'if on_pending_approval == "fail":\n                        raise PendingApprovalError(agent_id, pending) from exc',
        'if on_pending_approval == "never":\n                        raise PendingApprovalError(agent_id, pending) from exc',
    ),
    (
        "break_unresolved_approval_filter",
        'if mtype == "approval_response_message":',
        'if mtype == "nonexistent_response":',
    ),
    (
        "skip_parallel_tool_call_ids",
        'tool_calls = _get_field(msg, "tool_calls")',
        'tool_calls = None',
    ),
    (
        "skip_single_tool_call_id",
        'single = _get_field(msg, "tool_call")',
        'single = None',
    ),
    (
        "break_no_pending_approval_reconcile",
        'if _is_no_pending_approval_error(exc):',
        'if False and _is_no_pending_approval_error(exc):',
    ),
    (
        "retry_deterministic_422",
        "return code in (408, 429) or code >= 500",
        "return code in (408, 422, 429) or code >= 500",
    ),
    (
        "skip_backoff_sleep",
        "if idx + 1 < self.max_attempts and self.backoff_seconds > 0:",
        "if False and idx + 1 < self.max_attempts and self.backoff_seconds > 0:",
    ),
    (
        "skip_otid_in_approval_message",
        '"approve": bool(approve),\n            "otid": otid,\n        }',
        '"approve": bool(approve),\n            "otid": None,\n        }',
    ),
    (
        "skip_otid_in_user_message",
        '"content": content,\n            "otid": otid,\n        }',
        '"content": content,\n            "otid": None,\n        }',
    ),
    (
        "allow_empty_agent_id",
        "if not agent_id or not agent_id.strip():",
        "if False and (not agent_id or not agent_id.strip()):",
    ),
    (
        "allow_empty_content",
        "if not isinstance(content, str) or not content.strip():",
        "if False and (not isinstance(content, str) or not content.strip()):",
    ),
    (
        "allow_zero_max_attempts",
        "if max_attempts < 1:",
        "if max_attempts < 0:",
    ),
    (
        "allow_negative_stale_threshold",
        "if stale_after_seconds < 0:\n            raise ValueError(\"stale_after_seconds must be >= 0\")\n\n        pending",
        "if stale_after_seconds < -999:\n            raise ValueError(\"stale_after_seconds must be >= 0\")\n\n        pending",
    ),
    (
        "break_active_run_409_check",
        "if not pending:\n                        # Active run or other 409 conflict: fail closed without blind 409 storm.\n                        raise",
        "if not pending:\n                        continue",
    ),
    (
        "break_cli_committed_count",
        '"turns_committed": sum(1 for t in turns if t["status"] == "COMMITTED"),',
        '"turns_committed": 0,',
    ),
]


def main() -> int:
    source = (ROOT / TARGET).read_text(encoding="utf-8")
    missed: list[str] = []

    for name, old, new in MUTATIONS:
        if old not in source:
            print(f"[ERROR] Mutation anchor not found: {name}")
            return 2
        with tempfile.TemporaryDirectory(prefix="ltg_mut_") as td:
            work = Path(td)
            shutil.copy2(ROOT / "test_turn_guard.py", work / "test_turn_guard.py")
            (work / TARGET).write_text(source.replace(old, new, 1), encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "-x", "--tb=no"],
                cwd=work,
                capture_output=True,
                text=True,
                timeout=30,
            )
            if proc.returncode == 0:
                print(f"[MISSED] {name}", flush=True)
                missed.append(name)
            else:
                print(f"[CAUGHT] {name}", flush=True)

    print(f"\nSummary: {len(MUTATIONS)} breaks, {len(missed)} missed")
    return 1 if missed else 0


if __name__ == "__main__":
    raise SystemExit(main())
