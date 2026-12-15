"""Deterministic integrity checks for persisted agent traces."""

from __future__ import annotations

from collections.abc import Mapping
from math import inf
from typing import Any


def _tool_identity(event: Mapping[str, Any]) -> tuple[str, str] | None:
    call_id = event.get("tool_call_id")
    tool_name = event.get("tool_name")
    if not isinstance(call_id, str) or not call_id.strip():
        return None
    if not isinstance(tool_name, str) or not tool_name.strip():
        return None
    return call_id, tool_name


def _valid_elapsed_ms(value: Any) -> bool:
    return type(value) in (int, float) and 0 <= value < inf


def evaluate_trace(turn: Mapping[str, Any]) -> dict:
    """Evaluate whether a turn's execution trace is internally consistent.

    These checks evaluate recorded evidence, not whether the model's answer was
    useful or correct. They are deterministic and require no model call.
    """
    trace = turn.get("trace")
    events = trace if isinstance(trace, list) else []
    status = turn.get("status", "completed")
    status_valid = isinstance(status, str) and status in {"completed", "incomplete", "failed"}
    tool_calls = sum(isinstance(event, dict) and event.get("kind") == "tool" for event in events)
    observations = sum(
        isinstance(event, dict) and event.get("kind") == "observe" for event in events
    )
    iterations = sum(isinstance(event, dict) and event.get("kind") == "reason" for event in events)
    pending_tool: tuple[str, str] | None = None
    event_kinds_valid = True
    tool_sequence_valid = True
    input_steps = []
    recorded_replies = []
    for step, event in enumerate(events, 1):
        kind = event.get("kind") if isinstance(event, dict) else None
        if not isinstance(kind, str) or not kind.strip():
            event_kinds_valid = False
        if kind == "input":
            input_steps.append(step)
        elif kind == "reply":
            recorded_replies.append(event.get("detail"))
        elif kind == "tool":
            identity = _tool_identity(event)
            if pending_tool is not None or identity is None:
                tool_sequence_valid = False
            pending_tool = identity
        elif kind == "observe":
            observation_tool = _tool_identity(event)
            if pending_tool is None or observation_tool != pending_tool:
                tool_sequence_valid = False
            pending_tool = None
        elif kind == "reason" and pending_tool is not None:
            tool_sequence_valid = False

    steps = [event.get("step") for event in events if isinstance(event, dict)]
    elapsed = [event.get("elapsed_ms") for event in events if isinstance(event, dict)]
    expected_terminal = "error" if status == "failed" else "done"
    actual_terminal = events[-1].get("kind") if events and isinstance(events[-1], dict) else None
    terminal_count = sum(
        isinstance(event, dict) and event.get("kind") in ("done", "error") for event in events
    )

    done_detail = events[-1].get("detail") if actual_terminal == "done" else None
    # Older traces may omit either terminal count.
    done_counts = {
        key: done_detail[key]
        for key in ("iterations", "tool_calls")
        if isinstance(done_detail, dict) and key in done_detail
    }
    counts_match = all(
        type(turn.get(key)) is int
        and turn[key] == count
        and type(done_counts.get(key, count)) is int
        and done_counts.get(key, count) == count
        for key, count in (("iterations", iterations), ("tool_calls", tool_calls))
    )

    outcome = turn.get("error" if status == "failed" else "reply")

    # Historical traces can omit the outcome detail. Compare it when recorded.
    if status == "failed":
        error_detail = events[-1].get("detail") if actual_terminal == "error" else None
        outcome_matches_trace = (
            not isinstance(error_detail, dict) or error_detail.get("error", outcome) == outcome
        )
    else:
        outcome_matches_trace = not recorded_replies or recorded_replies == [outcome]

    checks = [
        {
            "name": "turn_status",
            "passed": status_valid,
            "detail": "Turn status is 'completed', 'incomplete', or 'failed'.",
        },
        {
            "name": "event_kinds",
            "passed": event_kinds_valid,
            "detail": "Every trace event has a non-empty string kind.",
        },
        {
            "name": "initial_input",
            "passed": input_steps == [1],
            "detail": "The trace starts with its only input event.",
        },
        {
            "name": "sequential_steps",
            "passed": len(steps) == len(events)
            and all(type(step) is int and step == index for index, step in enumerate(steps, 1)),
            "detail": "Trace steps are consecutive integers starting at 1.",
        },
        {
            "name": "monotonic_timing",
            "passed": all(_valid_elapsed_ms(value) for value in elapsed)
            and elapsed == sorted(elapsed),
            "detail": "Elapsed times are finite, non-negative numbers and never move backwards.",
        },
        {
            "name": "tool_observations",
            "passed": tool_calls == observations and tool_sequence_valid and pending_tool is None,
            "detail": (
                f"Recorded {tool_calls} tool call(s) and {observations} observation(s) "
                "with matching non-empty identities. Each observation must precede "
                "the next model call."
            ),
        },
        {
            "name": "declared_counts",
            "passed": counts_match,
            "detail": (
                f"Declared {turn.get('iterations')!r} iteration(s) and "
                f"{turn.get('tool_calls')!r} tool call(s); trace recorded "
                f"{iterations} and {tool_calls}. Terminal counts: {done_counts!r}."
            ),
        },
        {
            "name": "terminal_event",
            "passed": actual_terminal == expected_terminal and terminal_count == 1,
            "detail": (
                f"A {status} turn must have exactly one terminal event, "
                f"a final {expected_terminal!r}; recorded {terminal_count} terminal event(s)."
            ),
        },
        {
            "name": "outcome_recorded",
            "passed": isinstance(outcome, str) and bool(outcome.strip()) and outcome_matches_trace,
            "detail": "The reply or error contains text and agrees with any recorded outcome.",
        },
    ]
    passed = sum(check["passed"] for check in checks)
    duration_ms = elapsed[-1] if elapsed and _valid_elapsed_ms(elapsed[-1]) else None
    return {
        "task_status": status,
        "trace_integrity": "passed" if passed == len(checks) else "failed",
        "summary": {
            "checks_passed": passed,
            "checks_total": len(checks),
            "iterations": iterations,
            "tool_calls": tool_calls,
            "observations": observations,
            "duration_ms": duration_ms,
        },
        "checks": checks,
    }
