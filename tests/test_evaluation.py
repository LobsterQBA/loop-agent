import sqlite3

import pytest

from agent_system.evaluation import evaluate_trace
from agent_system.memory import MemoryStore
from agent_system.server import Application


def event(step, kind, elapsed_ms):
    return {"step": step, "kind": kind, "title": kind, "detail": {}, "elapsed_ms": elapsed_ms}


def tool_event(step, kind, elapsed_ms, call_id="call-1", tool_name="calculate"):
    value = event(step, kind, elapsed_ms)
    value.update({"tool_call_id": call_id, "tool_name": tool_name})
    return value


@pytest.mark.parametrize(
    "status,terminal", [("completed", "done"), ("incomplete", "done"), ("failed", "error")]
)
@pytest.mark.parametrize("earlier_terminal", ["done", "error"])
def test_terminal_check_rejects_execution_after_an_earlier_terminal(
    status, terminal, earlier_terminal
):
    evaluation = evaluate_trace(
        {
            "status": status,
            "reply": "Recorded outcome",
            "error": "Recorded failure" if status == "failed" else None,
            "iterations": 1,
            "tool_calls": 1,
            "trace": [
                event(1, "input", 0),
                event(2, earlier_terminal, 1),
                event(3, "reason", 2),
                tool_event(4, "tool", 3),
                tool_event(5, "observe", 4),
                event(6, terminal, 5),
            ],
        }
    )

    assert evaluation["trace_integrity"] == "failed"
    assert {check["name"] for check in evaluation["checks"] if not check["passed"]} == {
        "terminal_event"
    }


@pytest.mark.parametrize(
    "kinds", [("done",), ("reason", "input", "done"), ("input", "input", "done")]
)
def test_saved_trace_requires_one_initial_input(kinds):
    evaluation = evaluate_trace(
        {
            "reply": "Recorded outcome",
            "iterations": kinds.count("reason"),
            "tool_calls": 0,
            "trace": [event(i, kind, i) for i, kind in enumerate(kinds, 1)],
        }
    )

    assert {check["name"] for check in evaluation["checks"] if not check["passed"]} == {
        "initial_input"
    }


def test_completed_trace_passes_all_integrity_checks():
    evaluation = evaluate_trace(
        {
            "status": "completed",
            "reply": "The answer is 42.",
            "iterations": 1,
            "tool_calls": 1,
            "trace": [
                event(1, "input", 0),
                event(2, "reason", 1),
                tool_event(3, "tool", 2),
                tool_event(4, "observe", 3),
                {**event(5, "reply", 4), "detail": "The answer is 42."},
                event(6, "done", 5),
            ],
        }
    )

    assert evaluation["trace_integrity"] == "passed"
    assert evaluation["summary"] == {
        "checks_passed": 9,
        "checks_total": 9,
        "iterations": 1,
        "tool_calls": 1,
        "observations": 1,
        "duration_ms": 5,
    }


def test_evaluation_reports_each_trace_integrity_failure():
    evaluation = evaluate_trace(
        {
            "status": "completed",
            "reply": "",
            "iterations": 0,
            "tool_calls": 1,
            "trace": [event(2, "tool", 8), event(3, "done", 4)],
        }
    )

    assert evaluation["trace_integrity"] == "failed"
    assert evaluation["summary"]["checks_passed"] == 4
    assert {check["name"] for check in evaluation["checks"] if not check["passed"]} == {
        "initial_input",
        "sequential_steps",
        "monotonic_timing",
        "tool_observations",
        "outcome_recorded",
    }


@pytest.mark.parametrize(
    "status,terminal", [("completed", "done"), ("incomplete", "done"), ("failed", "error")]
)
@pytest.mark.parametrize("outcome", [" \t\n", b"stored as a SQLite BLOB"])
def test_saved_outcome_must_contain_text(tmp_path, status, terminal, outcome):
    memory = MemoryStore(tmp_path / "memory.sqlite3")
    turn_id = memory.record_turn(
        user_message="prompt",
        reply=outcome if status != "failed" else "Unrelated reply",
        error=outcome if status == "failed" else "Unrelated error",
        mode="demo",
        model="demo",
        iterations=0,
        trace=[event(1, "input", 0), event(2, terminal, 1)],
        status=status,
    )

    evaluation = evaluate_trace(memory.turn(turn_id))

    assert evaluation["trace_integrity"] == "failed"
    assert {check["name"] for check in evaluation["checks"] if not check["passed"]} == {
        "outcome_recorded"
    }


def test_failed_trace_uses_error_as_its_terminal_outcome():
    evaluation = evaluate_trace(
        {
            "status": "failed",
            "reply": "",
            "error": "RuntimeError: provider disconnected",
            "iterations": 0,
            "tool_calls": 0,
            "trace": [event(1, "input", 0), event(2, "error", 2)],
        }
    )

    assert evaluation["task_status"] == "failed"
    assert evaluation["trace_integrity"] == "passed"


def test_iteration_limit_is_incomplete_with_valid_trace():
    evaluation = evaluate_trace(
        {
            "status": "incomplete",
            "reply": "I reached the iteration limit before completing the task.",
            "iterations": 1,
            "tool_calls": 0,
            "trace": [
                event(1, "input", 0),
                event(2, "reason", 1),
                event(3, "guardrail", 2),
                event(4, "done", 3),
            ],
        }
    )

    assert evaluation["task_status"] == "incomplete"
    assert evaluation["trace_integrity"] == "passed"


@pytest.mark.parametrize("status", ["running", ["completed"], {"status": "completed"}])
def test_unknown_turn_status_cannot_pass_integrity_checks(status):
    evaluation = evaluate_trace(
        {
            "status": status,
            "reply": "done",
            "iterations": 0,
            "tool_calls": 0,
            "trace": [event(1, "input", 0), event(2, "done", 1)],
        }
    )

    status_check = next(check for check in evaluation["checks"] if check["name"] == "turn_status")
    assert status_check["passed"] is False
    assert evaluation["task_status"] == status
    assert all(check["passed"] for check in evaluation["checks"] if check is not status_check)
    assert evaluation["trace_integrity"] == "failed"


def test_equal_tool_and_observation_counts_do_not_hide_bad_ordering():
    evaluation = evaluate_trace(
        {
            "status": "completed",
            "reply": "done",
            "iterations": 0,
            "tool_calls": 2,
            "trace": [
                event(1, "tool", 0),
                event(2, "tool", 1),
                event(3, "observe", 2),
                event(4, "observe", 3),
                event(5, "done", 4),
            ],
        }
    )

    tool_check = next(
        check for check in evaluation["checks"] if check["name"] == "tool_observations"
    )
    assert tool_check["passed"] is False


def test_tool_observation_check_rejects_mismatched_call_identity():
    tool = tool_event(2, "tool", 1)
    observation = tool_event(3, "observe", 2, call_id="call-2")
    evaluation = evaluate_trace(
        {
            "status": "completed",
            "reply": "done",
            "iterations": 0,
            "tool_calls": 1,
            "trace": [
                event(1, "input", 0),
                tool,
                observation,
                event(4, "done", 3),
            ],
        }
    )

    tool_check = next(
        check for check in evaluation["checks"] if check["name"] == "tool_observations"
    )
    assert tool_check["passed"] is False


def test_tool_observation_check_rejects_missing_call_identity():
    evaluation = evaluate_trace(
        {
            "status": "completed",
            "reply": "done",
            "iterations": 0,
            "tool_calls": 1,
            "trace": [
                event(1, "input", 0),
                event(2, "tool", 1),
                event(3, "observe", 2),
                event(4, "done", 3),
            ],
        }
    )

    tool_check = next(
        check for check in evaluation["checks"] if check["name"] == "tool_observations"
    )
    assert tool_check["passed"] is False


def test_declared_count_check_rejects_metadata_that_disagrees_with_trace():
    evaluation = evaluate_trace(
        {
            "status": "completed",
            "reply": "done",
            "iterations": 2,
            "tool_calls": 0,
            "trace": [
                event(1, "input", 0),
                event(2, "reason", 1),
                tool_event(3, "tool", 2),
                tool_event(4, "observe", 3),
                {**event(5, "reply", 4), "detail": "done"},
                event(6, "done", 5),
            ],
        }
    )

    count_check = next(
        check for check in evaluation["checks"] if check["name"] == "declared_counts"
    )
    assert count_check["passed"] is False
    assert evaluation["summary"]["iterations"] == 1
    assert evaluation["summary"]["tool_calls"] == 1


@pytest.mark.parametrize("elapsed_ms", [True, float("inf"), float("nan"), -1])
def test_invalid_elapsed_time_fails_timing_check_and_is_omitted_from_summary(elapsed_ms):
    evaluation = evaluate_trace(
        {
            "reply": "done",
            "iterations": 0,
            "tool_calls": 0,
            "trace": [event(1, "input", 0), event(2, "done", elapsed_ms)],
        }
    )

    assert {check["name"] for check in evaluation["checks"] if not check["passed"]} == {
        "monotonic_timing"
    }
    assert evaluation["summary"]["duration_ms"] is None


def test_fractional_elapsed_times_pass_timing_check():
    evaluation = evaluate_trace(
        {
            "reply": "done",
            "iterations": 0,
            "tool_calls": 0,
            "trace": [event(1, "input", 0), event(2, "done", 1.25)],
        }
    )

    assert evaluation["trace_integrity"] == "passed"
    assert evaluation["summary"]["duration_ms"] == 1.25


@pytest.mark.parametrize("first_step", [True, 1.0])
def test_step_numbers_require_integers(first_step):
    evaluation = evaluate_trace(
        {
            "reply": "Finished",
            "iterations": 0,
            "tool_calls": 0,
            "trace": [event(first_step, "input", 0), event(2, "done", 1)],
        }
    )

    assert {check["name"] for check in evaluation["checks"] if not check["passed"]} == {
        "sequential_steps"
    }


@pytest.mark.parametrize("fields", [{}, {"kind": None}, {"kind": []}, {"kind": "  "}])
def test_invalid_kind_fails_trace_integrity(fields):
    evaluation = evaluate_trace(
        {
            "reply": "Finished",
            "iterations": 0,
            "tool_calls": 0,
            "trace": [
                event(1, "input", 0),
                {"step": 2, "elapsed_ms": 1, **fields},
                event(3, "done", 2),
            ],
        }
    )

    assert evaluation["trace_integrity"] == "failed"
    assert {check["name"] for check in evaluation["checks"] if not check["passed"]} == {
        "event_kinds"
    }


def test_custom_event_kind_passes_trace_integrity():
    evaluation = evaluate_trace(
        {
            "reply": "Finished",
            "iterations": 0,
            "tool_calls": 0,
            "trace": [event(1, "input", 0), event(2, "checkpoint", 1), event(3, "done", 2)],
        }
    )

    assert evaluation["trace_integrity"] == "passed"


@pytest.mark.parametrize(
    "intervening_kind,expected", [("reason", False), ("deduplicate", True), ("guardrail", True)]
)
def test_tool_observation_must_precede_next_model_call(intervening_kind, expected):
    evaluation = evaluate_trace(
        {
            "reply": "Finished",
            "iterations": 1 + (intervening_kind == "reason"),
            "tool_calls": 1,
            "trace": [
                event(1, "input", 0),
                event(2, "reason", 1),
                tool_event(3, "tool", 2),
                event(4, intervening_kind, 3),
                tool_event(5, "observe", 4),
                event(6, "done", 5),
            ],
        }
    )

    assert {check["name"] for check in evaluation["checks"] if not check["passed"]} == (
        set() if expected else {"tool_observations"}
    )


@pytest.mark.parametrize("status", ["completed", "failed"])
def test_saved_outcome_must_match_trace(tmp_path, status):
    app = Application(tmp_path)
    if status == "completed":
        turn_id = app.run("Calculate 6 * 7", "demo")["turn_id"]
        column = "reply"
    else:
        turn_id = app.memory.record_turn(
            user_message="prompt",
            reply="",
            error="Provider disconnected",
            mode="demo",
            model="demo",
            iterations=0,
            trace=[
                event(1, "input", 0),
                {**event(2, "error", 1), "detail": {"error": "Provider disconnected"}},
            ],
            status="failed",
        )
        column = "error"

    assert evaluate_trace(app.memory.turn(turn_id))["trace_integrity"] == "passed"
    with sqlite3.connect(app.memory.path) as connection:
        connection.execute(f"UPDATE turns SET {column} = ? WHERE id = ?", ("Different", turn_id))

    evaluation = evaluate_trace(app.memory.turn(turn_id))
    assert evaluation["trace_integrity"] == "failed"
    assert {check["name"] for check in evaluation["checks"] if not check["passed"]} == {
        "outcome_recorded"
    }


@pytest.mark.parametrize(
    "change, expected",
    [
        ({}, True),
        (None, True),
        ({"iterations": 3}, False),
        ({"tool_calls": 2}, False),
        ({"tool_calls": True}, False),
        ({"iterations": 2.0}, False),
    ],
)
def test_demo_terminal_counts_match_trace(tmp_path, change, expected):
    app = Application(tmp_path)
    turn = app.memory.turn(app.run("Calculate 6 * 7", "demo")["turn_id"])
    terminal = turn["trace"][-1]
    assert terminal["kind"] == "done"
    assert terminal["detail"] == {"iterations": 2, "tool_calls": 1}
    if change is None:
        terminal.pop("detail")
    else:
        terminal["detail"].update(change)

    evaluation = evaluate_trace(turn)
    failed = {check["name"] for check in evaluation["checks"] if not check["passed"]}
    assert failed == (set() if expected else {"declared_counts"})
    assert evaluation["trace_integrity"] == ("passed" if expected else "failed")
