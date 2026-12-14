# Follow one task, all the way through

[← Project overview](../README.md) · [Architecture](architecture.md)

**Task:** Calculate 17 × 23 and remember the result as launch score.

The app calculates `391`, saves it as `launch score`, then retrieves it in a fresh process.
The values below describe the deterministic demo. Timings and IDs vary between runs.

## Follow the example

```mermaid
sequenceDiagram
    participant P as Demo planner
    participant C as Calculator
    participant DB as SQLite
    participant UI as Browser
    Note over P: Call 1 · choose calculate
    P->>C: 17 * 23
    C-->>P: 391
    Note over P: Call 2 · choose remember
    P->>DB: Save launch score = 391
    DB-->>P: Saved
    Note over P: Call 3 · return a reply
    Note over P,DB: The loop saves the run and trace
    P-->>UI: Reply and completed steps
    Note over P,UI: Stop and restart Python
    Note over P: New task · ask for launch score
    P->>DB: Recall launch score
    DB-->>P: 391
    P-->>UI: launch score: 391
```

The arrows abbreviate the loop's tool dispatch: the planner requests an action and the Python
loop runs it. Calculation and saving take **three planner calls and two tool calls**.
Recall after restart takes **two planner calls and one tool call**.

## Open each step

<details>
<summary><strong>1. Start with a task</strong></summary>

The server validates the instruction. The loop starts with a system instruction and this user message.
Previous chat messages are not loaded. Saved facts are accessible through the recall tool.
The trace begins with `input` and then a model-call event.

[Source: AgentSystem.run](../agent_system/agent.py)

</details>

<details>
<summary><strong>2. Call the calculator</strong></summary>

The demo planner recognizes arithmetic and asks for `calculate`:

```json
{"expression": "17 * 23"}
```

The registry looks up that name. The calculator parses a restricted arithmetic syntax tree;
it cannot run Python functions, imports, or attribute access.

[Source: DemoModel.complete](../agent_system/models.py) · [Source: safe_calculate](../agent_system/tools.py)

</details>

<details>
<summary><strong>3. Return 391 to the planner</strong></summary>

The tool returns:

```json
{"ok": true, "result": 391}
```

The loop records this observation and appends it to working messages. The planner is called again
with the result available. This is why a tool request and an observation are separate trace events.

[Source: AgentSystem.run](../agent_system/agent.py)

</details>

<details>
<summary><strong>4. Save the result in SQLite</strong></summary>

The second planner call requests `remember`:

```json
{"key": "launch score", "value": "391"}
```

SQLite stores the value as text. The observation confirms the write:

```json
{"ok": true, "result": {"saved": true, "key": "launch score", "value": "391"}}
```

Saving the same key updates it. This is an explicit fact store, not semantic search or conversation memory.

[Source: MemoryStore.remember](../agent_system/memory.py)

</details>

<details>
<summary><strong>5. Reply and save the run</strong></summary>

The first planner call requests calculation, the second requests memory, and the third returns text.
The loop saves the turn and its trace. The UI shows a short explanation for each event; expand
**Inspect recorded data** for exact arguments and results. Download JSON to keep the complete returned turn.

The expected event order is:

```text
input → model call → tool → observation → model call → tool → observation
      → model call → reply → persisted
```

The API retains the event kind `reason` for compatibility, but its content identifies the model call,
not hidden reasoning. `elapsed_ms` is elapsed wall time since the turn began, not token usage or a benchmark.

[Source: trace rendering](../agent_system/static/app.js)

</details>

<details>
<summary><strong>6. Restart and retrieve the saved value</strong></summary>

Stop and restart the Python server from the same directory. Ask:

> What do you remember about launch score?

The planner requests `recall` with `{"query": "launch score"}`. SQLite returns the stored key and value,
plus its update timestamp. This turn takes two planner calls and one tool call. A fresh process can
retrieve the fact even though its working messages are new.

The CLI walkthrough below verifies this by launching a separate Python process for each turn.

[Source: runnable walkthrough](../agent_system/walkthrough.py)

</details>

## Try the failure path

> Calculate 1 / 0 and remember the result as invalid score.

```mermaid
flowchart TD
    Request["Calculate and remember"] --> Calculate["Run calculator"]
    Calculate --> Check{"Did the calculation succeed?"}
    Check -->|Yes: 17 × 23 = 391| Save["Save 391 with remember"]
    Check -->|No: 1 ÷ 0| Skip["Skip remember; keep existing facts"]
    Save --> Reply["Reply and record the run"]
    Skip --> Reply
```

This decision is part of the **demo planner**.

Expected: the calculator reports `ok: false`; the demo planner says it did not save a result.
There is one calculator call, no memory write, and a completed trace explaining the failure.
If the key already existed, this failed calculation leaves its previous value untouched.

The demo planner checks for a successful calculation before saving. Tests cover this behavior;
the optional live model makes its own tool decisions and may handle the error differently.

## Inspect a saved trace

Start the local server with `python3 -m agent_system` from the repository root. In a second
terminal, run the division-by-zero example and use its returned ID to read the saved turn:

```bash
turn_id=$(curl -fsS http://127.0.0.1:8787/api/run \
  -H 'Content-Type: application/json' \
  -d '{"mode":"demo","message":"Calculate 1 / 0 and remember the result as invalid score."}' \
  | python3 -c 'import json, sys; print(json.load(sys.stdin)["turn_id"])')

curl -fsS "http://127.0.0.1:8787/api/turns/$turn_id" | python3 -c '
import json
import sys

turn = json.load(sys.stdin)
evaluation = turn["evaluation"]
summary = evaluation["summary"]
print(evaluation["task_status"], evaluation["trace_integrity"])
print("{checks_passed}/{checks_total} checks passed".format(**summary))
for check in evaluation["checks"]:
    if not check["passed"]:
        print(check["name"], check["detail"])
'
```

```text
completed passed
9/9 checks passed
```

Keep the second terminal open and rerun just the GET pipeline after restarting the server
with the same working directory and `AGENT_HOME`. It reads the same persisted turn from SQLite
and computes its evaluation again. You can also reopen the turn from the browser's recent runs.

`task_status` describes how the loop ended (`completed`, `incomplete`, or `failed`).
Here it completed by recording the failed calculator observation and returning a reply.
`trace_integrity` describes the consistency of that record. A failed turn can pass the checks
with a final `error` event and a non-blank error message. A passing evaluation leaves answer
quality and factual correctness for you to assess.

For a saved turn with failed integrity, use the printed check names to find the relevant fields:

| Check | Fields to inspect |
| --- | --- |
| `outcome_recorded` | Read `error` for a failed turn and `reply` for other turns. The expected field needs non-whitespace text and must agree with the outcome in the trace when recorded. Historical non-text values appear through the API as an empty `reply` or a null `error`. |
| `event_kinds` or `monotonic_timing` | Inspect each event's `kind` and `elapsed_ms`. Older non-finite timings can appear as null on readback. |
| `tool_observations` | Compare `tool_call_id` and `tool_name` across each call and its observation. The observation must arrive before the next model call. |
| `initial_input` | Check that the first event is `input` and that it appears only once. |
| `terminal_event` | Check that exactly one terminal event appears at the end. Expect `error` for a failed turn and `done` otherwise. |

If the saved trace cannot be decoded as a list of event objects, the GET endpoint returns
HTTP 500 with `Saved turn trace is corrupt.` in the response's `error` field. To see that JSON
body, run the GET request with `curl -sS` and omit the Python pipeline.

## Run the checks without a browser

From the cloned repository, with Python 3.11+:

```bash
python3 -m agent_system.walkthrough
```

Expected output:

```text
PASS calculate + remember: 391; 3 planner calls; 2 tool calls
PASS restart + recall: launch score = 391 in a fresh process
PASS failed calculation: error observed; no memory written
PASS all checks; temporary state removed
```

The command uses temporary state and exits unsuccessfully if any check fails. It exercises the Python
core in separate processes; the HTTP layer is covered separately in `tests/test_server.py`.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| `python3` not found | Install Python 3.11+ or try `python --version` |
| `No module named agent_system` | Run from the repository root |
| Port already in use | Run `python3 -m agent_system --port 8788` and open localhost:8788 |
| Recall finds nothing | Use the same launch directory and `AGENT_HOME`; first run calculate + remember |
| Live is disabled | Set both model and API key in `.env`, install `.[live]`, then restart |
| Demo does not understand a prompt | Use the supplied examples; the demo is a small rule-based planner |

To experiment with fresh app state without deleting anything, set `AGENT_HOME` to another directory
before starting the server. Keep exported turns private if they contain personal instructions or facts.
