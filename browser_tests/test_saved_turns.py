import json
import sqlite3
import threading

import pytest
from playwright.sync_api import expect

from agent_system.server import create_server


@pytest.fixture
def demo_server(tmp_path):
    server = create_server(port=0, home=tmp_path / "agent-home")
    with server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()


@pytest.fixture
def saved_turns(demo_server, page):
    server = demo_server
    base = f"http://127.0.0.1:{server.server_port}"
    turns = []
    for message in ("Calculate 8 * 9", "Calculate 6 * 7"):
        response = page.request.post(f"{base}/api/run", data={"message": message})
        assert response.ok, response.text()
        turns.append(response.json()["turn_id"])

    good_id, corrupt_id = turns
    with sqlite3.connect(server.app.memory.path) as db:
        db.execute("UPDATE turns SET trace_json = ? WHERE id = ?", ('[{"kind":', corrupt_id))

    good_response = page.request.get(f"{base}/api/turns/{good_id}")
    assert good_response.ok, good_response.text()
    return base, good_response.json(), corrupt_id


@pytest.mark.parametrize("failed", [False, True])
def test_stalled_memory_releases_run_button(page, demo_server, failed):
    base = f"http://127.0.0.1:{demo_server.server_port}"
    with page.expect_response(f"{base}/api/memory"):
        page.goto(base)
    page.route("**/api/memory", lambda route: None, times=1)
    if failed:
        page.route(
            "**/api/run",
            lambda route: route.fulfill(
                status=500,
                json={
                    "status": "failed",
                    "error": "Planner failed",
                    "trace": [],
                    "turn_id": 1,
                    "mode": "demo",
                    "model": "test",
                    "iterations": 1,
                    "tool_calls": 0,
                },
            ),
            times=1,
        )

    button = page.locator("#run-button")
    page.locator("#task-input").fill("Calculate 13 * 17")
    with page.expect_response(f"{base}/api/run") as response:
        button.click()
    turn = response.value.json()
    expect(button).to_be_enabled(timeout=7000)
    expect(page.locator("#turn-summary")).to_contain_text("Memory display could not refresh")
    expect(page.locator("#reply-text")).to_have_text(turn["error" if failed else "reply"])
    expect(page.locator("#download-trace")).to_be_enabled()

    page.locator("#task-input").fill("Calculate 6 * 7")
    with page.expect_response(f"{base}/api/run") as retry:
        button.click()
    expect(page.locator("#reply-text")).to_have_text(retry.value.json()["reply"])
    expect(button).to_be_enabled()


def test_startup_memory_failure_recovers_after_run(page, demo_server):
    page.route("**/api/memory", lambda route: route.fulfill(status=503), times=1)
    page.goto(f"http://127.0.0.1:{demo_server.server_port}")
    status = page.locator("#system-status")
    grid = page.locator("#memory-grid")
    expect(grid).to_contain_text("Memory display could not refresh", timeout=2000)
    expect(status).to_have_text("local · ready")
    expect(page.locator("#reply-text")).not_to_contain_text("Start the local Python server")

    page.locator("#task-input").fill("Calculate 13 * 17")
    page.locator("#run-button").click()
    expect(page.locator("#metric-turns")).to_have_text("1")
    expect(grid).to_contain_text("EMPTY BY DEFAULT")
    expect(status).to_have_text("local · ready")


def test_startup_status_failure_recovers_after_run(page, demo_server):
    page.route("**/api/status", lambda route: route.fulfill(status=503), times=1)
    page.goto(f"http://127.0.0.1:{demo_server.server_port}")
    indicator = page.locator("#system-status")
    expect(indicator).to_have_text("offline")
    page.locator("#task-input").fill("Calculate 13 * 17")
    page.locator("#run-button").click()
    expect(indicator).to_have_text("local · ready")


@pytest.mark.parametrize("content_type", ["text/plain", "application/json"])
def test_late_status_failure_preserves_demo_download(page, demo_server, content_type):
    base = f"http://127.0.0.1:{demo_server.server_port}"
    pending = []
    page.route("**/api/status", lambda route: pending.append(route))
    page.goto(base)
    page.locator("#task-input").fill("Calculate 13 * 17")
    with page.expect_response(f"{base}/api/run") as run:
        page.locator("#run-button").click()
    turn = run.value.json()
    reply = page.locator("#reply-text")
    expect(reply).to_have_text(turn["reply"])

    # The successful run starts a newer status check. Resolve it first.
    expect(page.locator("#metric-turns")).to_have_text("1")
    assert len(pending) == 2
    pending[1].fulfill(json={"live_configured": False})
    expect(page.locator("#system-status")).to_have_text("local · ready")
    pending[0].fulfill(
        status=503,
        content_type=content_type,
        body="unavailable" if content_type == "text/plain" else "{}",
    )
    expect(page.locator("#system-status")).to_have_text("local · ready", timeout=2000)
    with page.expect_download() as download:
        page.locator("#download-trace").click()
    saved = json.loads(download.value.path().read_text(encoding="utf-8"))
    assert saved["turn_id"] == turn["turn_id"]
    assert saved["trace"] == turn["trace"]
    assert saved["reply"] == reply.inner_text() == turn["reply"]


def test_new_turn_can_be_reopened_after_reload(page, demo_server):
    base = f"http://127.0.0.1:{demo_server.server_port}"
    page.goto(base)
    task = "Calculate 13 * 17"
    page.locator("#task-input").fill(task)
    with page.expect_response(f"{base}/api/run") as pending:
        page.get_by_role("button", name="Run task").press("Enter")
    response = pending.value
    assert response.ok, response.text()
    turn = response.json()
    turn_id = turn["turn_id"]

    page.reload()
    page.locator(f'[data-turn-id="{turn_id}"]').press("Enter", timeout=5000)
    expect(page.locator("#turn-summary")).to_contain_text(f"turn {turn_id} ·")
    expect(page.locator("#reply-text")).to_have_text(turn["reply"])
    with page.expect_download() as pending_download:
        page.get_by_role("button", name="Download turn JSON").press("Enter")
    saved = json.loads(pending_download.value.path().read_text(encoding="utf-8"))
    assert saved["turn_id"] == turn_id
    assert saved["user_message"] == task
    assert saved["reply"] == turn["reply"]
    assert saved["trace"] == turn["trace"]


def test_corrupt_saved_turn_clears_trace_and_download_recovers(page, saved_turns):
    base, good_turn, corrupt_id = saved_turns
    good_id = good_turn["turn_id"]
    page.goto(base)
    good_card = page.locator(f'[data-turn-id="{good_id}"]')
    trace = page.locator("#trace-list .trace-step")
    download_button = page.get_by_role("button", name="Download turn JSON")
    summary = page.locator("#turn-summary")

    good_card.press("Enter", timeout=5000)
    expect(summary).to_contain_text(f"turn {good_id} ·")
    expect(trace).to_have_count(len(good_turn["trace"]))
    expect(download_button).to_be_enabled()

    page.locator(f'[data-turn-id="{corrupt_id}"]').press("Enter", timeout=5000)
    expect(page.locator("#reply-text")).to_have_text("Saved turn trace is corrupt.")
    expect(summary).to_have_text(f"Saved turn {corrupt_id} could not be loaded.")
    expect(trace).to_have_count(0)
    expect(page.locator("#trace-clock")).to_have_text("error")
    expect(download_button).to_be_disabled()

    good_card.press("Enter", timeout=5000)
    expect(summary).to_contain_text(f"turn {good_id} ·")
    expect(page.locator("#reply-text")).to_have_text(good_turn["reply"])
    expect(trace).to_have_count(len(good_turn["trace"]))
    with page.expect_download() as pending:
        download_button.press("Enter", timeout=5000)
    download = pending.value
    assert download.suggested_filename == f"loop-agent-turn-{good_id}.json"
    assert json.loads(download.path().read_text(encoding="utf-8")) == good_turn


def hold_saved_turn_request(page, base, earlier_id):
    earlier_url = f"{base}/api/turns/{earlier_id}"
    held_routes = []

    def hold_request(route):
        held_routes.append(route)

    page.route(earlier_url, hold_request)
    page.goto(base)
    # Wait until the click handler has had a chance to process the delayed JSON
    # before asserting that the current UI survived it.
    page.evaluate(
        """earlierUrl => {
            const fetch = window.fetch;
            window.fetch = async (...args) => {
                const response = await fetch(...args);
                if (response.url === earlierUrl) {
                    const json = response.json.bind(response);
                    response.json = async () => {
                        const body = await json();
                        setTimeout(() => {
                            document.documentElement.dataset.earlierHistoryHandled = "true";
                        });
                        return body;
                    };
                }
                return response;
            };
        }""",
        earlier_url,
    )
    with page.expect_request(earlier_url):
        page.locator(f'[data-turn-id="{earlier_id}"]').press("Enter", timeout=5000)

    def release():
        assert len(held_routes) == 1
        held_routes[0].continue_()
        expect(page.locator("html")).to_have_attribute(
            "data-earlier-history-handled", "true", timeout=5000
        )

    return release


@pytest.mark.parametrize("late_failure", [False, True], ids=["late-success", "late-error"])
def test_late_saved_turn_response_preserves_latest_selection(page, saved_turns, late_failure):
    base, good_turn, corrupt_id = saved_turns
    good_id = good_turn["turn_id"]
    earlier_id, latest_id = (corrupt_id, good_id) if late_failure else (good_id, corrupt_id)
    release = hold_saved_turn_request(page, base, earlier_id)
    page.locator(f'[data-turn-id="{latest_id}"]').press("Enter", timeout=5000)

    summary = page.locator("#turn-summary")
    expected_summary = (
        f"turn {good_id} ·" if late_failure else f"Saved turn {corrupt_id} could not be loaded."
    )
    expect(summary).to_contain_text(expected_summary)

    release()

    expect(summary).to_contain_text(expected_summary)
    download_button = page.get_by_role("button", name="Download turn JSON")
    if late_failure:
        expect(download_button).to_be_enabled()
    else:
        expect(download_button).to_be_disabled()


@pytest.mark.parametrize("late_failure", [False, True], ids=["late-success", "late-error"])
def test_late_saved_turn_response_preserves_new_run(page, saved_turns, late_failure):
    base, good_turn, corrupt_id = saved_turns
    earlier_id = corrupt_id if late_failure else good_turn["turn_id"]
    release = hold_saved_turn_request(page, base, earlier_id)

    run_button = page.get_by_role("button", name="Run task")
    task = "Calculate 13 * 17"
    page.locator("#task-input").fill(task)
    with page.expect_response(f"{base}/api/run") as pending:
        expect(run_button).to_be_enabled()
        run_button.press("Enter", timeout=5000)
    response = pending.value
    assert response.ok, response.text()
    new_turn = response.json()
    new_id = new_turn["turn_id"]

    summary = page.locator("#turn-summary")
    expect(summary).to_contain_text(f"Turn {new_id} ·")
    expect(run_button).to_be_enabled()
    release()

    expect(summary).to_contain_text(f"Turn {new_id} ·")
    expect(page.locator("#reply-text")).to_have_text(new_turn["reply"])
    expect(page.locator("#trace-list .trace-step")).to_have_count(len(new_turn["trace"]))

    download_button = page.get_by_role("button", name="Download turn JSON")
    expect(download_button).to_be_enabled()
    with page.expect_download() as pending_download:
        download_button.press("Enter", timeout=5000)
    download = pending_download.value
    assert download.suggested_filename == f"loop-agent-turn-{new_id}.json"
    assert json.loads(download.path().read_text(encoding="utf-8")) == new_turn


def test_saved_history_available_while_status_pending(page, demo_server):
    base = f"http://127.0.0.1:{demo_server.server_port}"
    turn = page.request.post(f"{base}/api/run", data={"message": "Calculate 8 * 9"}).json()
    pending = []
    page.route("**/api/status", lambda route: pending.append(route))
    page.goto(base)

    page.locator(f'[data-turn-id="{turn["turn_id"]}"]').click(timeout=2500)
    expect(page.locator("#reply-text")).to_have_text(turn["reply"])
    pending.pop().continue_()
    expect(page.locator("#system-status")).to_have_text("local · ready")
    expect(page.locator("#reply-text")).to_have_text(turn["reply"])


@pytest.mark.parametrize("status_result", ["unconfigured", "string-false", "http-503", "timeout"])
def test_live_configuration_loss_resets_mode(page, demo_server, status_result):
    modes = []

    def run(route):
        mode = route.request.post_data_json["mode"]
        modes.append(mode)
        route.fulfill(json={"mode": mode, "trace": [], "reply": "OK", "turn_id": len(modes)})

    page.route("**/api/status", lambda route: route.fulfill(json={"live_configured": True}))
    page.route("**/api/run", run)
    page.goto(f"http://127.0.0.1:{demo_server.server_port}")
    live = page.locator('[data-mode="live"]')
    demo = page.locator('[data-mode="demo"]')
    button = page.locator("#run-button")
    page.locator("#task-input").fill("Calculate 6 * 7")
    status = page.locator("#system-status")
    expect(status).to_have_text("local · ready")
    live.click()
    if status_result == "timeout":
        pending = []
        page.route("**/api/status", lambda route: pending.append(route), times=1)
    elif status_result == "http-503":
        page.route("**/api/status", lambda route: route.fulfill(status=503), times=1)
    else:
        configured = "false" if status_result == "string-false" else False
        page.route(
            "**/api/status",
            lambda route: route.fulfill(json={"live_configured": configured}),
            times=1,
        )
    button.click()
    if status_result in {"http-503", "timeout"}:
        expect(status).to_have_text("offline", timeout=7500)
        expect(live).to_have_attribute(
            "title", "Server status unavailable. Run a demo task to retry."
        )
    expect(page.locator("#reply-text")).to_have_text("OK")
    expect(page.locator("#download-trace")).to_be_enabled()
    expect(live).to_be_disabled()
    expect(page.locator(".mode-button.selected")).to_have_attribute("data-mode", "demo")
    expect(page.locator("#mode-note")).to_have_text("Fixed demo rules · no API key")
    button.click()
    expect(status).to_have_text("local · ready")
    expect(live).to_be_enabled()
    assert modes == ["live", "demo"]
    expect(demo).to_have_attribute("aria-pressed", "true")
    expect(live).to_have_attribute("aria-pressed", "false")
    expect(page.locator("#mode-note")).to_have_text("Fixed demo rules · no API key")
    live.click()
    button.click()
    expect(button).to_be_enabled()
    assert modes == ["live", "demo", "live"]
