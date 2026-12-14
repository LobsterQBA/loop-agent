import json
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

from playwright.sync_api import expect

from agent_system.build_site import build_site


def test_recorded_history_restores_and_downloads_earlier_turn(page, tmp_path):
    site = tmp_path / "loop-agent"
    build_site(site)
    examples = json.loads((site / "examples.json").read_text())["examples"]
    earlier = examples[1]["turn"]

    # Serve the Pages artifact under its project path without the agent API.
    handler = partial(SimpleHTTPRequestHandler, directory=str(tmp_path))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            page.goto(f"http://127.0.0.1:{server.server_port}/loop-agent/")
            expect(page.locator("#turn-history button")).to_have_count(1)
            page.get_by_role("button", name="3. try a failure").click()
            expect(page.locator("#turn-history button")).to_have_count(3)
            card = page.locator(f'[data-turn-id="{earlier["turn_id"]}"]')
            expect(card).to_be_enabled()
            card.click()
            expect(page.locator("#task-input")).to_have_value(examples[1]["message"])
            expect(page.locator("#reply-text")).to_have_text(earlier["reply"])
            expect(page.locator("#trace-list > *")).to_have_count(len(earlier["trace"]))
            expect(page.locator("#turn-history button")).to_have_count(2)
            with page.expect_download() as download:
                page.get_by_role("button", name="Download turn JSON").press("Enter")
            assert json.loads(download.value.path().read_text()) == earlier
        finally:
            server.shutdown()
            thread.join()
