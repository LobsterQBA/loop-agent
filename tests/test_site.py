import json

from agent_system.build_site import build_site


def test_recorded_site_uses_real_fresh_process_results_and_relative_assets(tmp_path):
    site = tmp_path / "site"
    build_site(site)
    html = (site / "index.html").read_text()
    assert 'data-preview="recorded"' in html
    assert 'href="./style.css"' in html
    assert 'src="./app.js"' in html
    assert 'src="/app.js"' not in html
    assert "it does not run an AI model" in html
    assert "See how an agent uses tools to finish a task." in html
    assert "2. recall after restart</button>" in html
    assert "3. try a failure</button>" in html
    examples = json.loads((site / "examples.json").read_text())["examples"]
    first, recall, failure = examples
    assert first["turn"]["tool_calls"] == 2
    assert all(
        example["turn"]["evaluation"]["trace_integrity"] == "passed"
        for example in examples
    )
    assert "launch score = 391" in recall["turn"]["reply"]
    assert "did not save" in failure["turn"]["reply"]
    assert failure["memory"]["memories"] == first["memory"]["memories"]
    for count, example in enumerate(examples, start=1):
        history = example["memory"]["turns"]
        recorded = examples[:count][::-1]
        assert len(history) == len(recorded)
        for row, source in zip(history, recorded, strict=True):
            turn = source["turn"]
            assert row["id"] == turn["turn_id"]
            assert row["user_message"] == source["message"]
            assert row["created_at"]
            for field in ("status", "mode", "model", "iterations"):
                assert row[field] == turn[field]
