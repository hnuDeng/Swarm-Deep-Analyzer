import json
import sqlite3
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pytest

from agents import extractor_agent, reviewer_agent
from main import run_deep_analysis
from swarm.types import Response


@pytest.fixture
def analysis_client():
    with patch("main.Swarm") as client_factory:
        client = client_factory.return_value
        client.run.return_value = Response(
            messages=[{"role": "assistant", "content": "first report"}],
            agent=reviewer_agent,
            context_variables={"source": "test"},
        )
        yield client


def test_cached_response_preserves_messages_and_context(tmp_path, analysis_client):
    first = run_deep_analysis("same input", cache_dir=tmp_path, quiet=True)
    cached = run_deep_analysis("same input", cache_dir=tmp_path, quiet=True)

    assert isinstance(cached, Response)
    assert cached.messages == first.messages
    assert cached.context_variables == {"source": "test"}
    assert cached.agent is reviewer_agent
    assert analysis_client.run.call_count == 1


@pytest.mark.parametrize("changed_options", [
    {"model_override": "another-model"},
    {"max_turns": 2},
])
def test_cache_separates_analysis_settings(tmp_path, analysis_client, changed_options):
    run_deep_analysis("same input", cache_dir=tmp_path, quiet=True)
    analysis_client.run.return_value = Response(
        messages=[{"role": "assistant", "content": "new settings report"}],
    )

    response = run_deep_analysis(
        "same input", cache_dir=tmp_path, quiet=True, **changed_options,
    )

    assert response.messages[-1]["content"] == "new settings report"
    assert analysis_client.run.call_count == 2


def test_cache_invalidates_when_prompt_changes(tmp_path, analysis_client, monkeypatch):
    run_deep_analysis("same input", cache_dir=tmp_path, quiet=True)
    monkeypatch.setattr(extractor_agent, "instructions", "Updated extraction rules")
    analysis_client.run.return_value = Response(
        messages=[{"role": "assistant", "content": "updated prompt report"}],
    )

    response = run_deep_analysis("same input", cache_dir=tmp_path, quiet=True)

    assert response.messages[-1]["content"] == "updated prompt report"
    assert analysis_client.run.call_count == 2


def test_does_not_write_to_unrelated_sqlite_cache_file(tmp_path):
    from swarm._legacy_cache import load_cached_response, save_cached_response
    path = tmp_path / "analysis-cache.sqlite3"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE important(marker TEXT)")
        db.execute("INSERT INTO important VALUES ('preserve')")
    original = path.read_bytes()
    save_cached_response(tmp_path, "demo", {"value": "generated"})
    assert path.read_bytes() == original
    assert load_cached_response(tmp_path, "demo") == (None, False)


def test_corrupt_cache_is_replaced(tmp_path, analysis_client):
    run_deep_analysis("same input", cache_dir=tmp_path, quiet=True)
    with closing(sqlite3.connect(tmp_path / "analysis-cache.sqlite3")) as db, db:
        db.execute("UPDATE analysis_cache SET response = '{broken'")
    analysis_client.run.return_value = Response(
        messages=[{"role": "assistant", "content": "recovered report"}],
    )

    response = run_deep_analysis("same input", cache_dir=tmp_path, quiet=True)

    assert response.messages[-1]["content"] == "recovered report"
    with closing(sqlite3.connect(tmp_path / "analysis-cache.sqlite3")) as db:
        assert json.loads(db.execute("SELECT response FROM analysis_cache").fetchone()[0])
    assert analysis_client.run.call_count == 2


def test_no_cache_ignores_existing_result(tmp_path, analysis_client):
    run_deep_analysis("same input", cache_dir=tmp_path, quiet=True)
    analysis_client.run.return_value = Response(
        messages=[{"role": "assistant", "content": "fresh report"}],
    )

    response = run_deep_analysis(
        "same input", cache_dir=tmp_path, quiet=True, no_cache=True,
    )

    assert response.messages[-1]["content"] == "fresh report"
    assert analysis_client.run.call_count == 2


def test_streaming_result_can_be_loaded_from_cache(tmp_path, analysis_client):
    final_response = analysis_client.run.return_value
    analysis_client.run.return_value = iter([
        {"content": "first report"},
        {"response": final_response},
    ])
    run_deep_analysis("same input", cache_dir=tmp_path, quiet=True, stream=True)

    cached = run_deep_analysis("same input", cache_dir=tmp_path, quiet=True)

    assert isinstance(cached, Response)
    assert cached.context_variables == {"source": "test"}
    assert cached.messages[-1]["content"] == "first report"
    assert analysis_client.run.call_count == 1


def test_unavailable_cache_does_not_prevent_analysis(tmp_path, analysis_client):
    cache_path = tmp_path / "not-a-directory"
    cache_path.write_text("occupied", encoding="utf-8")

    response = run_deep_analysis("same input", cache_dir=cache_path, quiet=True)

    assert response.messages[-1]["content"] == "first report"
    assert cache_path.read_text(encoding="utf-8") == "occupied"


def test_empty_response_does_not_crash_cache_write(tmp_path, analysis_client):
    analysis_client.run.return_value = Response()

    response = run_deep_analysis("same input", cache_dir=tmp_path, quiet=True)

    assert response.messages == []
    assert not list(tmp_path.iterdir())


def test_dynamic_prompts_bypass_cache(tmp_path, analysis_client, monkeypatch):
    monkeypatch.setattr(extractor_agent, "instructions", lambda context: "Dynamic rules")
    run_deep_analysis("same input", cache_dir=tmp_path, quiet=True)
    analysis_client.run.return_value = Response(
        messages=[{"role": "assistant", "content": "dynamic prompt report"}],
    )

    response = run_deep_analysis("same input", cache_dir=tmp_path, quiet=True)

    assert response.messages[-1]["content"] == "dynamic prompt report"
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("messages", [[None], ["not a message"], [{}]])
def test_malformed_cached_messages_trigger_analysis(tmp_path, analysis_client, messages):
    run_deep_analysis("same input", cache_dir=tmp_path, quiet=True)
    with closing(sqlite3.connect(tmp_path / "analysis-cache.sqlite3")) as db, db:
        db.execute("UPDATE analysis_cache SET response = ?", (json.dumps({
            "messages": messages, "context_variables": {}, "agent_name": None,
        }),))
    analysis_client.run.return_value = Response(
        messages=[{"role": "assistant", "content": "recovered report"}],
    )

    response = run_deep_analysis("same input", cache_dir=tmp_path, quiet=True)

    assert response.messages[-1]["content"] == "recovered report"
    assert analysis_client.run.call_count == 2


def test_cache_write_failure_does_not_hide_analysis(tmp_path, analysis_client):
    with patch("swarm._legacy_cache.sqlite3.connect", side_effect=sqlite3.OperationalError("cache locked")):
        response = run_deep_analysis("same input", cache_dir=tmp_path, quiet=True)

    assert response.messages[-1]["content"] == "first report"


def test_file_cache_is_read_only_compatible(tmp_path, analysis_client):
    run_deep_analysis("same input", cache_dir=tmp_path, quiet=True)
    database = tmp_path / "analysis-cache.sqlite3"
    with closing(sqlite3.connect(database)) as db:
        digest, response_body = db.execute("SELECT cache_key, response FROM analysis_cache").fetchone()
    database.unlink()
    legacy_path = tmp_path / f"{digest}.json"
    legacy_read = Path.read_text

    def read_existing_cache(path, *args, **kwargs):
        if path == legacy_path:
            return response_body
        return legacy_read(path, *args, **kwargs)

    with patch("swarm._legacy_cache.Path.read_text", new=read_existing_cache):
        response = run_deep_analysis("same input", cache_dir=tmp_path, quiet=True)

    assert response.messages[-1]["content"] == "first report"
    assert analysis_client.run.call_count == 1
    assert [path.name for path in tmp_path.iterdir()] == ["analysis-cache.sqlite3"]
