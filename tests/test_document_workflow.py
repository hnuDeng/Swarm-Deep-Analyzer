import json
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import pytest

from swarm.workflow.cli import main
from swarm.workflow.engine import WorkflowInterrupted, execute
from swarm.workflow.files import load_document
from swarm.workflow.models import Citation, DocumentSnapshot, Extraction, Node, WorkflowSpec
from swarm.workflow.stages import verify
from swarm.workflow.store import WorkflowStore


def snapshot(text="The library opens at nine.\nThe lift is near the main entrance."):
    return DocumentSnapshot(name="notice.txt", text=text, source="synthetic")


@pytest.fixture
def store(tmp_path):
    return WorkflowStore(tmp_path / "workflow.sqlite3")


@pytest.mark.parametrize("nodes, message", [
    ((Node(name="report", stage="report", after=("missing",)),), "missing"),
    ((Node(name="again", stage="verify", after=("again",)),), "cycle"),
    ((Node(name="report", stage="report", after=("extract",)),
      Node(name="extract", stage="extract")), "expects"),
    ((Node(name="report", stage="brief"), Node(name="report", stage="brief")), "duplicate"),
    ((Node(name="extraction", stage="extract"),), "final document report"),
])
def test_invalid_graph(nodes, message):
    with pytest.raises(ValueError, match=message):
        WorkflowSpec(nodes=nodes)


def test_unknown_stage_is_rejected():
    with pytest.raises(ValueError, match="brief"):
        Node(name="external", stage="shell")


def test_concurrent_recovery_cannot_interrupt_an_active_executor(store, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from swarm.workflow import engine

    run_id = store.start(snapshot(), WorkflowSpec.default(), budget=4, replay="interrupt")
    with pytest.raises(WorkflowInterrupted):
        execute(store, run_id)
    entered, release = Event(), Event()
    original = engine._perform

    def hold_verify(definition, node, reservation):
        if node.name == "verify":
            entered.set()
            assert release.wait(10)
        return original(definition, node, reservation)

    monkeypatch.setattr(engine, "_perform", hold_verify)
    other_store = WorkflowStore(store.path, create=False)
    with ThreadPoolExecutor(1) as pool:
        active = pool.submit(execute, store, run_id, recover=True)
        try:
            assert entered.wait(10)
            with pytest.raises(ValueError, match="already executing"):
                execute(other_store, run_id, recover=True)
        finally:
            release.set()
        assert active.result()["status"] == "succeeded"


def test_recovers_interrupted_attempt_without_repeating_completed_nodes(store):
    run_id = store.start(snapshot(), WorkflowSpec.default(), budget=4, replay="interrupt")
    with pytest.raises(WorkflowInterrupted):
        execute(store, run_id)
    pending = store.record(run_id)
    assert pending["status"] == "running"
    assert pending["result"] is None
    assert [(row["node"], row["status"]) for row in pending["attempts"]] == [
        ("extract", "succeeded"), ("verify", "running"),
    ]

    reopened = WorkflowStore(store.path)
    result = execute(reopened, run_id, recover=True)
    assert result["status"] == "succeeded"
    assert result["spent"] == 4
    assert [(row["node"], row["status"]) for row in result["attempts"]] == [
        ("extract", "succeeded"), ("verify", "interrupted"),
        ("verify", "succeeded"), ("report", "succeeded"),
    ]
    assert result["attempts"][1]["usage"]["tokens"] is None
    assert result["attempts"][1]["usage"]["source"] == "unavailable"


def test_two_reservations_cannot_spend_the_same_budget(store):
    graph = WorkflowSpec(nodes=(
        Node(name="left", stage="extract"), Node(name="right", stage="extract"),
        Node(name="verify", stage="verify", after=("left", "right")),
        Node(name="report", stage="report", after=("verify",)),
    ))
    run_id = store.start(snapshot(), graph, budget=1)
    with ThreadPoolExecutor(max_workers=2) as workers:
        reservations = list(workers.map(lambda name: store.reserve(run_id, name), ("left", "right")))
    assert sum(reservation is not None for reservation in reservations) == 1
    record = store.record(run_id)
    assert record["spent"] == len(record["attempts"]) == 1


@pytest.mark.parametrize("scenario,budget,status,attempts", [
    ("rate-limit", 4, "succeeded", ["retry_wait", "succeeded", "succeeded", "succeeded"]),
    ("rate-limit", 1, "blocked", ["retry_wait"]),
    ("authentication", 4, "failed", ["failed"]),
    ("bad-json", 4, "failed", ["succeeded", "failed"]),
    ("early-end", 4, "failed", ["succeeded", "succeeded", "failed"]),
    ("normal", 2, "blocked", ["succeeded", "succeeded"]),
])
def test_ledger_and_completion_contract(store, scenario, budget, status, attempts):
    workflow = WorkflowSpec.default()
    run_id = store.start(snapshot(), workflow, budget=budget, replay=scenario)
    report = execute(store, run_id)
    assert report["status"] == status
    assert [item["status"] for item in report["attempts"]] == attempts
    assert (report["result"] is not None) == (status == "succeeded")
    assert report["usage"] == {"model_calls": 0, "tool_calls": 0, "messages": 0, "tokens": None, "cost": None}
    if status == "blocked":
        assert any(node["reason"] == "Call budget exhausted" for node in report["nodes"])


def test_reports_forged_literal_separately(store):
    run_id = store.start(snapshot(), WorkflowSpec.default(), budget=3, replay="forged-citation")
    record = execute(store, run_id)
    assert record["status"] == "succeeded"
    assert record["result"]["verified"][0]["quote"] == "The library opens at nine."
    assert record["result"]["unverified"][0]["reason"] == "Quoted text differs from the snapshot"
    assert "opens at midnight" not in record["result"]["summary"]


def test_forgery_scenario_applies_to_single_stage_and_respects_real_text(store):
    document = snapshot("The library opens at midnight.")
    run_id = store.start(document, WorkflowSpec.default("single"), budget=1, replay="forged-citation")
    result = execute(store, run_id)["result"]
    assert result["summary"] == document.text
    assert len(result["unverified"]) == 1


def test_warm_cache_reuses_only_the_exact_completed_run(store):
    graph = WorkflowSpec.default()
    run_id = store.start(snapshot(), graph, budget=3, reuse=True)
    result = execute(store, run_id)
    assert store.start(snapshot(), graph, budget=3, reuse=True) == run_id
    assert execute(store, run_id) == result
    assert store.start(snapshot("Different document."), graph, budget=3, reuse=True) != run_id
    assert store.start(snapshot(), WorkflowSpec.default("single"), budget=3, reuse=True) != run_id


def test_cli_exports_escaped_html_and_isolates_batch_errors(tmp_path, capsys):
    good = tmp_path / "local.txt"
    good.write_text("<script>alert('test')</script> is quoted in the exhibit.", encoding="utf-8")
    bad = tmp_path / "unreadable.txt"
    bad.write_bytes(b"\xff")
    ledger = tmp_path / "cli.sqlite3"
    output = tmp_path / "batch-output"
    assert main(["batch", "--db", str(ledger), "--output", str(output), str(bad), str(good)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert [item["status"] for item in report["items"]] == ["invalid_input", "succeeded"]
    path = Path(report["items"][1]["report_directory"])
    html = (path / "report.html").read_text(encoding="utf-8")
    assert "<script>" not in html
    assert "&lt;script&gt;" in html
    data = json.loads((path / "report.json").read_text(encoding="utf-8"))
    assert data["document"]["source"] == "local_document"
    assert main(["export", "--db", str(ledger), "--output", str(output), str(data["run_id"])]) == 0
    assert path.exists()
    assert path.with_name(path.name + "-v2").exists()


def test_unrelated_database_is_untouched(tmp_path):
    ledger = tmp_path / "unrelated.sqlite3"
    with closing(sqlite3.connect(ledger)) as db:
        db.execute("CREATE TABLE local_records (name TEXT)")
    before = ledger.read_bytes()
    with pytest.raises(ValueError, match="workflow database"):
        WorkflowStore(ledger)
    assert ledger.read_bytes() == before


def test_inspect_with_missing_db_does_not_create_file(tmp_path, capsys):
    ledger = tmp_path / "missing.sqlite3"
    assert main(["inspect", "--db", str(ledger), "1"]) == 2
    assert "does not exist" in capsys.readouterr().err
    assert not ledger.exists()


def test_custom_configuration_runs_through_cli(tmp_path, capsys):
    config = tmp_path / "custom-workflow.json"
    config.write_text(json.dumps({"nodes": [
        {"name": "reviewed-excerpts", "stage": "verify", "after": ["candidate-excerpts"]},
        {"name": "candidate-excerpts", "stage": "extract"},
        {"name": "final-report", "stage": "report", "after": ["reviewed-excerpts"]},
    ]}), encoding="utf-8")
    ledger = tmp_path / "custom.sqlite3"
    assert main(["run", "--db", str(ledger), "--config", str(config), "--budget", "3", "--workers", "2"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert [row["node"] for row in report["attempts"]] == ["candidate-excerpts", "reviewed-excerpts", "final-report"]


def test_resume_uses_saved_document_and_rejects_stale_commit(store, tmp_path):
    path = tmp_path / "leaflet.md"
    path.write_text("Unchanged checkpoint.", encoding="utf-8")
    run_id = store.start(load_document(path), WorkflowSpec.default("single"), budget=2)
    reservation = store.reserve(run_id, "report")
    path.write_text("New content on disk.", encoding="utf-8")
    result = execute(store, run_id, recover=True)
    assert result["result"]["summary"] == "Unchanged checkpoint."
    assert not store.finish(reservation.id, elapsed_ms=0, output="{}")
    assert store.record(run_id) == result


def test_abrupt_worker_process_exit_preserves_committed_stage(store):
    run_id = store.start(snapshot(), WorkflowSpec.default(), budget=4)
    worker = """
import os
import sys
from pathlib import Path
from swarm.workflow import engine
from swarm.workflow.store import WorkflowStore

original = engine._perform

def stop_before_verify(definition, node, reservation):
    if node.stage == 'verify':
        os._exit(37)
    return original(definition, node, reservation)

engine._perform = stop_before_verify
engine.execute(WorkflowStore(Path(sys.argv[1]), create=False), int(sys.argv[2]))
"""
    completed = subprocess.run([sys.executable, "-c", worker, str(store.path), str(run_id)], timeout=15)
    assert completed.returncode == 37
    result = execute(WorkflowStore(store.path, create=False), run_id, recover=True)
    assert result["status"] == "succeeded"
    assert [(row["node"], row["status"]) for row in result["attempts"]] == [
        ("extract", "succeeded"), ("verify", "interrupted"),
        ("verify", "succeeded"), ("report", "succeeded"),
    ]


def test_cancel_rejects_late_result_without_replaying(store):
    run_id = store.start(snapshot(), WorkflowSpec.default(), budget=3)
    reservation = store.reserve(run_id, "extract")
    store.cancel(run_id)
    assert not store.finish(reservation.id, elapsed_ms=0, output="{}")
    report = execute(store, run_id, recover=True)
    assert report["status"] == "cancelled"
    assert report["spent"] == 1
    assert report["attempts"][0]["status"] == "cancelled"


def test_literal_citations_check_name_range_and_exact_multiline_text():
    document = snapshot(" First line \r\nSecond line\r\n")
    citations = (
        Citation(document=document.name, start_line=1, end_line=2, quote=" First line \nSecond line"),
        Citation(document=document.name, start_line=1, end_line=3, quote=" First line \nSecond line"),
        Citation(document="../notice.txt", start_line=1, end_line=1, quote=" First line "),
        Citation(document=document.name, start_line=1, end_line=1, quote="First line"),
    )
    results = verify(document, (Extraction(citations=citations),))
    assert results.verified == citations[:1]
    assert [item.reason for item in results.unverified] == [
        "Citation line range is outside the snapshot", "Citation names a different document",
        "Quoted text differs from the snapshot",
    ]


def test_actual_parallel_scheduler_respects_budget_and_completes(store):
    graph = WorkflowSpec(nodes=(
        Node(name="summary", stage="report", after=("verify",)),
        Node(name="verify", stage="verify", after=("left", "right")),
        Node(name="left", stage="extract"), Node(name="right", stage="extract"),
    ))
    assert execute(store, store.start(snapshot(), graph, budget=3), workers=2)["status"] == "blocked"
    result = execute(store, store.start(snapshot(), graph, budget=4), workers=2)
    assert result["status"] == "succeeded"
    assert result["spent"] == 4
    assert {row["node"] for row in result["attempts"][:2]} == {"left", "right"}
    assert [row["node"] for row in result["attempts"][2:]] == ["verify", "summary"]


def test_offline_demo_has_no_network_and_labels_replays(tmp_path, monkeypatch, capsys):
    def unavailable(*args, **kwargs):
        pytest.fail("Network access attempted during the offline workflow")

    monkeypatch.setattr("socket.socket.connect", unavailable)
    monkeypatch.setattr("socket.socket.connect_ex", unavailable)
    monkeypatch.setattr("socket.getaddrinfo", unavailable)
    monkeypatch.setattr("swarm.core.OpenAI", unavailable)
    assert main(["demo", "--output", str(tmp_path)]) == 0
    result = json.loads(capsys.readouterr().out)
    outcomes = {case["case"]: case for case in result["outcomes"]}
    assert len(outcomes) == 12
    assert outcomes["warm-three"]["new_attempts"] == 0
    assert outcomes["resumed"]["new_attempts"] < outcomes["clean-restart"]["new_attempts"]
    directory = Path(result["report_directory"])
    report = json.loads((directory / "forged-citation" / "report.json").read_text(encoding="utf-8"))
    assert report["execution"] == "fixture_replay"
    assert report["result"]["unverified"]
    assert (directory / "experiments.json").is_file()
