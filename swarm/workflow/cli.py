from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path
from time import perf_counter

from .engine import WorkflowInterrupted, execute
from .files import export_report, load_document, local_path, unique_directory, write_json
from .models import REPLAY_SCENARIOS, WorkflowSpec
from .store import WorkflowStore


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run offline, resumable document analysis workflows.")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Analyze the fixture or one local text document")
    run.add_argument("document", nargs="?", help="UTF-8 .txt or .md file. Defaults to the synthetic library notice.")
    run.add_argument("--replay", choices=REPLAY_SCENARIOS, default="normal", help="Simulate an offline failure")
    batch = commands.add_parser("batch", help="Process each local text document as its own run")
    batch.add_argument("documents", nargs="+")
    for command in (run, batch):
        workflow = command.add_mutually_exclusive_group()
        workflow.add_argument("--mode", choices=("three", "single"), default="three")
        workflow.add_argument("--config", help="Local JSON file defining registered stages and dependencies")
        command.add_argument("--budget", type=int, default=8, help="Maximum stage attempts per document")
        command.add_argument("--reuse", action="store_true", help="Reuse an exactly matching successful run")
    resume = commands.add_parser("resume", help="Recover an interrupted run after its previous worker has stopped")
    inspect = commands.add_parser("inspect", help="Print a run and its attempt ledger")
    export = commands.add_parser("export", help="Write a saved run's HTML and JSON reports")
    cancel = commands.add_parser("cancel", help="Cancel pending work for a run")
    for command in (resume, inspect, export, cancel):
        command.add_argument("run_id", type=int)
    for command in (run, batch, resume, inspect, export, cancel):
        command.add_argument("--db", required=True, help="Local workflow SQLite path")
    for command in (run, batch, resume):
        command.add_argument("--workers", type=int, default=1, help="Concurrent ready stages, between 1 and 8")

    demo = commands.add_parser("demo", help="Run offline comparisons and export failure and recovery cases")
    for command in (run, batch, resume, export, demo):
        command.add_argument("--output", required=command in (batch, export, demo), help="Local report parent directory")
    return parser


def _graph(args: argparse.Namespace) -> WorkflowSpec:
    if args.config is None:
        return WorkflowSpec.default(args.mode)
    with local_path(args.config).open("rb") as handle:
        raw = handle.read(65_537)
    if len(raw) > 65_536:
        raise ValueError("Workflow config exceeds the 64 KiB size limit")
    return WorkflowSpec.model_validate_json(raw)


def _run_batch(args: argparse.Namespace, store: WorkflowStore, output: Path) -> dict:
    workflow = _graph(args)
    items = []
    for path in args.documents:
        try:
            document = load_document(path)
        except (OSError, ValueError) as exc:
            items.append({"input": path, "status": "invalid_input", "reason": str(exc)})
            continue
        run_id = store.start(document, workflow, budget=args.budget, reuse=args.reuse)
        record = execute(store, run_id, workers=args.workers)
        directory = export_report(output, record)
        items.append({"input": path, "status": record["status"], "run_id": run_id,
                      "report_directory": str(directory)})
    outcome = {"items": items}
    index = unique_directory(output, "batch")
    write_json(index / "batch.json", outcome)
    return outcome


def _demo(output: Path) -> dict:
    directory = unique_directory(output, "document-workflow-demo")
    store = WorkflowStore(directory / "workflow.sqlite3")
    document = load_document()
    three = WorkflowSpec.default()
    single = WorkflowSpec.default("single")
    results = []

    def collect(label: str, workflow: WorkflowSpec, budget: int, replay="normal", *, reuse=False) -> int:
        started = perf_counter()
        run_id = store.start(document, workflow, budget=budget, replay=replay, reuse=reuse)
        attempts_before = store.record(run_id)["spent"]
        try:
            record = execute(store, run_id)
        except WorkflowInterrupted:
            record = store.record(run_id)
        save(label, record, attempts_before, started)
        return run_id

    def save(label: str, record: dict, attempts_before: int, started: float) -> None:
        duration = (perf_counter() - started) * 1000
        report = export_report(directory, record, label)
        results.append({"case": label, "run_id": record["run_id"], "status": record["status"],
                        "new_attempts": record["spent"] - attempts_before, "total_attempts": record["spent"],
                        "wall_ms": duration, "report": f"{report.name}/report.html"})

    collect("cold-single", single, 1)
    collect("cold-three", three, 3)
    collect("warm-three", three, 3, reuse=True)
    collect("rate-limit-retry", three, 4, "rate-limit")
    collect("authentication-error", three, 4, "authentication")
    collect("malformed-json", three, 4, "bad-json")
    collect("incomplete-report", three, 4, "early-end")
    collect("forged-citation", three, 3, "forged-citation")
    collect("budget-exhausted", three, 2)
    run_id = collect("interrupted", three, 4, "interrupt")
    before = store.record(run_id)["spent"]
    started = perf_counter()
    save("resumed", execute(WorkflowStore(store.path), run_id, recover=True), before, started)
    collect("clean-restart", three, 4)
    experiment = {"document_source": "synthetic", "mode": "deterministic_local_stages_and_fixture_replay",
                  "wall_ms_scope": "Run lookup and stage execution on this machine, excluding export",
                  "outcomes": results}
    write_json(directory / "experiments.json", experiment)
    return {"report_directory": str(directory), **experiment}


def _run_command(args: argparse.Namespace) -> tuple[dict, int]:
    output = local_path(args.output) if getattr(args, "output", None) else None
    if args.command == "demo":
        return _demo(output), 0
    store = WorkflowStore(local_path(args.db), create=args.command in {"run", "batch"})
    if args.command == "batch":
        outcome = _run_batch(args, store, output)
        return outcome, int(any(item["status"] != "succeeded" for item in outcome["items"]))
    run_id = (store.start(load_document(args.document), _graph(args), budget=args.budget,
                          replay=args.replay, reuse=args.reuse) if args.command == "run" else args.run_id)
    if args.command == "cancel":
        store.cancel(run_id)
    if args.command not in {"run", "resume"}:
        record = store.record(run_id)
        if output is not None:
            record["report_directory"] = str(export_report(output, record))
        return record, 0
    try:
        record = execute(store, run_id, recover=args.command == "resume", workers=args.workers)
    except WorkflowInterrupted:
        record = store.record(run_id)
    if output is not None:
        record["report_directory"] = str(export_report(output, record))
    return record, int(record["status"] != "succeeded")


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        record, code = _run_command(args)
    except (OSError, ValueError, sqlite3.Error) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(record, indent=2))
    return code
