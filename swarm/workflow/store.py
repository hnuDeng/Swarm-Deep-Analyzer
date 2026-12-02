from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from .models import (
    REPLAY_SCENARIOS, STAGE_VERSIONS, WORKFLOW_VERSION, DocumentSnapshot, Replay,
    WorkflowSpec,
)


APPLICATION_ID = 0x53574431
SCHEMA = ("""
CREATE TABLE runs (
    id INTEGER PRIMARY KEY,
    cache_key TEXT NOT NULL,
    snapshot TEXT NOT NULL,
    definition TEXT NOT NULL,
    versions TEXT NOT NULL,
    replay TEXT NOT NULL,
    budget INTEGER NOT NULL CHECK (budget >= 0),
    spent INTEGER NOT NULL DEFAULT 0 CHECK (spent <= budget)
)
""", "CREATE INDEX runs_cache_key ON runs(cache_key)", """
CREATE TABLE nodes (
    run_id INTEGER NOT NULL REFERENCES runs(id),
    name TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    reason TEXT,
    output TEXT,
    PRIMARY KEY (run_id, name)
)
""", """
CREATE TABLE attempts (
    id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL,
    node TEXT NOT NULL,
    number INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'running',
    reason TEXT,
    elapsed_ms REAL,
    FOREIGN KEY (run_id, node) REFERENCES nodes(run_id, name),
    UNIQUE (run_id, node, number)
)
""")


@dataclass(frozen=True)
class RunDefinition:
    document: DocumentSnapshot
    workflow: WorkflowSpec
    replay: Replay
    versions: dict


@dataclass(frozen=True)
class Reservation:
    id: int
    number: int
    inputs: tuple[str, ...]


class WorkflowStore:
    def __init__(self, path: Path, *, create: bool = True):
        self.path = Path(path).resolve()
        self._open_mode = "rwc" if create else "rw"
        if create:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        elif not self.path.is_file():
            raise ValueError("Workflow database does not exist")
        with self._transaction(write=create) as db:
            application_id = db.execute("PRAGMA application_id").fetchone()[0]
            if application_id == APPLICATION_ID:
                return
            if not create or application_id or db.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone():
                raise ValueError("The selected file is not a workflow database")
            for statement in SCHEMA:
                db.execute(statement)
            db.execute(f"PRAGMA application_id = {APPLICATION_ID}")

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(f"{self.path.as_uri()}?mode={self._open_mode}", uri=True, timeout=10.0)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        return db

    @contextmanager
    def execution_lock(self, run_id: int):
        """Hold a per-run OS lock across recovery and scheduling."""
        path = self.path.with_name(f"{self.path.name}-run-{run_id}.lock")
        if path.is_symlink():
            raise OSError("Workflow lock path is a symbolic link")
        with path.open("a+b") as handle:
            handle.seek(0)
            try:
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise ValueError(f"Workflow run {run_id} is already executing or its lock is unavailable") from exc
            # The OS releases the lock on descriptor close or process termination.
            yield

    @contextmanager
    def _transaction(self, *, write: bool) -> Iterator[sqlite3.Connection]:
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db

    @staticmethod
    def _versions(workflow: WorkflowSpec) -> dict:
        return {
            "workflow": WORKFLOW_VERSION,
            "stages": {node.stage: STAGE_VERSIONS[node.stage] for node in workflow.nodes},
        }

    def start(self, document: DocumentSnapshot, workflow: WorkflowSpec, *, budget: int,
              replay: Replay = "normal", reuse: bool = False) -> int:
        if type(budget) is not int or not 0 <= budget <= 256:
            raise ValueError("Call budget must be an integer between 0 and 256")
        if replay not in REPLAY_SCENARIOS:
            raise ValueError(f"Unknown replay scenario {replay!r}")
        snapshot = document.model_dump_json()
        definition = workflow.model_dump_json()
        versions = json.dumps(self._versions(workflow), sort_keys=True)
        cache_key = hashlib.sha256(json.dumps([snapshot, definition, versions, budget, replay]).encode()).hexdigest()
        with self._transaction(write=True) as db:
            if reuse:
                cached = db.execute("""
                    SELECT id FROM runs WHERE cache_key = ? AND NOT EXISTS (
                        SELECT 1 FROM nodes WHERE run_id = runs.id AND status != 'succeeded'
                    ) ORDER BY id DESC LIMIT 1
                """, (cache_key,)).fetchone()
                if cached is not None:
                    return cached["id"]
            run_id = db.execute("""
                INSERT INTO runs (cache_key, snapshot, definition, versions, replay, budget)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (cache_key, snapshot, definition, versions, replay, budget)).lastrowid
            db.executemany("INSERT INTO nodes (run_id, name) VALUES (?, ?)",
                           [(run_id, node.name) for node in workflow.nodes])
            self._refresh(db, run_id, workflow)
            return run_id

    @staticmethod
    def _run(db: sqlite3.Connection, run_id: int) -> sqlite3.Row:
        row = db.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            raise ValueError(f"No workflow run with ID {run_id}")
        return row

    def definition(self, run_id: int) -> RunDefinition:
        with self._transaction(write=False) as db:
            row = self._run(db, run_id)
        return RunDefinition(
            DocumentSnapshot.model_validate_json(row["snapshot"]),
            WorkflowSpec.model_validate_json(row["definition"]),
            row["replay"], json.loads(row["versions"]),
        )

    def check_version(self, definition: RunDefinition) -> None:
        if definition.versions != self._versions(definition.workflow):
            raise ValueError("Saved workflow versions differ. Start a new run for the current version.")

    @staticmethod
    def _refresh(db: sqlite3.Connection, run_id: int, workflow: WorkflowSpec) -> None:
        run = WorkflowStore._run(db, run_id)
        nodes = {node.name: node for node in workflow.nodes}
        states = dict(db.execute("SELECT name, status FROM nodes WHERE run_id = ?", (run_id,)))
        for name in workflow.ordered_names():
            if states[name] not in {"pending", "ready", "retry_wait"}:
                continue
            dependencies = {states[parent] for parent in nodes[name].after}
            status, reason = None, None
            if dependencies & {"failed", "blocked", "cancelled"}:
                status, reason = "blocked", "An upstream node did not succeed"
            elif dependencies <= {"succeeded"}:
                if run["spent"] == run["budget"]:
                    status, reason = "blocked", "Call budget exhausted"
                elif states[name] == "pending":
                    status = "ready"
            if status is not None:
                db.execute("UPDATE nodes SET status = ?, reason = ? WHERE run_id = ? AND name = ?",
                           (status, reason, run_id, name))
                states[name] = status

    def reserve(self, run_id: int, node_name: str) -> Reservation | None:
        with self._transaction(write=True) as db:
            run = self._run(db, run_id)
            workflow = WorkflowSpec.model_validate_json(run["definition"])
            nodes = {node.name: node for node in workflow.nodes}
            if node_name not in nodes:
                raise ValueError(f"Unknown node {node_name!r} for run {run_id}")
            self._refresh(db, run_id, workflow)
            row = db.execute("SELECT status FROM nodes WHERE run_id = ? AND name = ?",
                             (run_id, node_name)).fetchone()
            if row["status"] not in {"ready", "retry_wait"}:
                return None
            db.execute("UPDATE runs SET spent = spent + 1 WHERE id = ?", (run_id,))
            db.execute("UPDATE nodes SET status = 'running', reason = NULL WHERE run_id = ? AND name = ?",
                       (run_id, node_name))
            number = db.execute("SELECT COUNT(*) + 1 FROM attempts WHERE run_id = ? AND node = ?",
                                (run_id, node_name)).fetchone()[0]
            attempt = db.execute("INSERT INTO attempts (run_id, node, number) VALUES (?, ?, ?)",
                                 (run_id, node_name, number))
            inputs = tuple(db.execute("SELECT output FROM nodes WHERE run_id = ? AND name = ?",
                                      (run_id, parent)).fetchone()[0] for parent in nodes[node_name].after)
            self._refresh(db, run_id, workflow)
            return Reservation(attempt.lastrowid, number, inputs)

    def finish(self, attempt_id: int, *, elapsed_ms: float, output: str | None = None,
               reason: str | None = None, retryable: bool = False) -> bool:
        with self._transaction(write=True) as db:
            attempt = db.execute("SELECT * FROM attempts WHERE id = ? AND status = 'running'",
                                 (attempt_id,)).fetchone()
            if attempt is None:
                return False
            run_id, node_name = attempt["run_id"], attempt["node"]
            workflow = WorkflowSpec.model_validate_json(self._run(db, run_id)["definition"])
            node = next(node for node in workflow.nodes if node.name == node_name)
            failures = db.execute("""
                SELECT COUNT(*) FROM attempts WHERE run_id = ? AND node = ? AND status = 'retry_wait'
            """, (run_id, node_name)).fetchone()[0]
            if output is not None:
                status = "succeeded"
            else:
                status = "retry_wait" if retryable and failures + 1 < node.max_attempts else "failed"
            db.execute("UPDATE attempts SET status = ?, reason = ?, elapsed_ms = ? WHERE id = ?",
                       (status, reason, elapsed_ms, attempt_id))
            db.execute("UPDATE nodes SET status = ?, reason = ?, output = ? WHERE run_id = ? AND name = ?",
                       (status, reason, output, run_id, node_name))
            self._refresh(db, run_id, workflow)
            return True

    def recover(self, run_id: int) -> None:
        with self._transaction(write=True) as db:
            workflow = WorkflowSpec.model_validate_json(self._run(db, run_id)["definition"])
            db.execute("""
                UPDATE attempts SET status = 'interrupted', reason = 'Stopped before stage commit'
                WHERE run_id = ? AND status = 'running'
            """, (run_id,))
            db.execute("UPDATE nodes SET status = 'pending' WHERE run_id = ? AND status = 'running'", (run_id,))
            self._refresh(db, run_id, workflow)

    def cancel(self, run_id: int) -> None:
        with self._transaction(write=True) as db:
            self._run(db, run_id)
            db.execute("""
                UPDATE attempts SET status = 'cancelled', reason = 'Cancelled by operator'
                WHERE run_id = ? AND status = 'running'
            """, (run_id,))
            db.execute("""
                UPDATE nodes SET status = 'cancelled', reason = 'Cancelled by operator'
                WHERE run_id = ? AND status IN ('pending', 'ready', 'running', 'retry_wait')
            """, (run_id,))

    def record(self, run_id: int) -> dict:
        with self._transaction(write=False) as db:
            run = self._run(db, run_id)
            workflow = WorkflowSpec.model_validate_json(run["definition"])
            document = DocumentSnapshot.model_validate_json(run["snapshot"])
            nodes = {row["name"]: dict(row) for row in db.execute(
                "SELECT name, status, reason, output FROM nodes WHERE run_id = ?", (run_id,)
            )}
            attempts = [dict(row) for row in db.execute("""
                SELECT node, number, status, reason, elapsed_ms FROM attempts WHERE run_id = ? ORDER BY id
            """, (run_id,))]
        status = run_status({node["status"] for node in nodes.values()})
        usage = {"model_calls": 0, "tool_calls": 0, "messages": 0, "tokens": None, "cost": None}
        for attempt in attempts:
            if attempt["elapsed_ms"] is None:
                source = "unavailable"
            else:
                source = "local" if run["replay"] == "normal" else "fixture"
            attempt["usage"] = {**usage, "source": source}
        return {
            "run_id": run_id, "status": status, "budget": run["budget"], "spent": run["spent"],
            "workflow": workflow.model_dump(mode="json"), "versions": json.loads(run["versions"]),
            "execution": "local" if run["replay"] == "normal" else "fixture_replay", "scenario": run["replay"],
            "document": {"name": document.name, "source": document.source,
                         "sha256": document.digest, "lines": len(document.text.splitlines())},
            "nodes": [{key: value for key, value in nodes[name].items() if key != "output"}
                      for name in workflow.ordered_names()],
            "attempts": attempts, "usage": usage,
            "result": json.loads(nodes[workflow.sinks()[0]]["output"]) if status == "succeeded" else None,
        }


def run_status(states: set[str]) -> str:
    if states == {"succeeded"}:
        return "succeeded"
    for state in ("running", "ready", "retry_wait", "pending", "cancelled", "failed", "blocked"):
        if state in states:
            return state
    raise ValueError("Run does not have any nodes")
