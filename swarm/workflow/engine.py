from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

from pydantic import ValidationError

from .models import Citation, DocumentReport, DocumentSnapshot, Extraction, Node
from .stages import REGISTERED_STAGES, extract, rejection_reason, report, summarize, verify
from .store import Reservation, RunDefinition, WorkflowStore


class WorkflowInterrupted(InterruptedError):
    """Fixture stopped after reserving a stage, before committing its result."""


class StageFailure(Exception):
    def __init__(self, reason: str, *, retryable: bool = False):
        super().__init__(reason)
        self.retryable = retryable


def _append_forgery(document: DocumentSnapshot, extraction: Extraction) -> Extraction:
    quote = "The library opens at midnight."
    if document.text.splitlines()[0] == quote:
        quote = "The library opens at dawn."
    citation = Citation(document=document.name, start_line=1, end_line=1, quote=quote)
    return Extraction(citations=(*extraction.citations, citation))


def _perform(definition: RunDefinition, node: Node, reservation: Reservation) -> str:
    stages = {entry.name: entry.stage for entry in definition.workflow.nodes}
    inputs = tuple(REGISTERED_STAGES[stages[parent]][1].model_validate_json(payload)
                   for parent, payload in zip(node.after, reservation.inputs, strict=True))
    stage, contract = REGISTERED_STAGES[node.stage]
    replay = definition.replay
    if node.stage in {"extract", "brief"}:
        if replay == "rate-limit" and reservation.number == 1:
            raise StageFailure("Fixture rate limit", retryable=True)
        if replay == "authentication":
            raise StageFailure("Fixture authentication rejected")
    if replay == "interrupt" and node.stage in {"verify", "brief"} and reservation.number == 1:
        raise WorkflowInterrupted("Fixture stopped before committing the document stage")

    document = definition.document
    if node.stage == "brief" and replay == "forged-citation":
        verification = verify(document, (_append_forgery(document, extract(document)),))
        result = report(document, (verification,))
    else:
        result = stage(document, inputs)
        if isinstance(result, Extraction) and replay == "forged-citation":
            result = _append_forgery(document, result)
    raw = result.model_dump_json()
    if node.stage in {"verify", "brief"} and replay == "bad-json":
        raw = '{"incomplete":'
    if isinstance(result, DocumentReport) and replay == "early-end":
        raw = "{}"

    validated = contract.model_validate_json(raw)
    if isinstance(validated, DocumentReport):
        _validate_report(definition, validated)
    return validated.model_dump_json()


def _validate_report(definition: RunDefinition, report: DocumentReport) -> None:
    document = definition.document
    lines = document.text.splitlines()
    if not report.verified or any(rejection_reason(document, lines, item) for item in report.verified):
        raise StageFailure("Final report requires valid source citations")
    if any(rejection_reason(document, lines, item.citation) != item.reason for item in report.unverified):
        raise StageFailure("Final report contains inconsistent citation diagnostics")
    if report.summary != summarize(report.verified):
        raise StageFailure("Final summary differs from its verified excerpts")


def _execute_node(store: WorkflowStore, run_id: int, definition: RunDefinition, node: Node) -> bool:
    reservation = store.reserve(run_id, node.name)
    if reservation is None:
        return False
    started = perf_counter()
    try:
        output = _perform(definition, node, reservation)
    except ValidationError:
        store.finish(reservation.id, elapsed_ms=(perf_counter() - started) * 1000,
                     reason="Invalid or incomplete stage output")
    except StageFailure as exc:
        store.finish(reservation.id, elapsed_ms=(perf_counter() - started) * 1000,
                     reason=str(exc), retryable=exc.retryable)
    else:
        store.finish(reservation.id, elapsed_ms=(perf_counter() - started) * 1000, output=output)
    return True


def execute(store: WorkflowStore, run_id: int, *, recover: bool = False, workers: int = 1) -> dict:
    if type(workers) is not int or not 1 <= workers <= 8:
        raise ValueError("Worker count must be an integer between 1 and 8")
    definition = store.definition(run_id)
    store.check_version(definition)
    with store.execution_lock(run_id):
        return _schedule(store, run_id, definition, recover, workers)


def _schedule(store: WorkflowStore, run_id: int, definition: RunDefinition, recover: bool, workers: int) -> dict:
    if recover:
        store.recover(run_id)
    by_name = {node.name: node for node in definition.workflow.nodes}

    def run_node(node: Node) -> bool:
        return _execute_node(store, run_id, definition, node)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        while True:
            record = store.record(run_id)
            ready = [by_name[row["name"]] for row in record["nodes"] if row["status"] in {"ready", "retry_wait"}]
            if not ready or not any(list(pool.map(run_node, ready))):
                return store.record(run_id)
