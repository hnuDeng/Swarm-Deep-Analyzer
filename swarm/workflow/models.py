from __future__ import annotations

import hashlib
from graphlib import CycleError, TopologicalSorter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


MAX_DOCUMENT_BYTES = 256 * 1024
MAX_NODES = 32
Stage = Literal["extract", "verify", "report", "brief"]
Replay = Literal["normal", "rate-limit", "authentication", "bad-json", "early-end", "forged-citation", "interrupt"]
REPLAY_SCENARIOS = ("normal", "rate-limit", "authentication", "bad-json", "early-end", "forged-citation", "interrupt")
WORKFLOW_VERSION = 1
STAGE_VERSIONS = {"extract": 1, "verify": 1, "report": 1, "brief": 1}


class Contract(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)


class DocumentSnapshot(Contract):
    name: str = Field(min_length=1, max_length=255)
    text: str = Field(min_length=1)
    source: Literal["synthetic", "local_document"]

    @model_validator(mode="after")
    def validate_document(self) -> DocumentSnapshot:
        if self.name in {".", ".."} or any(char in self.name for char in "\\/:\0\r\n"):
            raise ValueError("Document name must be a local basename")
        if not self.text.strip() or "\0" in self.text:
            raise ValueError("Document must contain nonempty UTF-8 text")
        if len(self.text.encode("utf-8")) > MAX_DOCUMENT_BYTES:
            raise ValueError("Document exceeds the size limit")
        return self

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


class Node(Contract):
    name: str = Field(pattern=r"^[a-z][a-z0-9-]{0,39}$")
    stage: Stage
    after: tuple[str, ...] = ()
    max_attempts: int = Field(default=2, ge=1, le=5)


class WorkflowSpec(Contract):
    nodes: tuple[Node, ...] = Field(min_length=1, max_length=MAX_NODES)

    @model_validator(mode="after")
    def validate_graph(self) -> WorkflowSpec:
        by_name = {node.name: node for node in self.nodes}
        if len(by_name) != len(self.nodes):
            raise ValueError("Workflow has duplicate node names")
        for node in self.nodes:
            if len(set(node.after)) != len(node.after):
                raise ValueError(f"Node {node.name!r} has duplicate dependencies")
            missing = set(node.after) - by_name.keys()
            if missing:
                raise ValueError(f"Node {node.name!r} has missing dependencies {sorted(missing)}")
        try:
            self.ordered_names()
        except CycleError as exc:
            raise ValueError("Workflow has a dependency cycle") from exc
        for node in self.nodes:
            inputs = tuple(by_name[name].stage for name in node.after)
            if node.stage in {"extract", "brief"} and inputs:
                raise ValueError(f"Node {node.name!r} expects the source document only")
            if node.stage == "verify" and (not inputs or set(inputs) != {"extract"}):
                raise ValueError(f"Node {node.name!r} expects extraction outputs")
            if node.stage == "report" and (not inputs or set(inputs) != {"verify"}):
                raise ValueError(f"Node {node.name!r} expects verification outputs")
        sinks = self.sinks()
        if len(sinks) != 1 or by_name[sinks[0]].stage not in {"report", "brief"}:
            raise ValueError("Workflow must have one final document report")
        return self

    def ordered_names(self) -> tuple[str, ...]:
        return tuple(TopologicalSorter({node.name: node.after for node in self.nodes}).static_order())

    def sinks(self) -> tuple[str, ...]:
        dependencies = {name for node in self.nodes for name in node.after}
        return tuple(node.name for node in self.nodes if node.name not in dependencies)

    @classmethod
    def default(cls, mode: Literal["three", "single"] = "three") -> WorkflowSpec:
        if mode == "single":
            return cls(nodes=(Node(name="report", stage="brief"),))
        if mode != "three":
            raise ValueError(f"Unknown workflow mode {mode!r}")
        return cls(nodes=(
            Node(name="extract", stage="extract"),
            Node(name="verify", stage="verify", after=("extract",)),
            Node(name="report", stage="report", after=("verify",)),
        ))


class Citation(Contract):
    document: str = Field(min_length=1, max_length=255)
    start_line: int
    end_line: int
    quote: str = Field(min_length=1, max_length=MAX_DOCUMENT_BYTES)


class UnverifiedCitation(Contract):
    citation: Citation
    reason: str


class Extraction(Contract):
    citations: tuple[Citation, ...]


class Verification(Contract):
    verified: tuple[Citation, ...]
    unverified: tuple[UnverifiedCitation, ...]


class DocumentReport(Verification):
    summary: str
