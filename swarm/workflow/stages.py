from __future__ import annotations

from types import MappingProxyType
from typing import Callable, Mapping

from .models import Citation, DocumentReport, DocumentSnapshot, Extraction, UnverifiedCitation, Verification


StageOutput = Extraction | Verification | DocumentReport
StageFunction = Callable[[DocumentSnapshot, tuple[StageOutput, ...]], StageOutput]
EXCERPT_LIMIT = 6


def extract(document: DocumentSnapshot, inputs: tuple[StageOutput, ...] = ()) -> Extraction:
    citations = []
    for line_number, line in enumerate(document.text.splitlines(), start=1):
        if line.strip():
            citations.append(Citation(document=document.name, start_line=line_number, end_line=line_number, quote=line))
        if len(citations) == EXCERPT_LIMIT:
            break
    return Extraction(citations=tuple(citations))


def rejection_reason(document: DocumentSnapshot, lines: list[str], citation: Citation) -> str | None:
    if citation.document != document.name:
        return "Citation names a different document"
    if not 1 <= citation.start_line <= citation.end_line <= len(lines):
        return "Citation line range is outside the snapshot"
    if "\n".join(lines[citation.start_line - 1:citation.end_line]) != citation.quote:
        return "Quoted text differs from the snapshot"
    return None


def verify(document: DocumentSnapshot, inputs: tuple[StageOutput, ...]) -> Verification:
    lines = document.text.splitlines()
    verified = []
    unverified = []
    for result in inputs:
        if not isinstance(result, Extraction):
            raise TypeError("Verification requires extraction output")
        for citation in result.citations:
            reason = rejection_reason(document, lines, citation)
            if reason is None:
                verified.append(citation)
            else:
                unverified.append(UnverifiedCitation(citation=citation, reason=reason))
    return Verification(
        verified=tuple(dict.fromkeys(verified)), unverified=tuple(dict.fromkeys(unverified)),
    )


def report(document: DocumentSnapshot, inputs: tuple[StageOutput, ...]) -> DocumentReport:
    verified, unverified = {}, {}
    for result in inputs:
        if not isinstance(result, Verification):
            raise TypeError("Reporting requires verification output")
        verified.update(dict.fromkeys(result.verified))
        unverified.update(dict.fromkeys(result.unverified))
    return DocumentReport(verified=tuple(verified), unverified=tuple(unverified), summary=summarize(tuple(verified)))


def summarize(citations: tuple[Citation, ...]) -> str:
    return "\n".join(citation.quote.strip() for citation in citations[:EXCERPT_LIMIT])


def brief(document: DocumentSnapshot, inputs: tuple[StageOutput, ...]) -> DocumentReport:
    return report(document, (verify(document, (extract(document),)),))


REGISTERED_STAGES: Mapping[str, tuple[StageFunction, type[StageOutput]]] = MappingProxyType({
    "extract": (extract, Extraction),
    "verify": (verify, Verification),
    "report": (report, DocumentReport),
    "brief": (brief, DocumentReport),
})
