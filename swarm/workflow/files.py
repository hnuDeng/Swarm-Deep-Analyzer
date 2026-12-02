from __future__ import annotations

import json
from html import escape
from importlib.resources import files
from itertools import count
from pathlib import Path, PureWindowsPath

from .models import MAX_DOCUMENT_BYTES, DocumentSnapshot


def local_path(value: str | Path) -> Path:
    if PureWindowsPath(value).drive.startswith("\\\\") or str(value).startswith(("//", "\\\\")) or "://" in str(value):
        raise ValueError("Use a local filesystem path")
    try:
        path = Path(value).resolve()
    except RuntimeError as exc:
        raise ValueError("Unable to resolve the selected filesystem path") from exc
    if path.drive.startswith("\\\\"):
        raise ValueError("Use a local filesystem path")
    return path


def load_document(path: str | Path | None = None) -> DocumentSnapshot:
    if path is None:
        resource = files("swarm.workflow").joinpath("fixtures").joinpath("library-notice.txt")
        return DocumentSnapshot(name=resource.name, text=resource.read_text(encoding="utf-8"), source="synthetic")
    path = local_path(path)
    if path.suffix.lower() not in {".txt", ".md"} or not path.is_file():
        raise ValueError("Provide an existing UTF-8 .txt or .md document")
    with path.open("rb") as handle:
        raw = handle.read(MAX_DOCUMENT_BYTES + 1)
    if len(raw) > MAX_DOCUMENT_BYTES:
        raise ValueError("Document exceeds the 256 KiB size limit")
    return DocumentSnapshot(name=path.name, text=raw.decode("utf-8-sig"), source="local_document")


def unique_directory(parent: Path, label: str) -> Path:
    parent.mkdir(parents=True, exist_ok=True)
    for version in count(1):
        candidate = parent / (label if version == 1 else f"{label}-v{version}")
        try:
            candidate.mkdir()
        except FileExistsError:
            continue
        return candidate
    raise RuntimeError("No available output directory")


def write_json(path: Path, record: dict) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(record, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def _citation(citation: dict, reason: str = "") -> str:
    name = escape(citation["document"])
    coordinates = f'{citation["start_line"]}–{citation["end_line"]}'
    note = f'<p>{escape(reason)}</p>' if reason else ""
    return f'<li><strong>{name}, lines {coordinates}</strong>{note}<pre>{escape(citation["quote"])}</pre></li>'


def _table(headers: tuple[str, ...], rows: list[tuple]) -> str:
    header = "".join(f"<th scope=col>{escape(value)}</th>" for value in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in row) + "</tr>" for row in rows)
    return f'<div class="table-wrap"><table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div>'


def render_html(record: dict) -> str:
    document = record["document"]
    result = record["result"]
    if result:
        verified = "".join(_citation(citation) for citation in result["verified"])
        unverified = "".join(_citation(item["citation"], item["reason"]) for item in result["unverified"])
        report = (f'<h2>Summary</h2><pre>{escape(result["summary"])}</pre>'
                  f'<h2>Verified source excerpts</h2><ol>{verified}</ol>')
        if unverified:
            report += f'<h2>Rejected citations</h2><ol>{unverified}</ol>'
    else:
        report = '<p>This run has no completed document report.</p>'
    nodes = _table(("Stage", "State", "Reason"), [
        (node["name"], node["status"], node["reason"] or "—") for node in record["nodes"]
    ])
    attempts = _table(("Stage", "Attempt", "State", "Elapsed (ms)", "Usage source", "Reason"), [
        (attempt["node"], attempt["number"], attempt["status"],
         f'{attempt["elapsed_ms"]:.2f}' if attempt["elapsed_ms"] is not None else "Unavailable",
         attempt["usage"]["source"], attempt["reason"] or "—") for attempt in record["attempts"]
    ])
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Document analysis · run {record['run_id']}</title>
<style>
body {{ margin: 0 auto; max-width: 52rem; padding: 2rem 1rem; color: #182535; background: #f8fafc; font: 1rem/1.55 system-ui, sans-serif; }}
h1,h2 {{ line-height: 1.2; }} a {{ color: #164d8a; }} pre {{ padding: .9rem; background: #e9eef6; white-space: pre-wrap; overflow-wrap: anywhere; }}
.table-wrap {{ overflow-x: auto; }} table {{ border-collapse: collapse; width: 100%; }} th,td {{ padding: .55rem .7rem; text-align: left; border-bottom: 1px solid #cbd5e1; }}
</style></head><body><main>
<p>Document workflow · Run {record['run_id']}</p><h1>{escape(document['name'])}</h1>
<p><strong>{escape(record['status'])}</strong> · {escape(document['source'])} · {escape(record['execution'])} · {escape(record['scenario'])}</p>
<p>{record['spent']} of {record['budget']} stage calls used · 0 model calls · 0 tool calls · 0 messages</p>
<p><a href="report.json">Machine-readable report</a></p>
{report}<h2>Stages</h2>{nodes}<h2>Attempt ledger</h2>{attempts}
</main></body></html>
"""


def export_report(parent: Path, record: dict, label: str | None = None) -> Path:
    rendered = render_html(record)
    directory = unique_directory(parent, label or f"run-{record['run_id']}")
    write_json(directory / "report.json", record)
    with (directory / "report.html").open("x", encoding="utf-8") as handle:
        handle.write(rendered)
    return directory
