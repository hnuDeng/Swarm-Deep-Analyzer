"""SQLite storage for the existing analysis response cache."""

import json
import logging
import sqlite3
from contextlib import closing
from pathlib import Path

APPLICATION_ID = 0x53574348


def _database(directory: Path) -> Path:
    path = directory / "analysis-cache.sqlite3"
    if path.is_symlink():
        raise OSError("Analysis cache database is a symbolic link")
    return path


def save_cached_response(directory: Path, key: str, data: dict) -> None:
    try:
        body = json.dumps(data, ensure_ascii=False)
        directory.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(_database(directory), timeout=5)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            application_id = db.execute("PRAGMA application_id").fetchone()[0]
            if application_id != APPLICATION_ID:
                if application_id or db.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone():
                    return
                db.execute("""
                    CREATE TABLE analysis_cache (
                        cache_key TEXT PRIMARY KEY, response TEXT NOT NULL
                    )
                """)
                db.execute(f"PRAGMA application_id = {APPLICATION_ID}")
            db.execute("INSERT OR REPLACE INTO analysis_cache VALUES (?, ?)", (key, body))
    except (OSError, TypeError, ValueError, sqlite3.Error):
        logging.getLogger(__name__).warning("Could not save analysis cache", exc_info=True)


def load_cached_response(directory: Path, key: str) -> tuple[dict | None, bool]:
    try:
        database = _database(directory)
        if database.is_file():
            with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=5)) as db:
                application_id = db.execute("PRAGMA application_id").fetchone()[0]
                row = db.execute("SELECT response FROM analysis_cache WHERE cache_key = ?", (key,)).fetchone() \
                    if application_id == APPLICATION_ID else None
            if row is not None:
                return json.loads(row[0]), False
    except (OSError, ValueError, sqlite3.Error):
        pass
    try:
        legacy_path = directory / f"{key}.json"
        if not legacy_path.is_symlink():
            return json.loads(legacy_path.read_text(encoding="utf-8")), True
    except (OSError, ValueError):
        pass
    return None, False
