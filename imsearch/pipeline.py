"""Indexing and search orchestration."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

from messages.contacts import get_contact_name
from messages.db import DEFAULT_DB_PATH, _extract_text_from_attributed_body
from messages.models import apple_time_to_datetime
from tqdm import tqdm

from .config import EMBED_BATCH, STATE_FILE, ensure_dirs
from .embed import Embedder, get_embedder
from .store import Store


def _connect_chat_db(path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    if not path.exists():
        raise FileNotFoundError(f"Messages database not found: {path}")
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    except sqlite3.OperationalError as e:
        if "unable to open" in str(e).lower():
            raise PermissionError(
                "Cannot read Messages database. Grant Full Disk Access to your "
                "terminal in System Settings → Privacy & Security → Full Disk Access."
            ) from e
        raise
    conn.row_factory = sqlite3.Row
    return conn


def _load_state() -> dict[str, Any]:
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text())
    return {}


def _save_state(state: dict[str, Any]) -> None:
    ensure_dirs()
    STATE_FILE.write_text(json.dumps(state, indent=2, default=str))


def _chat_name_map(conn: sqlite3.Connection) -> dict[int, str]:
    """Best-effort label for each chat ROWID — group name, or resolved contact name for 1:1s."""
    rows = conn.execute(
        """
        SELECT c.ROWID AS chat_id,
               c.display_name AS display_name,
               c.chat_identifier AS identifier
        FROM chat c
        """
    ).fetchall()
    out: dict[int, str] = {}
    for r in rows:
        name = r["display_name"]
        if not name and r["identifier"]:
            name = get_contact_name(r["identifier"]) or r["identifier"]
        out[r["chat_id"]] = name or ""
    return out


def _handle_map(conn: sqlite3.Connection) -> dict[int, str]:
    """Map handle ROWID -> human-readable sender (contact name, or raw identifier)."""
    rows = conn.execute("SELECT ROWID, id FROM handle").fetchall()
    out: dict[int, str] = {}
    for r in rows:
        out[r["ROWID"]] = get_contact_name(r["id"]) or r["id"]
    return out


def iter_messages(
    conn: sqlite3.Connection,
    *,
    after_rowid: int = 0,
    since: datetime | None = None,
    limit: int | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield indexable messages, in ascending ROWID order."""
    chats = _chat_name_map(conn)
    handles = _handle_map(conn)

    sql = """
        SELECT m.ROWID, m.text, m.attributedBody, m.date,
               m.is_from_me, m.handle_id, m.service,
               cmj.chat_id
        FROM message m
        LEFT JOIN chat_message_join cmj ON m.ROWID = cmj.message_id
        WHERE m.ROWID > ?
          AND (m.associated_message_type IS NULL OR m.associated_message_type = 0)
          AND m.item_type = 0
          AND m.is_empty = 0
    """
    params: list[Any] = [after_rowid]
    if since is not None:
        # date is nanoseconds since 2001-01-01 UTC
        epoch_2001 = datetime(2001, 1, 1).timestamp()
        ns = int((since.timestamp() - epoch_2001) * 1_000_000_000)
        sql += " AND m.date > ?"
        params.append(ns)
    sql += " ORDER BY m.ROWID ASC"
    if limit is not None:
        sql += " LIMIT ?"
        params.append(limit)

    for row in conn.execute(sql, params):
        text = row["text"]
        if not text and row["attributedBody"]:
            text = _extract_text_from_attributed_body(row["attributedBody"])
        if not text:
            continue
        # U+FFFC is Apple's attachment placeholder. Strip it and require real content.
        text = text.replace("￼", "").strip()
        if not text:
            continue
        sender = None
        if not row["is_from_me"] and row["handle_id"]:
            sender = handles.get(row["handle_id"])
        yield {
            "message_id": int(row["ROWID"]),
            "text": text,
            "date": apple_time_to_datetime(row["date"]),
            "chat_id": int(row["chat_id"]) if row["chat_id"] is not None else -1,
            "chat_name": chats.get(row["chat_id"], "") if row["chat_id"] else "",
            "is_from_me": bool(row["is_from_me"]),
            "sender": sender or ("me" if row["is_from_me"] else ""),
            "service": row["service"] or "",
        }


def index_messages(
    *,
    limit: int | None = None,
    since: datetime | None = None,
    reset: bool = False,
    provider: str = "gemini",
    model: str | None = None,
    chat_db_path: Path = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Index messages into the vector store. Resumable across runs."""
    state = {} if reset else _load_state()

    # Lock provider+model to whatever the index was built with — mixing embedding spaces
    # silently produces garbage search results.
    embedder = get_embedder(provider, model=model)
    used_model = embedder.model  # type: ignore[attr-defined]
    prior_provider = state.get("provider")
    prior_model = state.get("model")
    if prior_provider and (prior_provider != provider or prior_model != used_model) and not reset:
        raise RuntimeError(
            f"Index was built with {prior_provider}/{prior_model}; refusing to mix "
            f"with {provider}/{used_model}. Pass --reset to rebuild."
        )

    conn = _connect_chat_db(chat_db_path)
    store = Store()
    if reset:
        if store.count() > 0:
            store.tbl.delete("message_id >= 0")
    existing = store.existing_ids() if not reset else set()
    # Source of truth for "where we left off" is LanceDB, not state.json — guards against
    # a crash that left state ahead of the store.
    store_max = max(existing) if existing else 0
    after_rowid = min(int(state.get("last_indexed_rowid", 0)), store_max) if existing else 0

    # Count target work for the progress bar.
    count_sql = """
        SELECT COUNT(*) FROM message m
        WHERE m.ROWID > ?
          AND (m.associated_message_type IS NULL OR m.associated_message_type = 0)
          AND m.item_type = 0
          AND m.is_empty = 0
          AND (m.text IS NOT NULL OR m.attributedBody IS NOT NULL)
    """
    count_params: list[Any] = [after_rowid]
    if since is not None:
        epoch_2001 = datetime(2001, 1, 1).timestamp()
        ns = int((since.timestamp() - epoch_2001) * 1_000_000_000)
        count_sql += " AND m.date > ?"
        count_params.append(ns)
    total_candidate = conn.execute(count_sql, count_params).fetchone()[0]
    if limit is not None:
        total_candidate = min(total_candidate, limit)

    indexed = 0
    skipped = 0
    last_rowid = after_rowid
    batch: list[dict[str, Any]] = []

    pbar = tqdm(total=total_candidate, desc="indexing", unit="msg")
    try:
        for msg in iter_messages(
            conn, after_rowid=after_rowid, since=since, limit=limit
        ):
            pbar.update(1)
            if msg["message_id"] in existing:
                skipped += 1
                # Safe to advance past — already in the store.
                last_rowid = max(last_rowid, msg["message_id"])
                continue
            batch.append(msg)
            if len(batch) >= EMBED_BATCH:
                _flush(batch, embedder, store)
                indexed += len(batch)
                # Only advance after a successful flush. A crash here leaves last_rowid
                # at the prior committed point so the failed batch gets re-attempted.
                last_rowid = max(last_rowid, max(b["message_id"] for b in batch))
                batch.clear()
                _save_state({"last_indexed_rowid": last_rowid, "provider": provider, "model": used_model})
        if batch:
            _flush(batch, embedder, store)
            indexed += len(batch)
            last_rowid = max(last_rowid, max(b["message_id"] for b in batch))
            batch.clear()
    finally:
        pbar.close()
        _save_state({"last_indexed_rowid": last_rowid, "provider": provider, "model": used_model})

    store.ensure_index()
    return {
        "indexed": indexed,
        "skipped_existing": skipped,
        "last_rowid": last_rowid,
        "total_rows": store.count(),
    }


def _flush(batch: list[dict[str, Any]], embedder: Embedder, store: Store) -> None:
    texts = [b["text"] for b in batch]
    vecs = embedder.embed(texts, task_type="RETRIEVAL_DOCUMENT")
    rows = []
    for b, v in zip(batch, vecs):
        rows.append({**b, "vector": v})
    store.add(rows)


def search(
    query: str,
    *,
    limit: int = 10,
    sender: str | None = None,
    chat: str | None = None,
    from_me: bool | None = None,
    since: datetime | None = None,
    until: datetime | None = None,
    provider: str | None = None,
    model: str | None = None,
) -> list[dict[str, Any]]:
    # Default to whatever the index was built with; mismatched embedding spaces produce garbage.
    state = _load_state()
    if provider is None:
        provider = state.get("provider", "gemini")
    if model is None:
        model = state.get("model")
    embedder = get_embedder(provider, model=model)
    qvec = embedder.embed([query], task_type="RETRIEVAL_QUERY")[0]
    store = Store()
    clauses: list[str] = []
    if sender:
        # match either resolved sender id or "me"
        clauses.append(f"sender = '{sender.replace(chr(39), chr(39) * 2)}'")
    if chat:
        c = chat.replace("'", "''")
        clauses.append(f"chat_name LIKE '%{c}%'")
    if from_me is True:
        clauses.append("is_from_me = true")
    elif from_me is False:
        clauses.append("is_from_me = false")
    if since is not None:
        clauses.append(f"date >= timestamp '{since.isoformat()}'")
    if until is not None:
        clauses.append(f"date <= timestamp '{until.isoformat()}'")
    where = " AND ".join(clauses) if clauses else None
    return store.search(qvec, limit=limit, where=where)
