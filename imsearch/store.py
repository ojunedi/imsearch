"""LanceDB-backed vector store."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import lancedb
import pyarrow as pa

from .config import EMBED_DIM, LANCE_DIR, TABLE_NAME, ensure_dirs


def _schema(dim: int) -> pa.Schema:
    return pa.schema(
        [
            pa.field("message_id", pa.int64()),
            pa.field("vector", pa.list_(pa.float32(), dim)),
            pa.field("text", pa.string()),
            pa.field("date", pa.timestamp("us")),
            pa.field("chat_id", pa.int64()),
            pa.field("chat_name", pa.string()),
            pa.field("is_from_me", pa.bool_()),
            pa.field("sender", pa.string()),
            pa.field("service", pa.string()),
        ]
    )


class Store:
    def __init__(self, dim: int = EMBED_DIM, path: Path = LANCE_DIR):
        ensure_dirs()
        self.path = path
        self.dim = dim
        self.db = lancedb.connect(str(path))
        if TABLE_NAME in self.db.table_names():
            self.tbl = self.db.open_table(TABLE_NAME)
        else:
            self.tbl = self.db.create_table(TABLE_NAME, schema=_schema(dim))

    def add(self, rows: list[dict[str, Any]]) -> None:
        if rows:
            self.tbl.add(rows)

    def delete_ids(self, ids: list[int]) -> None:
        if not ids:
            return
        id_list = ",".join(str(i) for i in ids)
        self.tbl.delete(f"message_id IN ({id_list})")

    def count(self) -> int:
        return self.tbl.count_rows()

    def existing_ids(self) -> set[int]:
        if self.count() == 0:
            return set()
        rows = self.tbl.to_arrow().column("message_id").to_pylist()
        return set(rows)

    def search(
        self,
        query_vec: list[float],
        limit: int = 10,
        where: str | None = None,
    ) -> list[dict[str, Any]]:
        q = self.tbl.search(query_vec).metric("cosine").limit(limit)
        if where:
            q = q.where(where, prefilter=True)
        results: list[dict[str, Any]] = []
        for row in q.to_list():
            row.pop("vector", None)
            # cosine distance -> similarity score for readability
            dist = row.pop("_distance", None)
            if dist is not None:
                row["score"] = 1.0 - dist
            d = row.get("date")
            if isinstance(d, datetime):
                row["date"] = d.isoformat()
            results.append(row)
        return results

    def ensure_index(self) -> None:
        # IVF_PQ wants ~65k rows to fill its default 256 partitions; below that brute force is fine.
        if self.count() < 50_000:
            return
        try:
            self.tbl.create_index(
                metric="cosine",
                vector_column_name="vector",
                replace=True,
            )
        except Exception:
            pass
