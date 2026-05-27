"""Localhost vector-search sidecar. Owns the LanceDB connection only — no embedder loaded.

Clients embed the query themselves (e.g. the Raycast extension hits Ollama directly) and
POST the resulting vector to /vsearch. Designed to be auto-spawned by the Raycast extension."""

from __future__ import annotations

import json
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from .pipeline import _load_state
from .store import Store


def _parse_date(s: str | None) -> datetime | None:
    if not s:
        return None
    for fmt in ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def _build_where(body: dict[str, Any]) -> str | None:
    clauses: list[str] = []
    if body.get("sender"):
        s = str(body["sender"]).replace("'", "''")
        clauses.append(f"sender = '{s}'")
    if body.get("chat"):
        c = str(body["chat"]).replace("'", "''")
        clauses.append(f"chat_name LIKE '%{c}%'")
    if body.get("from_me") is True:
        clauses.append("is_from_me = true")
    elif body.get("from_me") is False:
        clauses.append("is_from_me = false")
    since = _parse_date(body.get("since"))
    until = _parse_date(body.get("until"))
    if since:
        clauses.append(f"date >= timestamp '{since.isoformat()}'")
    if until:
        clauses.append(f"date <= timestamp '{until.isoformat()}'")
    return " AND ".join(clauses) if clauses else None


def _make_handler(store: Store):  # type: ignore[no-untyped-def]
    state = _load_state()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args: Any) -> None:
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, default=str).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            u = urlparse(self.path)
            if u.path == "/health":
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "rows": store.count(),
                        "provider": state.get("provider"),
                        "model": state.get("model"),
                    },
                )
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            u = urlparse(self.path)
            if u.path != "/vsearch":
                self._send_json(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length) or b"{}")
            except (ValueError, json.JSONDecodeError):
                self._send_json(400, {"error": "invalid json"})
                return

            vec = body.get("vector")
            if not isinstance(vec, list) or not vec:
                self._send_json(400, {"error": "missing 'vector' (list[float])"})
                return
            try:
                limit = int(body.get("limit", 20))
            except (ValueError, TypeError):
                limit = 20
            limit = max(1, min(limit, 100))

            try:
                results = store.search(vec, limit=limit, where=_build_where(body))
                self._send_json(200, {"results": results})
            except Exception as e:
                self._send_json(500, {"error": str(e)})

    return Handler


def serve(host: str = "127.0.0.1", port: int = 8765) -> None:
    """Run the vector-search sidecar. Blocks until interrupted."""
    store = Store()
    handler = _make_handler(store)
    server = ThreadingHTTPServer((host, port), handler)
    state = _load_state()
    print(
        f"imsearch sidecar listening on http://{host}:{port}  "
        f"(provider={state.get('provider')}, model={state.get('model')}, rows={store.count()})"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down")
        server.server_close()
