"""CLI entry point: python -m imsearch [index|search|status|reset] ..."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime

from dotenv import load_dotenv

from .config import LANCE_DIR, STATE_FILE
from .pipeline import index_messages, search


def _parse_date(s: str) -> datetime:
    for fmt in ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    raise argparse.ArgumentTypeError(f"invalid date: {s!r} (try YYYY-MM-DD)")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="imsearch",
        description="Semantic search over macOS Messages.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("index", help="Embed and index messages")
    pi.add_argument("--limit", type=int, default=None, help="Max messages to index")
    pi.add_argument("--since", type=_parse_date, default=None, help="Only messages after YYYY-MM-DD")
    pi.add_argument("--all", action="store_true", help="Index the full history (slow, may exhaust free quota)")
    pi.add_argument("--reset", action="store_true", help="Wipe existing index first")
    pi.add_argument("--provider", choices=["gemini", "ollama"], default="gemini",
                    help="Embedding provider (default: gemini)")
    pi.add_argument("--model", default=None,
                    help="Model name (default: gemini-embedding-001 / nomic-embed-text)")

    ps = sub.add_parser("search", help="Run a semantic query")
    ps.add_argument("query", help="Search text")
    ps.add_argument("-n", "--limit", type=int, default=10)
    ps.add_argument("--sender", default=None, help="Filter by sender (phone/email or 'me')")
    ps.add_argument("--chat", default=None, help="Substring match on chat name")
    ps.add_argument("--from-me", action="store_true")
    ps.add_argument("--from-others", action="store_true")
    ps.add_argument("--since", type=_parse_date, default=None)
    ps.add_argument("--until", type=_parse_date, default=None)
    ps.add_argument("--provider", choices=["gemini", "ollama"], default=None,
                    help="Override provider (defaults to whatever the index was built with)")
    ps.add_argument("--model", default=None, help="Override model name")

    sub.add_parser("status", help="Show index stats")
    sub.add_parser("reset", help="Delete the local index")

    pv = sub.add_parser("serve", help="Run a localhost HTTP search server (for Raycast etc.)")
    pv.add_argument("--host", default="127.0.0.1")
    pv.add_argument("--port", type=int, default=8765)
    return p


def _format_hit(hit: dict) -> str:
    date = hit.get("date", "")
    if isinstance(date, str) and "T" in date:
        date = date.replace("T", " ")[:19]
    chat = hit.get("chat_name") or "(unknown chat)"
    who = hit.get("sender") or ("me" if hit.get("is_from_me") else "?")
    score = hit.get("score")
    score_s = f"{score:.3f}" if isinstance(score, float) else "-"
    text = (hit.get("text") or "").replace("\n", " ")
    if len(text) > 240:
        text = text[:240] + "…"
    return f"[{score_s}] {date} | {who} in {chat}\n        {text}"


def cmd_index(args: argparse.Namespace) -> int:
    if args.limit is None and args.since is None and not args.all:
        print(
            "Pass --since YYYY-MM-DD, --limit N, or --all. "
            "A full index can exceed the free Gemini quota; pick a scope explicitly.",
            file=sys.stderr,
        )
        return 2
    try:
        summary = index_messages(
            limit=args.limit,
            since=args.since,
            reset=args.reset,
            provider=args.provider,
            model=args.model,
        )
    except (RuntimeError, PermissionError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(
        f"indexed={summary['indexed']} "
        f"skipped_existing={summary['skipped_existing']} "
        f"last_rowid={summary['last_rowid']} "
        f"total_rows={summary['total_rows']}"
    )
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    from_me: bool | None = None
    if args.from_me and args.from_others:
        print("--from-me and --from-others are mutually exclusive", file=sys.stderr)
        return 2
    if args.from_me:
        from_me = True
    elif args.from_others:
        from_me = False
    hits = search(
        args.query,
        limit=args.limit,
        sender=args.sender,
        chat=args.chat,
        from_me=from_me,
        since=args.since,
        until=args.until,
        provider=args.provider,
        model=args.model,
    )
    if not hits:
        print("(no results)")
        return 0
    for h in hits:
        print(_format_hit(h))
    return 0


def cmd_status(_args: argparse.Namespace) -> int:
    from .store import Store

    store = Store()
    n = store.count()
    state = {}
    if STATE_FILE.exists():
        import json

        state = json.loads(STATE_FILE.read_text())
    print(f"index_path: {LANCE_DIR}")
    print(f"rows: {n}")
    print(f"state: {state}")
    return 0


def cmd_reset(_args: argparse.Namespace) -> int:
    import shutil

    if LANCE_DIR.exists():
        shutil.rmtree(LANCE_DIR)
    if STATE_FILE.exists():
        STATE_FILE.unlink()
    print("index reset")
    return 0


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    # Also load .env from the parent agents dir if present.
    from pathlib import Path

    parent_env = Path(__file__).resolve().parents[2] / ".env"
    if parent_env.exists():
        load_dotenv(parent_env, override=False)

    parser = _build_parser()
    args = parser.parse_args(argv)
    handlers = {
        "index": cmd_index,
        "search": cmd_search,
        "status": cmd_status,
        "reset": cmd_reset,
        "serve": cmd_serve,
    }
    return handlers[args.cmd](args)


def cmd_serve(args: argparse.Namespace) -> int:
    from .server import serve

    serve(host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
