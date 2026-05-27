# imsearch — semantic search over macOS Messages

Local semantic search across your Messages history. Reads `~/Library/Messages/chat.db`
read-only, embeds each message, stores the vectors in LanceDB (embedded, single directory,
no server).

Two embedding providers:

- `--provider gemini` (default) — `gemini-embedding-001` via the Google API. Top-tier quality, but
  the free tier is rate-limited; full-history indexing of a large archive is slow.
- `--provider ollama` — `nomic-embed-text` running locally via Ollama. Free, no quota, fast on
  Apple Silicon, same 768 output dim. Use this when you want to index everything.

## Prereqs

- Full Disk Access for your terminal (System Settings → Privacy & Security → Full Disk Access).
  Without this, the script can't read `chat.db`.
- For `--provider gemini`: `GOOGLE_API_KEY` in `.env` (already in the parent directory).
- For `--provider ollama`: Ollama running locally and the model pulled:
  ```bash
  brew services start ollama   # or: ollama serve
  ollama pull nomic-embed-text
  ```

## Install

Dependencies are already in the shared `.venv`. To run, use:

```bash
/Users/omerjunedi/Documents/agents/.venv/bin/python -m imsearch <command>
```

## Commands

```bash
# A scope flag is required so you don't accidentally burn the free Gemini quota.

# Recommended for full archives: index everything locally with Ollama (no quota, ~minutes)
python -m imsearch index --all --provider ollama

# Or scope to a window with Gemini for best quality on a smaller slice
python -m imsearch index --since 2025-01-01

# Quick test
python -m imsearch index --limit 2000 --provider ollama

# Search
python -m imsearch search "where did we agree to meet for dinner"
python -m imsearch search "flight confirmation" --from-others -n 5
python -m imsearch search "my address" --from-me
python -m imsearch search "venmo" --chat "Mom" --since 2024-01-01

# State
python -m imsearch status
python -m imsearch reset
```

## How it works

- Reads `chat.db` directly (read-only SQLite over `file:?mode=ro`).
- For messages whose plain `text` column is NULL (the common case on modern macOS),
  parses Apple's `attributedBody` typedstream blob to recover the original text.
- Filters reactions, system messages, empty bodies.
- Batches 100 messages per `embed_content` call, exponential backoff on 429s.
- Persists `{message_id → last seen}` to `~/Library/Application Support/imsearch/state.json`
  so re-runs only embed new messages.

## Files

- Index: `~/Library/Application Support/imsearch/lance/`
- State: `~/Library/Application Support/imsearch/state.json`

## Raycast

The Raycast extension under `raycast/` calls Ollama directly for query embedding and
auto-spawns `python -m imsearch serve` as a tiny vector-search sidecar on first use —
nothing to start manually. See `raycast/README.md` for setup.

The `serve` command is now sidecar-only: it exposes `POST /vsearch` (vector + filters in,
ranked hits out) and `GET /health`. The old all-in-one `GET /search?q=...` endpoint is
gone — clients embed their own queries.

## Tradeoffs

- `gemini-embedding-001` is the strongest available, but free-tier rate limits make
  full-history indexing of large archives slow. Use `--since` or `--limit` to scope.
- `nomic-embed-text` (Ollama) is fully local with no rate limits — the practical answer for
  indexing your entire archive. Quality is excellent (top of MTEB for its size) and matches
  the Gemini schema dimension (768), so the LanceDB table doesn't change.
- The index is locked to the provider/model it was built with — mixing embedding spaces
  produces garbage. Use `reset` then re-index to switch.
