# iMessage Semantic Search — Raycast extension

Front-end for [`imsearch`](../README.md). The extension calls Ollama directly for query
embedding, and auto-spawns a tiny Python vector-search sidecar on first use — you never
have to start anything manually.

## Setup

1. Make sure Ollama is running (it's already the embedder for indexing):
   ```bash
   brew services start ollama
   ollama pull nomic-embed-text  # if you haven't already
   ```

2. Build the index once (re-run whenever you want fresh messages):
   ```bash
   /Users/omerjunedi/Documents/agents/.venv/bin/python -m imsearch index --all --provider ollama
   ```

3. Install and launch the extension in dev mode:
   ```bash
   cd /Users/omerjunedi/Documents/agents/search/raycast
   npm install
   npm run dev
   ```
   Raycast picks up the extension automatically — trigger it with "Search Messages".

4. To install permanently: `npm run build`, then in Raycast → Settings → Extensions →
   "+" → Add Local Extension → point at this folder.

First query after boot pays ~2-3 s while the sidecar starts; subsequent queries are ~60 ms.
The sidecar persists detached across Raycast invocations until reboot.

## How it works

```
Raycast extension ──fetch──> Ollama (localhost:11434)          [query embedding]
       │
       └──fetch──> imsearch sidecar (localhost:8765, auto-spawned)  [LanceDB vector search]
```

- Reads `~/Library/Application Support/imsearch/state.json` to find which model the index
  was built with, then calls Ollama at `/api/embed` to embed each query (with the
  `search_query:` prefix when the model is `nomic-embed-text`).
- If `localhost:8765` doesn't respond, spawns `python -m imsearch serve` detached and polls
  `/health` until it's up. Logs go to `~/Library/Logs/imsearch.{out,err}.log`.
- POSTs the query vector + filters to the sidecar's `/vsearch`, which runs a cosine search
  over LanceDB and returns ranked hits.

Only Ollama-built indexes are supported. For Gemini, the old all-in-one `imsearch serve`
contract is gone — re-index with `--provider ollama` (recommended for full archives anyway).

## Configuration

Preferences exposed in Raycast Settings → Extensions → iMessage Semantic Search:
- **Max Results** — defaults to 20
- **Sidecar Endpoint** — defaults to `http://127.0.0.1:8765`
- **Ollama Endpoint** — defaults to `http://127.0.0.1:11434`
- **Python Path** — interpreter used to auto-spawn the sidecar
- **imsearch Directory** — `cwd` for the spawned sidecar (must contain the `imsearch` package)
