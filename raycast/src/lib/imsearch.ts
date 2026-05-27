import { spawn } from "node:child_process";
import { readFile } from "node:fs/promises";
import { homedir } from "node:os";
import { join } from "node:path";

export const NOMIC_QUERY_PREFIX = "search_query: ";

const STATE_FILE = join(
  homedir(),
  "Library",
  "Application Support",
  "imsearch",
  "state.json",
);

const LOG_DIR = join(homedir(), "Library", "Logs");
const STDOUT_LOG = join(LOG_DIR, "imsearch.out.log");
const STDERR_LOG = join(LOG_DIR, "imsearch.err.log");

export class MissingIndexError extends Error {
  constructor() {
    super(
      "No imsearch index found. Run `python -m imsearch index --all --provider ollama` first.",
    );
    this.name = "MissingIndexError";
  }
}

export class UnsupportedProviderError extends Error {
  constructor(provider: string) {
    super(
      `Index built with ${provider}; Raycast only supports ollama. Re-index with --provider ollama.`,
    );
    this.name = "UnsupportedProviderError";
  }
}

export class OllamaDownError extends Error {
  constructor() {
    super("Ollama isn't running. Start it with `brew services start ollama`.");
    this.name = "OllamaDownError";
  }
}

export class SidecarStartupError extends Error {
  constructor(reason: string) {
    super(`imsearch sidecar didn't come up: ${reason}`);
    this.name = "SidecarStartupError";
  }
}

type State = { provider?: string; model?: string };

export type Hit = {
  message_id: number;
  text: string;
  date: string;
  chat_id: number;
  chat_name: string;
  is_from_me: boolean;
  sender: string;
  service: string;
  score: number;
};

export type SearchOpts = {
  limit: number;
  sender?: string;
  chat?: string;
  fromMe?: boolean | null;
  since?: string;
  until?: string;
};

export type Config = {
  endpoint: string;
  ollamaEndpoint: string;
  pythonPath: string;
  imsearchDir: string;
};

async function loadState(): Promise<State> {
  let raw: string;
  try {
    raw = await readFile(STATE_FILE, "utf-8");
  } catch (e) {
    if ((e as NodeJS.ErrnoException).code === "ENOENT")
      throw new MissingIndexError();
    throw e;
  }
  return JSON.parse(raw) as State;
}

async function getProviderModel(): Promise<{
  provider: string;
  model: string;
}> {
  const state = await loadState();
  const provider = state.provider ?? "";
  const model = state.model ?? "";
  if (provider !== "ollama")
    throw new UnsupportedProviderError(provider || "(unknown)");
  if (!model) throw new MissingIndexError();
  return { provider, model };
}

async function fetchWithTimeout(
  url: string,
  ms: number,
  init?: RequestInit,
): Promise<Response> {
  const ctrl = new AbortController();
  const t = setTimeout(() => ctrl.abort(), ms);
  try {
    return await fetch(url, { ...init, signal: ctrl.signal });
  } finally {
    clearTimeout(t);
  }
}

async function embedQuery(
  text: string,
  model: string,
  ollamaEndpoint: string,
): Promise<number[]> {
  const prefixed = model.toLowerCase().includes("nomic")
    ? NOMIC_QUERY_PREFIX + text
    : text;
  const url = `${ollamaEndpoint.replace(/\/$/, "")}/api/embed`;
  let resp: Response;
  try {
    resp = await fetchWithTimeout(url, 10_000, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model, input: [prefixed] }),
    });
  } catch (e) {
    const msg = (e as Error).message ?? "";
    if (
      msg.includes("ECONNREFUSED") ||
      msg.includes("fetch failed") ||
      msg.includes("aborted")
    )
      throw new OllamaDownError();
    throw e;
  }
  if (!resp.ok)
    throw new Error(
      `Ollama embed failed (${resp.status}): ${await resp.text()}`,
    );
  const json = (await resp.json()) as { embeddings: number[][] };
  if (!json.embeddings?.[0]?.length)
    throw new Error("Ollama returned empty embedding");
  return json.embeddings[0];
}

async function isSidecarUp(endpoint: string): Promise<boolean> {
  try {
    const r = await fetchWithTimeout(
      `${endpoint.replace(/\/$/, "")}/health`,
      400,
    );
    return r.ok;
  } catch {
    return false;
  }
}

let spawnedThisProcess = false;

async function ensureSidecarUp(cfg: Config): Promise<void> {
  if (await isSidecarUp(cfg.endpoint)) return;

  // Only attempt to spawn once per Raycast extension process. If polling fails
  // we don't want a tight retry loop respawning sidecars on every keystroke.
  if (!spawnedThisProcess) {
    spawnedThisProcess = true;
    const { openSync } = await import("node:fs");
    const out = openSync(STDOUT_LOG, "a");
    const err = openSync(STDERR_LOG, "a");
    const child = spawn(cfg.pythonPath, ["-m", "imsearch", "serve"], {
      cwd: cfg.imsearchDir,
      detached: true,
      stdio: ["ignore", out, err],
      env: { ...process.env, PYTHONUNBUFFERED: "1" },
    });
    child.on("error", () => {
      // surfaced via the polling timeout below
    });
    child.unref();
  }

  const deadline = Date.now() + 10_000;
  let lastErr = "timed out";
  while (Date.now() < deadline) {
    await new Promise((r) => setTimeout(r, 150));
    if (await isSidecarUp(cfg.endpoint)) return;
    lastErr = "polling /health";
  }
  throw new SidecarStartupError(lastErr);
}

async function callVsearch(
  endpoint: string,
  vector: number[],
  opts: SearchOpts,
): Promise<Hit[]> {
  const body: Record<string, unknown> = { vector, limit: opts.limit };
  if (opts.sender) body.sender = opts.sender;
  if (opts.chat) body.chat = opts.chat;
  if (opts.fromMe === true) body.from_me = true;
  else if (opts.fromMe === false) body.from_me = false;
  if (opts.since) body.since = opts.since;
  if (opts.until) body.until = opts.until;

  const resp = await fetchWithTimeout(
    `${endpoint.replace(/\/$/, "")}/vsearch`,
    10_000,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    },
  );
  if (!resp.ok)
    throw new Error(
      `sidecar vsearch failed (${resp.status}): ${await resp.text()}`,
    );
  const json = (await resp.json()) as { results: Hit[] };
  return json.results ?? [];
}

export async function search(
  query: string,
  opts: SearchOpts,
  cfg: Config,
): Promise<Hit[]> {
  const { model } = await getProviderModel();
  // Bring the sidecar up in parallel with embedding — both must succeed.
  const [vec] = await Promise.all([
    embedQuery(query, model, cfg.ollamaEndpoint),
    ensureSidecarUp(cfg),
  ]);
  return callVsearch(cfg.endpoint, vec, opts);
}
