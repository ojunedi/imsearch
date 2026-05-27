import {
  Action,
  ActionPanel,
  Icon,
  List,
  Toast,
  getPreferenceValues,
  open,
  showToast,
} from "@raycast/api";
import { usePromise } from "@raycast/utils";
import { useState } from "react";
import {
  Config,
  Hit,
  MissingIndexError,
  OllamaDownError,
  SidecarStartupError,
  UnsupportedProviderError,
  search,
} from "./lib/imsearch";

type Prefs = {
  limit?: string;
  endpoint?: string;
  ollamaEndpoint?: string;
  pythonPath?: string;
  imsearchDir?: string;
};

export default function Command() {
  const prefs = getPreferenceValues<Prefs>();
  const limit = Number(prefs.limit) || 20;
  const cfg: Config = {
    endpoint: prefs.endpoint || "http://127.0.0.1:8765",
    ollamaEndpoint: prefs.ollamaEndpoint || "http://127.0.0.1:11434",
    pythonPath:
      prefs.pythonPath || "/Users/omerjunedi/Documents/agents/.venv/bin/python",
    imsearchDir:
      prefs.imsearchDir || "/Users/omerjunedi/Documents/agents/search",
  };

  const [query, setQuery] = useState("");

  const { data, isLoading, error } = usePromise(
    async (q: string): Promise<Hit[]> =>
      q.trim().length >= 2 ? search(q, { limit }, cfg) : [],
    [query],
    {
      execute: query.trim().length >= 2,
      onError: async (e) => {
        const { title, message } = describeError(e);
        await showToast({ style: Toast.Style.Failure, title, message });
      },
    },
  );

  const hits = data ?? [];

  return (
    <List
      isLoading={isLoading}
      searchText={query}
      onSearchTextChange={setQuery}
      throttle
      searchBarPlaceholder="Semantic search across your messages…"
      isShowingDetail
    >
      {!isLoading && query.trim().length < 2 ? (
        <List.EmptyView
          icon={Icon.MagnifyingGlass}
          title="Type at least 2 characters"
          description="Try “running late”, “asking for money”, “plans this weekend”."
        />
      ) : hits.length === 0 && !isLoading && !error ? (
        <List.EmptyView icon={Icon.MagnifyingGlass} title="No matches" />
      ) : (
        hits.map((h, i) => <Result key={`${h.message_id}-${i}`} hit={h} />)
      )}
    </List>
  );
}

function describeError(e: Error): { title: string; message: string } {
  if (e instanceof OllamaDownError) {
    return {
      title: "Ollama isn't running",
      message: "Start it: `brew services start ollama`",
    };
  }
  if (e instanceof SidecarStartupError) {
    return {
      title: "Sidecar didn't start",
      message:
        "Check pythonPath/imsearchDir in extension preferences, or see ~/Library/Logs/imsearch.err.log",
    };
  }
  if (e instanceof UnsupportedProviderError) {
    return { title: "Unsupported provider", message: e.message };
  }
  if (e instanceof MissingIndexError) {
    return {
      title: "No index found",
      message: "Run `python -m imsearch index --all --provider ollama`",
    };
  }
  return { title: "Search failed", message: e.message };
}

function Result({ hit }: { hit: Hit }) {
  const who = hit.sender || (hit.is_from_me ? "me" : "?");
  const where = hit.chat_name || "(unknown chat)";
  const date = new Date(hit.date);
  const dateStr = isNaN(date.getTime()) ? hit.date : date.toLocaleString();
  const score = hit.score !== undefined ? hit.score.toFixed(3) : undefined;
  const title = hit.text.length > 80 ? hit.text.slice(0, 80) + "…" : hit.text;

  const detailMd = [
    `> ${escapeMd(hit.text)}`,
    "",
    `**From:** ${who}`,
    `**Chat:** ${where}`,
    `**Date:** ${dateStr}`,
    score ? `**Similarity:** ${score}` : "",
  ]
    .filter(Boolean)
    .join("\n\n");

  return (
    <List.Item
      title={title}
      subtitle={who}
      accessories={[{ text: where }, ...(score ? [{ tag: score }] : [])]}
      detail={<List.Item.Detail markdown={detailMd} />}
      actions={
        <ActionPanel>
          <Action.CopyToClipboard
            title="Copy Message Text"
            content={hit.text}
          />
          <Action
            title="Open Messages.app"
            icon={Icon.Message}
            shortcut={{ modifiers: ["cmd"], key: "o" }}
            onAction={() => open("messages://")}
          />
          <Action.CopyToClipboard
            title="Copy Sender"
            shortcut={{ modifiers: ["cmd", "shift"], key: "c" }}
            content={who}
          />
          <Action.CopyToClipboard
            title="Copy as Markdown"
            shortcut={{ modifiers: ["cmd"], key: "m" }}
            content={`> ${hit.text}\n\n— ${who} in ${where} (${dateStr})`}
          />
        </ActionPanel>
      }
    />
  );
}

function escapeMd(s: string): string {
  return s.replace(/([\\`*_{}\[\]()#+\-.!>])/g, "\\$1");
}
