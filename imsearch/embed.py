"""Embedding clients. Two providers: Gemini (cloud, free tier with quotas) and Ollama (local, no quota)."""

from __future__ import annotations

import os
import random
import time
from typing import Literal, Protocol

from .config import EMBED_BATCH, EMBED_DIM, MAX_TEXT_CHARS

TaskType = Literal["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"]


class Embedder(Protocol):
    dim: int
    def embed(self, texts: list[str], task_type: TaskType = "RETRIEVAL_DOCUMENT") -> list[list[float]]: ...


def _clip(text: str) -> str:
    text = text.strip()
    if len(text) > MAX_TEXT_CHARS:
        text = text[:MAX_TEXT_CHARS]
    return text


class GeminiEmbedder:
    """Google `gemini-embedding-001` via the genai SDK. Subject to free-tier rate limits."""

    def __init__(self, api_key: str | None = None, model: str = "gemini-embedding-001", dim: int = EMBED_DIM):
        from google import genai

        key = api_key or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("GOOGLE_API_KEY not set")
        self.client = genai.Client(api_key=key)
        self.model = model
        self.dim = dim

    def embed(self, texts: list[str], task_type: TaskType = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
        if not texts:
            return []
        prepared = [_clip(t) for t in texts]
        out: list[list[float]] = []
        for i in range(0, len(prepared), EMBED_BATCH):
            out.extend(self._embed_once(prepared[i : i + EMBED_BATCH], task_type))
        return out

    def _embed_once(self, chunk: list[str], task_type: TaskType) -> list[list[float]]:
        from google.genai import types

        cfg = types.EmbedContentConfig(task_type=task_type, output_dimensionality=self.dim)
        attempt = 0
        while True:
            try:
                r = self.client.models.embed_content(model=self.model, contents=chunk, config=cfg)
                return [e.values for e in r.embeddings]
            except Exception as e:
                msg = str(e).lower()
                rate_limited = "429" in msg or "resource_exhausted" in msg or "rate" in msg
                if attempt >= 6:
                    raise
                wait = min((30.0 if rate_limited else 2.0) * (2**attempt) + random.uniform(0, 1), 120.0)
                time.sleep(wait)
                attempt += 1


class OllamaEmbedder:
    """Local Ollama embeddings. Default model `nomic-embed-text` (768 dims, free, no quota)."""

    OLLAMA_BATCH = 64

    def __init__(self, model: str = "nomic-embed-text", dim: int = EMBED_DIM, host: str | None = None):
        import ollama

        self.client = ollama.Client(host=host) if host else ollama
        self.model = model
        self.dim = dim

    def _prefix(self, text: str, task_type: TaskType) -> str:
        # nomic-embed-text was trained with task-specific prefixes; using them lifts retrieval quality.
        if "nomic" not in self.model.lower():
            return text
        if task_type == "RETRIEVAL_QUERY":
            return f"search_query: {text}"
        return f"search_document: {text}"

    def embed(self, texts: list[str], task_type: TaskType = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
        if not texts:
            return []
        prepared = [self._prefix(_clip(t), task_type) for t in texts]
        out: list[list[float]] = []
        for i in range(0, len(prepared), self.OLLAMA_BATCH):
            chunk = prepared[i : i + self.OLLAMA_BATCH]
            out.extend(self._embed_chunk(chunk))
        return out

    def _embed_chunk(self, chunk: list[str]) -> list[list[float]]:
        try:
            r = self.client.embed(model=self.model, input=chunk)
            return [list(v) for v in r.embeddings]
        except Exception as e:
            if "context length" not in str(e).lower() and "input length" not in str(e).lower():
                raise
        # One message in the batch is oversized. Fall back to per-text; truncate harder
        # for any that still overflow rather than poison the whole batch.
        return [self._embed_one_safe(t) for t in chunk]

    def _embed_one_safe(self, text: str) -> list[float]:
        for length in (len(text), 800, 400):
            try:
                r = self.client.embed(model=self.model, input=[text[:length]])
                return list(r.embeddings[0])
            except Exception as e:
                if "context length" not in str(e).lower() and "input length" not in str(e).lower():
                    raise
        # Final fallback: zero vector. Rare; logs to stderr so the user sees it.
        import sys

        print(f"[warn] message too long for embedding; using zero vector ({len(text)} chars)", file=sys.stderr)
        return [0.0] * self.dim


def get_embedder(provider: str, model: str | None = None, dim: int = EMBED_DIM) -> Embedder:
    p = provider.lower()
    if p == "gemini":
        return GeminiEmbedder(model=model or "gemini-embedding-001", dim=dim)
    if p == "ollama":
        return OllamaEmbedder(model=model or "nomic-embed-text", dim=dim)
    raise ValueError(f"Unknown provider: {provider!r} (expected 'gemini' or 'ollama')")
