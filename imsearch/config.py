"""Paths and defaults."""

from pathlib import Path

DATA_DIR = Path.home() / "Library" / "Application Support" / "imsearch"
LANCE_DIR = DATA_DIR / "lance"
STATE_FILE = DATA_DIR / "state.json"
TABLE_NAME = "messages"

EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768
EMBED_BATCH = 100
# Stay well below nomic-embed-text's 2048-token context. ~3 chars/token avg
# leaves headroom for URL/emoji-heavy messages.
MAX_TEXT_CHARS = 2000


def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
