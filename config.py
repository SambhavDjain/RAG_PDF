"""Central configuration. Every value can be overridden via environment / .env."""
import os

from dotenv import load_dotenv

load_dotenv()

# "gemini" (free tier) or "openai" (needs paid credit)
PROVIDER = os.getenv("PROVIDER", "gemini").strip().lower()
if PROVIDER not in {"gemini", "openai"}:
    raise ValueError(f"PROVIDER must be 'gemini' or 'openai', got {PROVIDER!r}")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY", "")

_DEFAULTS = {
    "gemini": {
        "chat": "gemini-flash-latest",
        "embed": "gemini-embedding-001",
        "threshold": "0.45",   # Gemini cosine scores run higher than OpenAI's; tune with `cli.py search`
        "embed_batch": "20",   # small batches keep us inside free-tier rate limits
    },
    "openai": {
        "chat": "gpt-4o-mini",
        "embed": "text-embedding-3-small",
        "threshold": "0.25",
        "embed_batch": "100",
    },
}[PROVIDER]

CHAT_MODEL = os.getenv("CHAT_MODEL", _DEFAULTS["chat"])
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", _DEFAULTS["embed"])

# Chunking
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))

# Retrieval
FETCH_K = int(os.getenv("FETCH_K", "20"))   # candidates pulled from Chroma
TOP_K = int(os.getenv("TOP_K", "5"))        # chunks actually sent to the LLM
# Cosine relevance in [0, 1]. Chunks below this are discarded; if nothing
# survives, the bot says it doesn't know instead of guessing.
RELEVANCE_THRESHOLD = float(os.getenv("RELEVANCE_THRESHOLD", _DEFAULTS["threshold"]))

# Storage: one folder per provider, because vectors from different embedding
# models can't be mixed in one collection.
CHROMA_DIR = os.getenv("CHROMA_DIR", f"./chroma_db_{PROVIDER}")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "pdf_chunks")

EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", _DEFAULTS["embed_batch"]))


def api_key() -> str:
    return GOOGLE_API_KEY if PROVIDER == "gemini" else OPENAI_API_KEY


def key_hint() -> str:
    var = "GOOGLE_API_KEY" if PROVIDER == "gemini" else "OPENAI_API_KEY"
    return f"{var} is not set. Copy .env.example to .env and add your key."
