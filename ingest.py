"""PDF ingestion: load -> clean -> chunk -> embed (in batches) -> store in Chroma."""
from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path
from typing import Callable, Iterable

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

import config


def get_embeddings() -> Embeddings:
    if not config.api_key():
        raise RuntimeError(config.key_hint())
    if config.PROVIDER == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(
            model=config.EMBEDDING_MODEL, google_api_key=config.GOOGLE_API_KEY
        )
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(model=config.EMBEDDING_MODEL, api_key=config.OPENAI_API_KEY)


def get_vectorstore(embeddings: Embeddings | None = None, persist_dir: str | None = None) -> Chroma:
    """Open (or create) the persistent Chroma collection. Cosine space so that
    relevance scores are interpretable (1.0 = identical)."""
    return Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=embeddings or get_embeddings(),
        persist_directory=persist_dir or config.CHROMA_DIR,
        collection_metadata={"hnsw:space": "cosine"},
    )


def _file_hash(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:12]


def _clean(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"-\n(\w)", r"\1", text)      # re-join words hyphenated across lines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_pdf(path: str | Path) -> list[Document]:
    """One Document per page, with filename + 1-based page number in metadata."""
    path = Path(path)
    file_hash = _file_hash(path)
    docs = []
    for page_no, page in enumerate(PdfReader(str(path)).pages, start=1):
        text = _clean(page.extract_text() or "")
        if not text:                             # skip blank / image-only pages
            continue
        docs.append(
            Document(
                page_content=text,
                metadata={"source": path.name, "page": page_no, "file_hash": file_hash},
            )
        )
    return docs


def split_documents(docs: Iterable[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(list(docs))
    for i, c in enumerate(chunks):
        # Deterministic ID => re-ingesting the same file overwrites, never duplicates.
        c.metadata["chunk_index"] = i
        c.metadata["chunk_id"] = f"{c.metadata['file_hash']}-{i}"
    return chunks


def _add_with_retry(vectorstore: Chroma, batch: list[Document], max_tries: int = 6) -> None:
    """Free tiers rate-limit (HTTP 429). Back off and retry instead of crashing."""
    for attempt in range(max_tries):
        try:
            vectorstore.add_documents(batch, ids=[c.metadata["chunk_id"] for c in batch])
            return
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            rate_limited = "429" in msg or "RESOURCE_EXHAUSTED" in msg or "rate" in msg.lower()
            if not rate_limited or attempt == max_tries - 1:
                raise
            wait = min(60, 5 * 2**attempt)
            print(f"\nRate limited, waiting {wait}s then retrying...", flush=True)
            time.sleep(wait)


def ingest_pdfs(
    paths: Iterable[str | Path],
    vectorstore: Chroma,
    progress: Callable[[int, int], None] | None = None,
) -> dict:
    """Ingest PDFs into the vector store. Returns summary stats."""
    all_chunks: list[Document] = []
    files = 0
    for p in paths:
        docs = load_pdf(p)
        if not docs:
            continue
        # chunk_index restarts per file so IDs stay stable per file
        chunks = split_documents(docs)
        all_chunks.extend(chunks)
        files += 1

    total = len(all_chunks)
    bs = config.EMBED_BATCH_SIZE
    for start in range(0, total, bs):
        batch = all_chunks[start : start + bs]
        _add_with_retry(vectorstore, batch)
        if progress:
            progress(min(start + bs, total), total)

    return {"files": files, "chunks": total}


def collection_count(vectorstore: Chroma) -> int:
    return vectorstore._collection.count()


def reset_collection(vectorstore: Chroma) -> None:
    vectorstore.delete_collection()
