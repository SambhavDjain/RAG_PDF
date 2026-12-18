"""Terminal interface.

    python cli.py ingest data/pdfs            # ingest a folder (or individual PDFs)
    python cli.py chat                        # interactive Q&A
    python cli.py ask "What is the refund policy?"
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import config
import ingest
from rag import RAGChatbot


def _collect_pdfs(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    for p in map(Path, paths):
        out.extend(sorted(p.rglob("*.pdf")) if p.is_dir() else [p])
    return out


def _print_sources(sources) -> None:
    if not sources:
        return
    print("\nSources:")
    for s in sources:
        print(f"  [{s.index}] {s.file} - page {s.page} (relevance {s.score})")


def _list_models() -> int:
    if config.PROVIDER != "gemini":
        print("`models` is only for PROVIDER=gemini")
        return 1
    from google import genai

    client = genai.Client(api_key=config.GOOGLE_API_KEY)
    for m in client.models.list():
        actions = getattr(m, "supported_actions", None) or []
        kind = "embed" if "embedContent" in actions else "chat" if "generateContent" in actions else None
        if kind:
            print(f"{kind:6} {m.name.replace('models/', '')}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="PDF RAG chatbot")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_ing = sub.add_parser("ingest", help="Ingest PDFs or folders")
    p_ing.add_argument("paths", nargs="+")
    p_ask = sub.add_parser("ask", help="Ask a single question")
    p_ask.add_argument("question")
    sub.add_parser("chat", help="Interactive chat")
    p_s = sub.add_parser("search", help="Show raw retrieval scores (use this to tune RELEVANCE_THRESHOLD)")
    p_s.add_argument("question")
    sub.add_parser("models", help="List models your API key can use (Gemini only)")
    args = ap.parse_args()

    if args.cmd == "models":
        return _list_models()

    vs = ingest.get_vectorstore()

    if args.cmd == "search":
        hits = vs.similarity_search_with_relevance_scores(args.question, k=10)
        print(f"Threshold = {config.RELEVANCE_THRESHOLD}\n")
        for doc, score in hits:
            keep = "KEEP" if score >= config.RELEVANCE_THRESHOLD else "drop"
            print(f"{score:6.3f} {keep}  {doc.metadata.get('source')} p.{doc.metadata.get('page')}: "
                  f"{doc.page_content[:90]!r}")
        return 0

    if args.cmd == "ingest":
        pdfs = _collect_pdfs(args.paths)
        if not pdfs:
            print("No PDFs found.")
            return 1
        stats = ingest.ingest_pdfs(
            pdfs, vs, progress=lambda d, t: print(f"\rEmbedded {d}/{t} chunks", end="", flush=True)
        )
        print(f"\nDone: {stats['files']} file(s), {stats['chunks']} chunks. "
              f"Collection now holds {ingest.collection_count(vs)} chunks.")
        return 0

    if ingest.collection_count(vs) == 0:
        print("No documents ingested yet. Run: python cli.py ingest <pdf-or-folder>")
        return 1

    bot = RAGChatbot(vs)

    if args.cmd == "ask":
        ans = bot.ask(args.question)
        print(ans.text)
        _print_sources(ans.sources)
        return 0

    history: list[tuple[str, str]] = []
    print("Ask about your PDFs. Type 'exit' to quit.\n")
    while True:
        try:
            q = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if q.lower() in {"exit", "quit"}:
            return 0
        if not q:
            continue
        ans = bot.ask(q, history)
        print(f"\nBot: {ans.text}")
        _print_sources(ans.sources)
        print()
        history += [("user", q), ("assistant", ans.text)]


if __name__ == "__main__":
    sys.exit(main())
