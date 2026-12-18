# PDF RAG Chatbot (LangChain + ChromaDB + Gemini / OpenAI)

Ask questions about your PDFs and get grounded answers with page-level citations.
Handles 500+ chunks easily (tested on a 90-page PDF -> 600+ chunks; Chroma scales far beyond that).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env                                  # macOS/Linux: cp   -> then put your key in .env
```

Free key (no card): https://aistudio.google.com/apikey -> paste into `GOOGLE_API_KEY` in `.env`.
To use OpenAI instead, set `PROVIDER=openai` and `OPENAI_API_KEY` (needs paid credit).

```bash
streamlit run app.py                                    # web UI: upload PDFs -> Process -> chat
# or, terminal only:
python cli.py ingest data/pdfs
python cli.py chat
```

## How it works

```
PDF -> pypdf (per page) -> clean -> RecursiveCharacterTextSplitter (1000 / 150 overlap)
    -> OpenAI embeddings (batches of 100) -> Chroma (persistent, cosine)

Question -> [condense follow-up w/ history] -> semantic search (top 20)
         -> drop chunks below relevance threshold -> keep best 5
         -> grounded prompt (+ numbered context) -> gpt-4o-mini @ temp 0 -> answer + [1][2] citations
```

## Why it hallucinates less

| Technique | Where |
|---|---|
| Relevance threshold: weak matches are discarded; nothing relevant => "I couldn't find that", **LLM is not called** | `rag.py: retrieve / ask` |
| Strict prompt: use only the context, cite `[n]`, admit gaps | `rag.py: ANSWER_PROMPT` |
| Temperature 0 | `rag.py: _default_llm` |
| Follow-up rewriting so retrieval stays accurate in multi-turn chat | `rag.py: standalone_question` |
| Sources (file, page, score, text) shown with every answer | `app.py`, `cli.py` |

## Project layout

```
app.py            Streamlit UI
cli.py            ingest / ask / chat from the terminal
ingest.py         load, clean, chunk, embed, store
rag.py            retrieval + generation
config.py         all settings (env-overridable)
tests/            5 offline tests (fake embeddings + fake LLM, no API key needed)
```

## Tuning

- Run `python cli.py search "your question"` to see the raw relevance score of each chunk (KEEP/drop)
  against your threshold. Set `RELEVANCE_THRESHOLD` just below the scores of chunks you consider relevant.
- Run `python cli.py models` to list the model names your Gemini key can use, then set `CHAT_MODEL` / `EMBEDDING_MODEL`.
- Switching provider uses a separate `chroma_db_<provider>` folder, so re-ingest your PDFs after switching.
- Free tiers rate-limit; ingestion backs off and retries automatically on HTTP 429.

- **Answers say "can't find" too often** -> lower `RELEVANCE_THRESHOLD` (try 0.15-0.2).
- **Answers include off-topic material** -> raise it (0.3-0.4) or lower `TOP_K`.
- **Long, dense documents** -> raise `CHUNK_SIZE` to 1500; for short FAQ-style text, use 500.
- Re-uploading the same PDF is safe: chunk IDs are deterministic, so it overwrites instead of duplicating.
- Scanned (image-only) PDFs have no text layer and are skipped; run OCR first.

## Tests

```bash
pytest -q
```
