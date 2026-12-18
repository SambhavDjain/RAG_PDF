# RAG PDF Chatbot

Upload your PDFs and ask questions about them. It answers from your documents only and shows the page it got each answer from.

Built with LangChain, ChromaDB and Gemini (free). OpenAI also works if you prefer it.

## Setup

```bash
git clone https://github.com/SambhavDjain/RAG_PDF.git
cd RAG_PDF
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Get a free API key at https://aistudio.google.com/apikey, then:

```bash
copy .env.example .env          # macOS/Linux: cp .env.example .env
```

Open `.env` and paste your key next to `GOOGLE_API_KEY=`.

## Run

```bash
streamlit run app.py
```

Upload a PDF in the sidebar, click **Process uploaded PDFs**, and start asking questions.

Prefer the terminal?

```bash
python cli.py ingest data/pdfs
python cli.py chat
```

## How it works

1. The PDF is split into small overlapping chunks.
2. Each chunk is turned into an embedding and stored in ChromaDB.
3. When you ask a question, the most similar chunks are pulled out.
4. The model answers using only those chunks and cites the pages.

If nothing relevant is found, it says so instead of guessing.

## Settings

Everything lives in `.env`. The ones you might change:

| Setting | What it does |
|---|---|
| `PROVIDER` | `gemini` (free) or `openai` |
| `RELEVANCE_THRESHOLD` | Higher means stricter matching |
| `CHUNK_SIZE` | Size of each text chunk |
| `TOP_K` | How many chunks the model sees |

To tune the threshold, run `python cli.py search "your question"` and look at the scores.

## Files

```
app.py        web app
cli.py        terminal version
ingest.py     reads PDFs, splits them, stores them
rag.py        search and answering
config.py     settings
tests/        tests (run with: pytest)
```

## Notes

- Scanned PDFs with no selectable text need OCR first.
- If you switch provider, upload your PDFs again.
```bash
pytest -q
```
