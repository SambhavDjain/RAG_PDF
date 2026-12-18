"""End-to-end tests that need NO API key: fake embeddings + fake LLM.

They prove the plumbing: PDF -> 500+ chunks -> Chroma -> retrieval -> grounded answer,
plus the anti-hallucination fallback.
"""
import random

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

import ingest
from rag import NO_ANSWER, RAGChatbot

TOPICS = [
    "photosynthesis converts sunlight into chemical energy in chloroplasts",
    "the mitochondria produce ATP through oxidative phosphorylation",
    "blockchain consensus relies on distributed validators agreeing on state",
    "neural networks learn weights by gradient descent and backpropagation",
]


class KeywordEmbeddings(Embeddings):
    """Tiny bag-of-keywords embedder so similar text really is 'close' (no network)."""

    VOCAB = sorted({w for t in TOPICS for w in t.split()} | {"refund", "policy", "alpha", "beta"})

    def _vec(self, text: str):
        words = text.lower().split()
        v = [float(sum(w.strip(".,?") == k for w in words)) for k in self.VOCAB]
        if not any(v):
            v = [0.001] * len(v)
        return v

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


def make_pdf(path, pages=90, paras_per_page=4):
    rng = random.Random(7)
    c = canvas.Canvas(str(path), pagesize=letter)
    for p in range(pages):
        y = 740
        for _ in range(paras_per_page):
            sentence = rng.choice(TOPICS)
            line = (sentence + ". ") * 6
            words, cur = line.split(), ""
            for w in words:
                if len(cur) + len(w) > 85:
                    c.drawString(40, y, cur)
                    y -= 14
                    cur = ""
                cur += w + " "
            c.drawString(40, y, cur)
            y -= 30
        c.showPage()
    c.save()


@pytest.fixture()
def big_pdf(tmp_path):
    p = tmp_path / "big.pdf"
    make_pdf(p)
    return p


@pytest.fixture()
def store(tmp_path):
    return ingest.get_vectorstore(KeywordEmbeddings(), persist_dir=str(tmp_path / "db"))


def test_ingests_500_plus_chunks(big_pdf, store, monkeypatch):
    monkeypatch.setattr("config.CHUNK_SIZE", 300)
    monkeypatch.setattr("config.CHUNK_OVERLAP", 40)
    stats = ingest.ingest_pdfs([big_pdf], store)
    assert stats["chunks"] >= 500, stats
    assert ingest.collection_count(store) == stats["chunks"]


def test_reingest_is_idempotent(big_pdf, store, monkeypatch):
    monkeypatch.setattr("config.CHUNK_SIZE", 300)
    monkeypatch.setattr("config.CHUNK_OVERLAP", 40)
    first = ingest.ingest_pdfs([big_pdf], store)
    ingest.ingest_pdfs([big_pdf], store)
    assert ingest.collection_count(store) == first["chunks"]


def test_semantic_retrieval_with_citations(big_pdf, store, monkeypatch):
    monkeypatch.setattr("config.CHUNK_SIZE", 300)
    monkeypatch.setattr("config.CHUNK_OVERLAP", 40)
    ingest.ingest_pdfs([big_pdf], store)
    bot = RAGChatbot(store, llm=FakeListChatModel(responses=["Chloroplasts do it [1]."]), threshold=0.3)
    ans = bot.ask("how does photosynthesis convert sunlight into energy in chloroplasts?")
    assert ans.sources, "expected relevant chunks"
    assert len(ans.sources) <= 5
    assert all(s.file == "big.pdf" and s.page >= 1 for s in ans.sources)
    assert "photosynthesis" in ans.sources[0].text.lower()
    assert ans.text == "Chloroplasts do it [1]."


def test_unrelated_question_refuses_without_calling_llm(big_pdf, store, monkeypatch):
    monkeypatch.setattr("config.CHUNK_SIZE", 300)
    monkeypatch.setattr("config.CHUNK_OVERLAP", 40)
    ingest.ingest_pdfs([big_pdf], store)
    llm = FakeListChatModel(responses=["SHOULD NOT BE USED"])
    bot = RAGChatbot(store, llm=llm, threshold=0.3)
    ans = bot.ask("what is the refund policy for alpha beta")
    assert ans.text == NO_ANSWER
    assert ans.sources == []


def test_followup_is_condensed_and_streams(big_pdf, store, monkeypatch):
    monkeypatch.setattr("config.CHUNK_SIZE", 300)
    monkeypatch.setattr("config.CHUNK_OVERLAP", 40)
    ingest.ingest_pdfs([big_pdf], store)
    # 1st response = condensed query, 2nd = final answer
    llm = FakeListChatModel(responses=["how do mitochondria produce ATP through oxidative phosphorylation", "ATP [1]"])
    bot = RAGChatbot(store, llm=llm, threshold=0.3)
    history = [("user", "tell me about mitochondria"), ("assistant", "They are organelles.")]
    sources, tokens = bot.stream("and how do they make energy?", history)
    assert sources and "mitochondria" in sources[0].text.lower()
    assert "".join(tokens) == "ATP [1]"
