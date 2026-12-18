"""Retrieval + generation. Designed to reduce hallucinations:

1. Relevance threshold  - weak matches are dropped; no context => "I don't know", LLM never called.
2. Grounded prompt      - answer ONLY from numbered context, cite [n], admit gaps.
3. Temperature 0        - deterministic, no creative drift.
4. Question condensing  - follow-ups ("what about its cost?") are rewritten to standalone
                          queries so retrieval is accurate in multi-turn chat.
5. Source transparency  - every answer returns the exact chunks (file + page) it used.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator, Sequence

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

import config

NO_ANSWER = (
    "I couldn't find anything in the uploaded documents that answers this question. "
    "Try rephrasing, or upload a document that covers it."
)

CONDENSE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Rewrite the user's latest message as a single standalone search query, using the "
            "chat history only to resolve references like 'it', 'that', or 'the second one'. "
            "Do not answer it. If it is already standalone, return it unchanged. "
            "Return only the query.",
        ),
        MessagesPlaceholder("history"),
        ("human", "{question}"),
    ]
)

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a careful assistant that answers questions about the user's PDF documents.\n"
            "Rules:\n"
            "- Use ONLY the numbered context below. Never use outside knowledge.\n"
            "- If the context does not contain the answer, say you could not find it in the "
            "documents. Do not guess.\n"
            "- If the context only partially answers, answer what it supports and state what is missing.\n"
            "- Cite sources inline as [1], [2] matching the context numbers.\n"
            "- Be concise and direct.\n\n"
            "Context:\n{context}",
        ),
        MessagesPlaceholder("history"),
        ("human", "{question}"),
    ]
)


@dataclass
class Source:
    index: int
    file: str
    page: int
    score: float
    text: str


@dataclass
class Answer:
    text: str
    sources: list[Source] = field(default_factory=list)
    standalone_question: str = ""


def _to_messages(history: Sequence[tuple[str, str]] | None, max_turns: int = 6):
    """history = [(role, text), ...] with role in {'user', 'assistant'}."""
    msgs = []
    for role, text in (history or [])[-max_turns * 2 :]:
        msgs.append(HumanMessage(text) if role == "user" else AIMessage(text))
    return msgs


def _format_context(sources: list[Source]) -> str:
    return "\n\n".join(f"[{s.index}] (file: {s.file}, page {s.page})\n{s.text}" for s in sources)


class RAGChatbot:
    def __init__(
        self,
        vectorstore: Chroma,
        llm: BaseChatModel | None = None,
        top_k: int = config.TOP_K,
        fetch_k: int = config.FETCH_K,
        threshold: float = config.RELEVANCE_THRESHOLD,
    ):
        self.vs = vectorstore
        self.llm = llm or self._default_llm()
        self.top_k, self.fetch_k, self.threshold = top_k, fetch_k, threshold
        self._condense = CONDENSE_PROMPT | self.llm | StrOutputParser()
        self._answer = ANSWER_PROMPT | self.llm | StrOutputParser()

    @staticmethod
    def _default_llm() -> BaseChatModel:
        if not config.api_key():
            raise RuntimeError(config.key_hint())
        if config.PROVIDER == "gemini":
            from langchain_google_genai import ChatGoogleGenerativeAI

            return ChatGoogleGenerativeAI(
                model=config.CHAT_MODEL, temperature=0, google_api_key=config.GOOGLE_API_KEY
            )
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=config.CHAT_MODEL, temperature=0, api_key=config.OPENAI_API_KEY)

    # ---- retrieval -------------------------------------------------------
    def standalone_question(self, question: str, history) -> str:
        msgs = _to_messages(history)
        if not msgs:
            return question
        return self._condense.invoke({"question": question, "history": msgs}).strip() or question

    def retrieve(self, query: str) -> list[Source]:
        """Semantic search over all chunks, thresholded and de-duplicated."""
        hits: list[tuple[Document, float]] = self.vs.similarity_search_with_relevance_scores(
            query, k=self.fetch_k
        )
        seen, sources = set(), []
        for doc, score in sorted(hits, key=lambda h: h[1], reverse=True):
            if score < self.threshold:
                continue
            key = doc.metadata.get("chunk_id") or hash(doc.page_content)
            if key in seen:
                continue
            seen.add(key)
            sources.append(
                Source(
                    index=len(sources) + 1,
                    file=doc.metadata.get("source", "unknown"),
                    page=int(doc.metadata.get("page", 0)),
                    score=round(float(score), 3),
                    text=doc.page_content,
                )
            )
            if len(sources) >= self.top_k:
                break
        return sources

    # ---- generation ------------------------------------------------------
    def ask(self, question: str, history=None) -> Answer:
        query = self.standalone_question(question, history)
        sources = self.retrieve(query)
        if not sources:
            return Answer(NO_ANSWER, [], query)
        text = self._answer.invoke(
            {
                "question": question,
                "context": _format_context(sources),
                "history": _to_messages(history),
            }
        )
        return Answer(text, sources, query)

    def stream(self, question: str, history=None) -> tuple[list[Source], Iterator[str]]:
        """Returns (sources, token_iterator) so a UI can show sources and stream the text."""
        query = self.standalone_question(question, history)
        sources = self.retrieve(query)
        if not sources:
            return [], iter([NO_ANSWER])
        tokens = self._answer.stream(
            {
                "question": question,
                "context": _format_context(sources),
                "history": _to_messages(history),
            }
        )
        return sources, tokens
