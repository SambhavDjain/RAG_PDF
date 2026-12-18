"""Streamlit chat UI.   Run:  streamlit run app.py"""
from pathlib import Path

import streamlit as st

import config
import ingest
from rag import RAGChatbot

UPLOAD_DIR = Path("data/pdfs")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

st.set_page_config(page_title="PDF RAG Chatbot", page_icon="📄", layout="wide")


@st.cache_resource(show_spinner=False)
def get_store():
    return ingest.get_vectorstore()


@st.cache_resource(show_spinner=False)
def get_bot():
    return RAGChatbot(get_store())


if not config.api_key():
    st.error(config.key_hint() + " Then restart the app.")
    st.stop()

store = get_store()

# ---------------- Sidebar: document management ----------------
with st.sidebar:
    st.header("Documents")
    files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)

    if st.button("Process uploaded PDFs", type="primary", disabled=not files, use_container_width=True):
        paths = []
        for f in files:
            dest = UPLOAD_DIR / f.name
            dest.write_bytes(f.getbuffer())
            paths.append(dest)
        bar = st.progress(0.0, text="Embedding chunks...")
        stats = ingest.ingest_pdfs(
            paths, store, progress=lambda d, t: bar.progress(d / t, text=f"Embedded {d}/{t} chunks")
        )
        bar.empty()
        st.success(f"Added {stats['files']} file(s) -> {stats['chunks']} chunks")

    st.metric("Chunks in knowledge base", ingest.collection_count(store))

    if st.button("Clear knowledge base", use_container_width=True):
        ingest.reset_collection(store)
        st.cache_resource.clear()
        st.session_state.pop("messages", None)
        st.rerun()

    with st.expander("Settings (read-only)"):
        st.write(
            {
                "provider": config.PROVIDER,
                "chat model": config.CHAT_MODEL,
                "embeddings": config.EMBEDDING_MODEL,
                "chunk size / overlap": f"{config.CHUNK_SIZE} / {config.CHUNK_OVERLAP}",
                "top-k": config.TOP_K,
                "relevance threshold": config.RELEVANCE_THRESHOLD,
            }
        )

# ---------------- Chat ----------------
st.title("📄 Chat with your PDFs")
st.caption("Answers come only from your documents, with page-level citations.")

if "messages" not in st.session_state:
    st.session_state.messages = []


def render_sources(sources):
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for s in sources:
            st.markdown(f"**[{s['index']}] {s['file']}**, page {s['page']} · relevance {s['score']}")
            st.caption(s["text"][:400] + ("..." if len(s["text"]) > 400 else ""))


for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        render_sources(m.get("sources"))

if prompt := st.chat_input("Ask a question about your documents"):
    if ingest.collection_count(store) == 0:
        st.warning("Upload and process at least one PDF first.")
        st.stop()

    history = [(m["role"], m["content"]) for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents..."):
            sources, tokens = get_bot().stream(prompt, history)
        answer = st.write_stream(tokens)
        src_dicts = [s.__dict__ for s in sources]
        render_sources(src_dicts)

    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": src_dicts})
