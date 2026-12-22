"""Streamlit interface for the Task 1 evidence-based RAG assistant."""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from task1_rag.rag import answer_question, build_or_load_index

TASK_DIR = Path(__file__).resolve().parent
REPO_DIR = TASK_DIR.parent
DEFAULT_CORPUS = TASK_DIR / "data" / "NexusAI_Task1_Dataset"
load_dotenv(REPO_DIR / ".env")
load_dotenv(TASK_DIR / ".env", override=False)

st.set_page_config(page_title="NexusAI Task 1 — Evidence RAG", page_icon="📚", layout="wide")
st.title("NexusAI Task 1: Evidence-Based Research Assistant")
st.caption("Ask questions about the supplied Panama Papers learning corpus.")
st.info(
    "This is a small curated corpus of summaries. A database mention is not proof of wrongdoing. "
    "The assistant cites retrieved documents and reports when evidence is insufficient."
)

if not os.getenv("GOOGLE_API_KEY"):
    st.error("Set GOOGLE_API_KEY in the repository's .env file, then restart this app.")
    st.stop()

with st.sidebar:
    st.header("Retrieval settings")
    corpus_dir = Path(
        st.text_input("Corpus folder", value=os.getenv("TASK1_DATA_DIR", str(DEFAULT_CORPUS)))
    )
    top_k = st.slider("Evidence passages to retrieve", min_value=2, max_value=10, value=5)
    chunk_size = st.slider("Chunk size (characters)", min_value=400, max_value=1600, value=900, step=100)
    chunk_overlap = st.slider("Chunk overlap (characters)", min_value=0, max_value=400, value=150, step=50)
    rebuild = st.button("Rebuild document index", use_container_width=True)
    if rebuild:
        st.cache_resource.clear()
        st.session_state.pop("last_result", None)


@st.cache_resource(show_spinner=False)
def get_index(path: str, size: int, overlap: int):
    return build_or_load_index(Path(path), TASK_DIR / ".index", chunk_size=size, chunk_overlap=overlap)


with st.form("question_form"):
    question = st.text_area(
        "Your question",
        placeholder="For example: How did intermediaries connect clients to offshore companies?",
        height=90,
    )
    submitted = st.form_submit_button("Research this question", type="primary")

if submitted:
    if not question.strip():
        st.warning("Enter a question to begin.")
    else:
        try:
            with st.spinner("Preparing the document index and investigating the question…"):
                vector_index = get_index(str(corpus_dir), chunk_size, chunk_overlap)
                answer, evidence = answer_question(vector_index, question.strip(), top_k=top_k)
            st.session_state["last_result"] = {
                "question": question.strip(),
                "answer": answer,
                "evidence": evidence,
            }
        except Exception as exc:
            st.error(f"The research request failed: {exc}")

result = st.session_state.get("last_result")
if result:
    st.subheader("Answer")
    st.markdown(result["answer"])
    st.subheader("Retrieved evidence")
    st.caption("These are the passages provided to the answer model for this question.")
    for item in result["evidence"]:
        meta = item.metadata
        label = (
            f"[{meta.get('document_id', 'unknown')}] {meta.get('title', 'Untitled')} — "
            f"{meta.get('chunk_id', 'unknown chunk')}"
        )
        with st.expander(label):
            st.write(f"**Source file:** `{meta.get('source', 'unknown')}`")
            if meta.get("reference_date"):
                st.write(f"**Reference date:** {meta['reference_date']}")
            if meta.get("source_urls"):
                st.write(f"**Original sources:** {meta['source_urls']}")
            st.text(item.page_content)
