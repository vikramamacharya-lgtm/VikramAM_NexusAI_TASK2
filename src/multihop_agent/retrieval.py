"""Load local documents and expose a FAISS-backed search tool."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Iterable

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_google_genai import GoogleGenerativeAIEmbeddings

SUPPORTED_SUFFIXES = {".txt", ".md", ".pdf"}


def load_documents(data_dir: Path) -> list[Document]:
    """Load supported files recursively and preserve stable source metadata."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Document folder does not exist: {data_dir}")

    docs: list[Document] = []
    for path in sorted(data_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        relative = path.relative_to(data_dir).as_posix()
        if path.suffix.lower() == ".pdf":
            loaded = PyPDFLoader(str(path)).load()
        else:
            loaded = TextLoader(str(path), encoding="utf-8").load()
        for item in loaded:
            page = item.metadata.get("page")
            item.metadata = {"source": relative, "page": page}
            docs.append(item)
    return docs


def _fingerprint(documents: Iterable[Document], model: str) -> str:
    digest = hashlib.sha256(model.encode("utf-8"))
    for doc in documents:
        digest.update(str(doc.metadata).encode("utf-8"))
        digest.update(doc.page_content.encode("utf-8"))
    return digest.hexdigest()


def build_vector_store(data_dir: Path, index_dir: Path) -> FAISS:
    """Build or refresh the local FAISS index when source files change."""
    documents = load_documents(data_dir)
    if not documents:
        raise ValueError(f"No .txt, .md, or .pdf documents found in {data_dir}")

    model_name = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-2")
    signature = _fingerprint(documents, model_name)
    signature_file = index_dir / "signature.txt"
    embeddings = GoogleGenerativeAIEmbeddings(model=model_name)

    if index_dir.exists() and signature_file.exists():
        try:
            if signature_file.read_text(encoding="utf-8").strip() == signature:
                return FAISS.load_local(
                    str(index_dir), embeddings, allow_dangerous_deserialization=True
                )
        except (OSError, ValueError, RuntimeError):
            # A corrupt or stale index is safely rebuilt from the source files.
            pass

    store = FAISS.from_documents(documents, embeddings)
    index_dir.mkdir(parents=True, exist_ok=True)
    store.save_local(str(index_dir))
    signature_file.write_text(signature, encoding="utf-8")
    return store


def make_search_tool(store: FAISS):
    """Create the retrieval tool available to the investigation agent."""

    @tool
    def search_documents(query: str, k: int = 4) -> str:
        """Search the provided document collection for evidence relevant to a query.

        Run focused searches for people, organizations, projects, dates, or the
        relationship being checked. Search again with a new query when the first
        results leave a gap. Results include source paths and PDF page numbers.
        """
        matches = store.similarity_search(query, k=max(1, min(k, 8)))
        if not matches:
            return "No matching passages were found."

        blocks = []
        for rank, doc in enumerate(matches, start=1):
            source = doc.metadata.get("source", "unknown source")
            page = doc.metadata.get("page")
            citation = f"{source}, page {int(page) + 1}" if page is not None else source
            blocks.append(f"[{rank}] Source: {citation}\n{doc.page_content.strip()}")
        return "\n\n".join(blocks)

    return search_documents
