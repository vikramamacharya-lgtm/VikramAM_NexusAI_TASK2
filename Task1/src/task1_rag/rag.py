"""Document ingestion, FAISS retrieval, and evidence-grounded answer generation."""

from __future__ import annotations

import csv
import hashlib
import os
import re
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_metadata(corpus_dir: Path) -> dict[str, dict[str, str]]:
    """Read the supplied CSV metadata, keyed by document filename."""
    metadata_path = corpus_dir / "metadata.csv"
    result: dict[str, dict[str, str]] = {}
    if not metadata_path.exists():
        return result

    with metadata_path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            filename = Path(row.get("filename", "")).name
            if filename:
                result[filename] = row
    return result


def load_chunks(
    corpus_dir: Path,
    *,
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> list[Document]:
    """Load corpus TXT files, split them, and preserve source/document metadata."""
    documents_dir = corpus_dir / "documents"
    if not documents_dir.is_dir():
        raise FileNotFoundError(f"Document folder not found: {documents_dir}")

    metadata_by_file = load_metadata(corpus_dir)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=min(chunk_overlap, chunk_size // 2),
        add_start_index=True,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[Document] = []
    for path in sorted(documents_dir.glob("*.txt")):
        text = path.read_text(encoding="utf-8").replace("\x00", "").strip()
        if not text:
            continue
        metadata = metadata_by_file.get(path.name, {})
        doc_id = metadata.get("document_id") or path.stem.split("_")[0]
        relative_path = path.relative_to(corpus_dir.parent).as_posix()
        source_urls = metadata.get("source_urls", "")
        parts = splitter.create_documents(
            [text],
            metadatas=[
                {
                    "document_id": doc_id,
                    "title": metadata.get("title") or path.stem,
                    "source": relative_path,
                    "reference_date": metadata.get("reference_date", ""),
                    "source_urls": source_urls,
                }
            ],
        )
        for index, part in enumerate(parts):
            part.metadata["chunk_id"] = f"{doc_id}-chunk-{index + 1:03d}"
            part.metadata["chunk_index"] = index
            chunks.append(part)

    if not chunks:
        raise ValueError(f"No TXT documents found in {documents_dir}")
    return chunks


def _signature(chunks: list[Document], embedding_model: str, chunk_size: int, overlap: int) -> str:
    digest = hashlib.sha256(f"{embedding_model}:{chunk_size}:{overlap}".encode("utf-8"))
    for chunk in chunks:
        digest.update(chunk.metadata["chunk_id"].encode("utf-8"))
        digest.update(chunk.page_content.encode("utf-8"))
    return digest.hexdigest()


def build_or_load_index(
    corpus_dir: Path,
    index_dir: Path,
    *,
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> FAISS:
    """Build a FAISS index or reuse it when documents and settings are unchanged."""
    chunks = load_chunks(corpus_dir, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    embedding_model = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-2")
    signature = _signature(chunks, embedding_model, chunk_size, chunk_overlap)
    signature_path = index_dir / "signature.txt"
    embeddings = GoogleGenerativeAIEmbeddings(model=embedding_model)

    if index_dir.exists() and signature_path.exists():
        try:
            if signature_path.read_text(encoding="utf-8").strip() == signature:
                return FAISS.load_local(
                    str(index_dir), embeddings, allow_dangerous_deserialization=True
                )
        except Exception:
            # Recreate an unusable or stale local index from the source documents.
            pass

    index = FAISS.from_documents(chunks, embeddings)
    index_dir.mkdir(parents=True, exist_ok=True)
    index.save_local(str(index_dir))
    signature_path.write_text(signature, encoding="utf-8")
    return index


def retrieve_evidence(index: FAISS, question: str, top_k: int = 5) -> list[Document]:
    """Return the top matching chunks for a question."""
    return index.similarity_search(question, k=max(1, min(top_k, 10)))


def answer_question(
    index: FAISS,
    question: str,
    *,
    top_k: int = 5,
    model_name: str | None = None,
) -> tuple[str, list[Document]]:
    """Answer from retrieved evidence and return both answer and the passages shown."""
    evidence = retrieve_evidence(index, question, top_k=top_k)
    if not evidence:
        return "The supplied corpus does not provide enough evidence to answer this question.", []

    context_blocks = []
    for item in evidence:
        doc_id = item.metadata.get("document_id", "unknown")
        source = item.metadata.get("source", "unknown source")
        title = item.metadata.get("title", "Untitled document")
        chunk_id = item.metadata.get("chunk_id", "unknown chunk")
        context_blocks.append(
            f"[{doc_id}] {title}\nSource file: {source}\nChunk: {chunk_id}\n"
            f"Evidence:\n{item.page_content.strip()}"
        )

    prompt = f"""Answer the question using only the evidence below. The source corpus is a small
educational set of summaries, not a complete record of the real world.

Requirements:
- Cite factual claims with the document IDs in square brackets, for example [doc003].
- Do not claim a person or organization committed wrongdoing merely because they are mentioned in
  offshore records. Attribute allegations and reported claims to the document.
- If the evidence does not establish an answer, say that the supplied corpus does not provide
  enough information. Do not fill gaps with outside knowledge.
- Be concise, distinguish reported facts from interpretation, and avoid unsupported speculation.

Question:
{question}

Retrieved evidence:
{chr(10).join(context_blocks)}
"""
    model = ChatGoogleGenerativeAI(
        model=model_name or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        temperature=0,
    )
    response = model.invoke(prompt)
    content = response.content
    if isinstance(content, str):
        answer = content.strip()
    else:
        answer = "\n".join(
            str(block.get("text", "")) for block in content if isinstance(block, dict)
        ).strip()
    return answer, evidence


def citation_ids(answer: str) -> set[str]:
    """Extract document IDs cited in a generated answer."""
    return set(re.findall(r"\[(doc\d{3})\]", answer))
