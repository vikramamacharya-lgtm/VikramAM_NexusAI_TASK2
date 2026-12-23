# Task 1 — Evidence-Based RAG Research Assistant

Task 1 implements a standard retrieval-augmented generation pipeline over the supplied Panama
Papers learning corpus. It loads the corpus's text documents, splits them into overlapping chunks,
embeds and indexes the chunks with Gemini Embeddings and FAISS, retrieves evidence for a question,
and asks Gemini to answer only from that evidence. The Streamlit interface shows both the answer
and the retrieved passages with document IDs, file names, and original source URLs.

## Dataset

The `data/NexusAI_Task1_Dataset/` folder contains 25 curated summary documents, document metadata,
original source URLs, and 33 benchmark questions. The benchmark includes cross-document and
unanswerable examples. These are educational summaries, not the original articles or a complete
record of the real world. The dataset's own README describes its attribution and use notes.

## Requirements and setup

- Python 3.10 or newer
- A Gemini API key from [Google AI Studio](https://aistudio.google.com/api-keys)

Run these commands from the `Task1` folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

Set `GOOGLE_API_KEY` in the repository root `.env` file. The root `.env.example` contains the
shared Gemini settings used by both tasks. Keep the actual `.env` file private; Git ignores it.

## Start the interface

```powershell
streamlit run app.py
```

The first question builds the FAISS index and makes embedding requests. Later runs reuse the index
as long as the source documents, chunk settings, and embedding model remain unchanged. Use
**Rebuild document index** in the sidebar after changing the corpus or chunking settings.

## Example questions

- `What role did intermediaries play in the offshore company network?`
- `Does being listed in the Offshore Leaks Database prove wrongdoing?`
- `What exact bank account number did Wintris use?`

For the last question, the corpus benchmark marks the answer as unavailable. The assistant should
say that the supplied corpus does not provide enough information instead of inventing an account
number.

## Example answers

Wording can vary by model. Expected evidence for these questions is listed in the supplied
`benchmark_questions.csv`.

**Question:** `What role did intermediaries play in the offshore company network?`

> Intermediaries introduced or represented clients and connected customers to Mossack Fonseca.
> They included banks, law firms, incorporators, and other middlemen [doc003] [doc004] [doc010].

**Question:** `Does being listed in the Offshore Leaks Database prove wrongdoing?`

> No. A database listing is not proof of wrongdoing. Offshore entities can have legitimate
> purposes, and reported connections should be verified and considered in context
> [doc012] [doc013] [doc014].

**Question:** `What exact bank account number did Wintris use?`

> The supplied corpus does not provide enough information to identify an account number.

In the app, expand **Retrieved evidence** to inspect the passages returned for each question.

## How the pipeline works

1. Read the 25 TXT source files and match each one to its metadata row.
2. Split text into 900-character chunks with 150-character overlap by default. Each chunk keeps a
   document ID, title, source path, reference date, source URLs, chunk ID, and character offset.
3. Generate embeddings with the configured Gemini embedding model and save a local FAISS index.
4. Embed the question and retrieve the top matching chunks.
5. Send the question and those passages to the Gemini chat model with grounding and citation
   instructions.
6. Show the answer and the exact retrieved passages in the interface so the reader can inspect
   the evidence.

The top-k, chunk size, and overlap are adjustable in the sidebar. Similarity scores are not shown
as confidence because they are retrieval distances, not probabilities that an answer is correct.

## Privacy and free-tier note

Document passages are sent to Gemini for embedding and answer generation. Google free-tier access
has quotas and eligibility limits, and its terms allow submitted content to be used to improve
Google products. Use the provided sample corpus or other non-sensitive material with a free key.

## Files

- `app.py` — Streamlit interface with answer and evidence display.
- `src/task1_rag/rag.py` — metadata loading, chunking, FAISS indexing, retrieval, and grounded
  answer generation.
- `data/NexusAI_Task1_Dataset/` — supplied corpus, metadata, and benchmark questions.


demo video google drive
https://drive.google.com/file/d/1PHsCxigR4FZbPKzPR97f4DnTK3P3ae9H/view?usp=drivesdk
