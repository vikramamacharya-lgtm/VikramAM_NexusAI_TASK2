# Video walkthrough script

**Target length:** 3–4 minutes

Before recording, activate the project's virtual environment, install the project with
`python -m pip install -e .`, and set `GOOGLE_API_KEY` in `.env`. Keep `.env` closed throughout the
recording so the key stays private. The sample organizations and people are fictional.

## 0:00–0:25 — Introduction

**Show:** The `Task-2` folder.

**Say:**

> Hi, this is my multi-hop document investigation agent. It takes a question, searches a folder of
> documents for evidence, and can search again before it combines the findings into a cited answer.
> This demo uses fictional companies and people.

## 0:25–0:55 — Show the knowledge base

**Show:** `data/sample_docs`. Briefly open `02_harbor_company.md` and `03_atlas_project.md`.

**Say:**

> The sample knowledge base contains four short Markdown documents about two companies, a project,
> and a business relationships register. One document says Lena Ortiz worked at Northstar and later
> joined Harbor. Another describes the Atlas project and who worked on it. The agent can also read
> UTF-8 text files and PDFs placed in the data folder.

## 0:55–1:40 — Investigate a company connection

**Show and run:**

```powershell
python -m multihop_agent.cli "How are Northstar Analytics and Harbor Mobility connected?"
```

**Say while it runs:**

> The agent has a document search tool. Gemini decides which evidence to look for, and FAISS
> retrieves matching passages from the local document index. When the agent needs more evidence, it
> can call the search tool again before it answers.

**Show the answer and source citations. Then say:**

> The answer should identify Lena Ortiz as an employee connection, with citations to the company
> documents. It should also say the documents don’t establish a direct contract or partnership
> between the companies.

## 1:40–2:20 — Check a possible project link

**Show and run:**

```powershell
python -m multihop_agent.cli "Did Harbor Mobility participate in the Atlas Transit Forecasting project?"
```

**Say:**

> This question checks a specific possible connection. The project document names Northstar and the
> project team, and says Harbor is not named as a participant or contractor. The answer should cite
> that project file and avoid claiming more than the document supports.

## 2:20–3:10 — Explain the code

**Show:** `src/multihop_agent/agent.py`, then `retrieval.py`.

**Say:**

> `agent.py` builds the LangGraph loop. Gemini can either call the search tool or return its final
> answer. A tool result goes back to Gemini, so it can decide whether another search is needed.
>
> `retrieval.py` loads Markdown, text, and PDF files, stores their paths for citations, creates
> embeddings with Gemini, and searches the FAISS index. If source documents change, the index is
> rebuilt. The instructions tell Gemini to use the retrieved documents as evidence and to say when
> the documents don’t provide enough information.

## 3:10–3:30 — Close

**Show:** `README.md`.

**Say:**

> The README explains setup, configuration, and example questions. This project shows the difference
> between a single retrieval answer and an agent that can investigate across documents in multiple
> steps, then give an answer with source references.

Keep the answer and its source citations visible long enough to read. Wording can vary between runs.
