# Multi-hop Document Investigation Agent

A small command-line research agent that investigates a question across local documents. It uses
LangGraph for the agent loop, a Gemini chat model for planning and synthesis, Gemini embeddings,
and FAISS for document retrieval. The agent can search repeatedly, combine evidence across files,
and cite source paths in its final answer.

The included company and project documents are **fictional sample data**. Put your own `.txt`,
`.md`, or `.pdf` files in `data/` to investigate them. The project does not include or redistribute
MultiHop-RAG; using the small sample corpus keeps setup quick and makes the expected demo outputs
reproducible.

## Features

- One LangGraph agent with a `search_documents` retrieval tool.
- Multiple focused searches before the answer, useful for connecting entities across documents.
- FAISS vector search over a local document collection.
- Evidence-only answers with source path citations and an explicit insufficient-evidence response.
- Command-line interface and a small fictional corpus for a quick demonstration.
- Automatic index rebuild when source files or the embedding model change.

## Requirements

- Python 3.10 or newer
- A Gemini API key from Google AI Studio

## Setup

From the `Task-2` folder:

### Windows PowerShell

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Use the Python shown by `python --version` for the whole setup. Python 3.11 is not required if a
supported Python is already installed. If PowerShell blocks activation scripts, run
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that terminal and activate again.

Create a key in [Google AI Studio](https://aistudio.google.com/api-keys). Edit `.env` and set
`GOOGLE_API_KEY` to your key. The default model settings are:

```dotenv
GOOGLE_API_KEY=your_google_ai_studio_key
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_EMBEDDING_MODEL=gemini-embedding-2
DOC_AGENT_DATA_DIR=data/sample_docs
DOC_AGENT_INDEX_DIR=.index
DOC_AGENT_MAX_SEARCHES=6
```

Keep `.env` private; it is excluded by `.gitignore`.

Google's free tier has limited quotas and access can depend on account eligibility. Its free-tier
terms also allow submitted content to be used to improve Google products, so use the fictional
sample documents or other non-sensitive documents. Check the current [Gemini model pricing and
free-tier details](https://ai.google.dev/gemini-api/docs/pricing) before using other data.

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e .
cp .env.example .env
```

Create a key in [Google AI Studio](https://aistudio.google.com/api-keys) and set `GOOGLE_API_KEY`
in `.env` before starting the agent.

## Run

Ask a question directly:

```bash
python -m multihop_agent.cli "How are Northstar Analytics and Harbor Mobility connected?"
```

Or start the installed CLI without a question and enter one at the prompt:

```bash
python -m multihop_agent.cli
```

Point the agent at another folder of documents:

```bash
python -m multihop_agent.cli --data-dir data/my_documents "What connects these organizations?"
```

Supported inputs are UTF-8 `.txt`, `.md`, and `.pdf` files. PDF citations include page numbers.
The first run creates a local `.index/` folder; it is ignored by Git and can be rebuilt from the
source documents.

## Example investigations

These are representative outputs from the included sample files. Exact wording can vary by model.

**Question:** `How are Northstar Analytics and Harbor Mobility connected?`

> Northstar and Harbor have a documented employee connection: Lena Ortiz worked at Northstar on
> transport forecasting projects and later joined Harbor as Director of Network Planning
> [02_harbor_company.md]. Northstar also delivered the Atlas Transit Forecasting project for the
> City of Pune, where Ortiz prepared route demand models [01_northstar_company.md]
> [03_atlas_project.md]. The documents do not establish a direct contract, partnership, investment,
> or joint venture between Northstar and Harbor [04_partnerships.md].

**Question:** `Did Harbor Mobility participate in the Atlas Transit Forecasting project?`

> The project record names Northstar Analytics as the vendor and Lena Ortiz and Arjun Mehta as
> members of the delivery team. It explicitly says Harbor Mobility was not named as a participant
> or contractor [03_atlas_project.md]. The available documents do not show Harbor participating
> in Atlas.

**Question:** `Who funded Harbor Mobility's Atlas project?`

> The documents do not provide enough information to identify a funder. They describe Harbor's
> Mumbai operating contract and Northstar's separate Atlas work for the City of Pune, but do not
> connect Harbor to Atlas or identify project funding [03_atlas_project.md] [04_partnerships.md].

## How it works

1. The CLI loads settings from `.env` and reads the selected document folder.
2. `retrieval.py` loads each supported file, keeps its relative file path as source metadata, and
   creates or reuses a FAISS index. Embeddings are generated using the configured Gemini embedding
   model.
3. The LangGraph agent receives the question and decides what focused evidence to look for. Its
   `search_documents` tool retrieves the most relevant passages.
4. Retrieved passages return to the agent. It can issue another search when it needs to verify an
   entity, relationship, or missing fact.
5. The agent writes an answer grounded in retrieved passages and cites the source paths. If the
   documents do not support a conclusion, its instructions require it to say so.

The model can still make mistakes. Check the cited passages for important decisions, and do not
treat lack of a search result as proof that a real-world relationship does not exist.

## Project layout

```text
Task-2/
├── data/sample_docs/       # Fictional demo knowledge base
├── docs/demo_script.md     # Suggested short video walkthrough
├── src/multihop_agent/
│   ├── agent.py            # LangGraph investigation loop
│   ├── cli.py              # Command-line entry point
│   └── retrieval.py        # Load, index, and search documents
├── .env.example
├── pyproject.toml
└── README.md
```

## Short video

Record a 2–3 minute screen walkthrough following [`docs/demo_script.md`](docs/demo_script.md).
The script demonstrates a cross-document relationship question and an evidence-gap question.
Do not include your API key in the recording.

## Push to GitHub

From the repository root, stage the project folder and push your branch as usual:

```bash
git add Task-2
git commit -m "Add multi-hop document investigation agent"
git push
```

The virtual environment, API key, and generated vector index are ignored by Git.
