# NexusAI project

This repository contains two independent document-question-answering projects:

- [Task 1 — Evidence-Based RAG Research Assistant](Task1/README.md): retrieves relevant passages
  and generates a grounded answer with citations and visible evidence.
- [Task 2 — Multi-hop Document Investigation Agent](Task2/README.md): uses a LangGraph agent loop
  that can perform multiple searches before answering a question.

Both projects use Python, FAISS, and Gemini API models. Each task has its own dependencies and
run instructions. They share the `GOOGLE_API_KEY`, `GEMINI_MODEL`, and `GEMINI_EMBEDDING_MODEL`
settings in the repository root `.env` file.

## Set up the shared Gemini key

1. Create a Gemini API key in [Google AI Studio](https://aistudio.google.com/api-keys).
2. Copy `.env.example` to `.env` in the repository root.
3. Put the key in `.env` as `GOOGLE_API_KEY=...`.
4. Follow the setup and run instructions in the README inside the task you want to use.

Never commit `.env`, virtual environments, or generated vector indexes. Google free-tier access
has quotas and eligibility limits; its terms allow submitted content to be used to improve Google
products. Use the supplied sample corpus or other non-sensitive documents with a free key.

## Repository layout

```text
Task1/   Evidence-based RAG assistant and Panama Papers corpus
Task2/   Multi-step document investigation agent
```
