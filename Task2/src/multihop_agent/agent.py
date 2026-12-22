"""LangGraph tool-calling agent for multi-step document investigation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from .retrieval import build_vector_store, make_search_tool

SYSTEM_PROMPT = """You are a careful research agent that answers questions using only the supplied documents.

Investigate before answering. Break a question into facts or relationships to verify, call
search_documents with focused queries, and make additional searches when one result suggests
another entity or evidence gap. Combine evidence from different documents when useful.

Rules:
- Treat retrieved passages as the only source of factual evidence. Never use outside knowledge.
- Cite every factual claim with the exact source path shown by the tool, in [path] form. For PDFs,
  include the page as [path, p. N].
- Distinguish a documented connection from a possibility. Do not infer a relationship from a shared
  name alone.
- When searches do not establish a requested fact, say that the documents do not provide enough
  information. State what you did find and what remains unknown.
- Give a concise answer first, then a short evidence trail explaining how the documents connect.
- Do not cite a search result unless its text supports the nearby claim.
"""


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


def create_agent():
    """Create a LangGraph ReAct loop with a bounded document retrieval tool."""
    data_dir = os.getenv("DOC_AGENT_DATA_DIR", "data/sample_docs")
    index_dir = os.getenv("DOC_AGENT_INDEX_DIR", ".index")
    search_tool = make_search_tool(build_vector_store(Path(data_dir), Path(index_dir)))

    model = ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        temperature=0,
    ).bind_tools([search_tool])

    def call_model(state: AgentState):
        messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
        return {"messages": [model.invoke(messages)]}

    graph = StateGraph(AgentState)
    graph.add_node("investigate", call_model)
    graph.add_node("tools", ToolNode([search_tool]))
    graph.add_edge(START, "investigate")
    graph.add_conditional_edges("investigate", tools_condition)
    graph.add_edge("tools", "investigate")
    return graph.compile()


def run_question(question: str, max_searches: int | None = None) -> str:
    """Run one investigation and return the agent's final answer."""
    graph = create_agent()
    limit = max_searches or int(os.getenv("DOC_AGENT_MAX_SEARCHES", "6"))
    result = graph.invoke(
        {"messages": [("user", question)]},
        config={"recursion_limit": max(8, limit * 2 + 4)},
    )
    final = result["messages"][-1]
    return str(final.content)
