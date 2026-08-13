"""Assemble the bounded LangGraph workflow.

START -> retrieve -> quality_gate
    quality_gate --sufficient--> generate -> validate
        validate --done----> END
        validate --retry---> generate   (bounded by MAX_ITERATIONS)
        validate --refuse--> cannot_answer -> END
    quality_gate --insufficient--> cannot_answer -> END
"""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from app.config import Settings, get_settings
from app.graph.nodes import (
    make_cannot_answer,
    make_generate,
    make_quality_gate,
    make_retrieve,
    make_route_after_validate,
    make_validate,
    route_after_quality_gate,
)
from app.graph.state import GraphState
from app.llm.client import LLMClient
from app.retrieval.pinecone_store import PineconeStore


def build_graph(store: PineconeStore, llm: LLMClient, settings: Settings | None = None):
    settings = settings or get_settings()

    g = StateGraph(GraphState)
    g.add_node("retrieve", make_retrieve(store, settings))
    g.add_node("quality_gate", make_quality_gate(settings))
    g.add_node("generate", make_generate(llm))
    g.add_node("validate", make_validate())
    g.add_node("cannot_answer", make_cannot_answer())

    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "quality_gate")
    g.add_conditional_edges(
        "quality_gate",
        route_after_quality_gate,
        {"sufficient": "generate", "insufficient": "cannot_answer"},
    )
    g.add_edge("generate", "validate")
    g.add_conditional_edges(
        "validate",
        make_route_after_validate(settings),
        {"done": END, "retry": "generate", "refuse": "cannot_answer"},
    )
    g.add_edge("cannot_answer", END)

    return g.compile()


def build_default_graph(settings: Settings | None = None):
    """Wire the graph with real Pinecone + LLM clients."""
    settings = settings or get_settings()
    store = PineconeStore(settings)
    llm = LLMClient(settings)
    return build_graph(store, llm, settings)
