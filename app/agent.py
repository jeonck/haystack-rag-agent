"""Thin Haystack Agent on top of the RAG retrieval pipeline.

The agent is deliberately thin: the RAG pipeline is the star. It has two
tools — ``search_documents`` (runs the retrieval pipeline and returns cited
passages) and ``calculator`` (plain arithmetic, so the agent can do small
numeric work without guessing).

Requires a configured LLM endpoint (``LLM_BASE_URL``); without one,
:func:`build_agent_pipeline` raises a clear error instead of pretending.
"""

from __future__ import annotations

import ast
import operator

from haystack import Pipeline
from haystack.components.agents import Agent
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.dataclasses import ChatMessage
from haystack.tools import Tool
from haystack.utils import Secret

from app.config import Settings
from app.pipelines import build_retrieval_pipeline, format_passages

AGENT_SYSTEM_PROMPT = """You are a helpful assistant for the Haystack RAG example app.
Answer questions using the search_documents tool to look up the indexed
documentation first. Cite the [source: ...] markers the tool returns.
If the tool finds nothing relevant, say so instead of guessing.
Use the calculator tool for arithmetic; never do arithmetic in your head
when a tool is available."""


def _safe_eval(expression: str) -> float:
    """Evaluate a simple arithmetic expression (no names, no calls)."""
    allowed = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
    }
    tree = ast.parse(expression, mode="eval")

    def _eval(node):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in allowed:
            return allowed[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in allowed:
            return allowed[type(node.op)](_eval(node.operand))
        raise ValueError(f"Unsupported expression: {expression!r}")

    return _eval(tree)


def build_agent_pipeline(settings: Settings, document_store) -> Pipeline:
    """Agent pipeline: Agent component with search + calculator tools."""
    if not settings.llm_configured:
        raise RuntimeError(
            "Agent mode needs an LLM endpoint: set LLM_BASE_URL "
            "(and LLM_MODEL) to a running OpenAI-compatible server."
        )
    retrieval_pipe = build_retrieval_pipeline(settings, document_store)

    def search_documents(query: str) -> str:
        from app.pipelines import run_retrieval

        docs = run_retrieval(retrieval_pipe, query, settings)
        return format_passages(docs)

    tools = [
        Tool(
            name="search_documents",
            description=(
                "Search the indexed documentation about the Haystack RAG "
                "example app and return the most relevant passages with "
                "their [source: ...] citations. Use this before answering "
                "any question about the app, its pipelines, or its setup."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The question or search query.",
                    }
                },
                "required": ["query"],
            },
            function=search_documents,
        ),
        Tool(
            name="calculator",
            description="Evaluate a simple arithmetic expression.",
            parameters={
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "e.g. '12 * (3 + 4)'. Numbers and + - * / ** only.",
                    }
                },
                "required": ["expression"],
            },
            function=lambda expression: str(_safe_eval(expression)),
        ),
    ]

    generator = OpenAIChatGenerator(
        api_key=Secret.from_env_var("LLM_API_KEY", strict=False),
        api_base_url=settings.llm_base_url,
        model=settings.llm_model,
        generation_kwargs={"temperature": 0.0},
    )
    pipe = Pipeline()
    pipe.add_component(
        "agent",
        Agent(
            chat_generator=generator,
            tools=tools,
            system_prompt=AGENT_SYSTEM_PROMPT,
            max_agent_steps=10,
        ),
    )
    return pipe


def run_agent(pipe: Pipeline, question: str) -> str:
    """Run one agent turn; return the final message text."""
    result = pipe.run({"agent": {"messages": [ChatMessage.from_user(question)]}})
    messages = result["agent"]["messages"]
    return messages[-1].text or ""
