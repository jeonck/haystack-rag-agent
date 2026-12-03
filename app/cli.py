"""CLI: index documents, ask questions, serve the API.

Usage:
    python -m app.cli index [docs_dir]   # index docs/ into the store
    python -m app.cli ask "question"     # RAG answer (or passages, no LLM)
    python -m app.cli ask "question" --agent
    python -m app.cli serve              # uvicorn on 0.0.0.0:8000
"""

from __future__ import annotations

import argparse
import sys

from app.agent import build_agent_pipeline, run_agent
from app.config import Settings
from app.pipelines import (
    build_query_pipeline,
    format_passages,
    get_document_store,
    index_docs,
    run_query,
)


def cmd_index(settings: Settings, docs_dir: str) -> int:
    store = get_document_store(settings)
    written = index_docs(settings, store, docs_dir)
    print(f"Indexed {written} document chunks from {docs_dir} (mode={settings.mode}).")
    return 0


def cmd_ask(settings: Settings, question: str, use_agent: bool) -> int:
    store = get_document_store(settings)
    if settings.mode == "demo" and store.count_documents() == 0:
        written = index_docs(settings, store, settings.docs_dir)
        print(f"(demo mode: indexed {written} chunks from {settings.docs_dir})")
    if use_agent:
        pipe = build_agent_pipeline(settings, store)
        print(run_agent(pipe, question))
        return 0
    pipe = build_query_pipeline(settings, store)
    result = run_query(pipe, question, settings)
    if "generator" in result:
        print(result["generator"]["replies"][0].text)
        return 0
    docs = []
    for key in ("reranker", "joiner", "retriever"):
        if key in result:
            docs = result[key]["documents"]
            break
    print(format_passages(docs))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="app.cli", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="Index documents into the store.")
    p_index.add_argument("docs_dir", nargs="?", default="docs")

    p_ask = sub.add_parser("ask", help="Ask a question.")
    p_ask.add_argument("question")
    p_ask.add_argument("--agent", action="store_true", help="Use the agent.")

    p_serve = sub.add_parser("serve", help="Serve the FastAPI app.")
    p_serve.add_argument("--host", default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)
    settings = Settings.from_env()
    print(f"Mode: {settings.mode} (HAYSTACK_MODE / auto-detected)")

    if args.command == "index":
        return cmd_index(settings, args.docs_dir)
    if args.command == "ask":
        return cmd_ask(settings, args.question, args.agent)
    if args.command == "serve":
        import uvicorn

        uvicorn.run("app.api:app", host=args.host, port=args.port)
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
