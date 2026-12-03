"""FastAPI app: minimal single-page chat UI + JSON endpoints.

Endpoints
---------
GET  /               the chat UI (static/index.html)
GET  /api/health     mode + backend summary (no secrets)
GET  /api/sources    files currently indexed in the document store
POST /api/query      {"question": str} -> RAG answer or retrieved passages
POST /api/agent      {"question": str} -> agent answer (needs an LLM endpoint)

In demo mode the app indexes ``docs/`` into the in-memory store on startup
so the UI answers out of the box. In full/local mode indexing is the
operator's job (``python -m app.cli index``) and startup does not re-index.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.agent import build_agent_pipeline, run_agent
from app.config import Settings
from app.pipelines import (
    build_query_pipeline,
    format_passages,
    get_document_store,
    index_docs,
    run_query,
)

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


class Question(BaseModel):
    question: str


class Answer(BaseModel):
    answer: str
    sources: list[str]
    mode: str
    generated: bool


def _sources_of(documents) -> list[str]:
    seen: list[str] = []
    for doc in documents:
        src = (doc.meta or {}).get("file_path", "unknown")
        if src not in seen:
            seen.append(src)
    return seen


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    state: dict = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        store = get_document_store(settings)
        state["settings"] = settings
        state["store"] = store
        if settings.mode == "demo":
            # Index the sample corpus so the UI works out of the box.
            if store.count_documents() == 0:
                state["indexed"] = index_docs(settings, store, settings.docs_dir)
            else:
                state["indexed"] = store.count_documents()
        state["query_pipeline"] = build_query_pipeline(settings, store)
        yield

    app = FastAPI(title="Haystack RAG + Agent example", lifespan=lifespan)

    @app.get("/api/health")
    def health():
        return {
            "status": "ok",
            **settings.describe(),
            "indexed_documents": state["store"].count_documents(),
        }

    @app.get("/api/sources")
    def sources():
        docs = state["store"].filter_documents()
        return {"sources": _sources_of(docs)}

    @app.get("/")
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    @app.post("/api/query", response_model=Answer)
    def query(body: Question):
        question = body.question.strip()
        if not question:
            raise HTTPException(status_code=400, detail="question must not be empty")
        result = run_query(state["query_pipeline"], question, settings)
        if "generator" in result:
            reply = result["generator"]["replies"][0]
            docs = result.get("prompt_builder", {}).get("documents", [])
            # Documents are also available from the retrieval branch output.
            if not docs:
                for key in ("reranker", "joiner", "retriever"):
                    if key in result:
                        docs = result[key]["documents"]
                        break
            return Answer(
                answer=reply.text or "",
                sources=_sources_of(docs),
                mode=settings.mode,
                generated=True,
            )
        docs = []
        for key in ("reranker", "joiner", "retriever"):
            if key in result:
                docs = result[key]["documents"]
                break
        return Answer(
            answer=format_passages(docs),
            sources=_sources_of(docs),
            mode=settings.mode,
            generated=False,
        )

    @app.post("/api/agent", response_model=Answer)
    def agent(body: Question):
        question = body.question.strip()
        if not question:
            raise HTTPException(status_code=400, detail="question must not be empty")
        if not settings.llm_configured:
            raise HTTPException(
                status_code=503,
                detail="Agent mode needs an LLM endpoint (set LLM_BASE_URL).",
            )
        if "agent_pipeline" not in state:
            state["agent_pipeline"] = build_agent_pipeline(settings, state["store"])
        return Answer(
            answer=run_agent(state["agent_pipeline"], question),
            sources=[],
            mode=settings.mode,
            generated=True,
        )

    return app


app = create_app()
