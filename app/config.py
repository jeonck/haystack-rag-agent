"""Single configuration module for the Haystack RAG + Agent example app.

Every backend address, model name and key comes from environment variables.
Nothing is hardcoded: the same code runs in demo mode (no services at all),
local-hybrid mode (a local embedding model) and full mode
(Qdrant + TEI + vLLM).

Modes
-----
- ``demo`` (default): InMemoryDocumentStore + BM25 retrieval. No embeddings,
  no LLM, no external service. The app answers from retrieved passages only
  when no LLM endpoint is configured.
- ``local``: InMemory store + sentence-transformers embeddings + BM25, fused
  with DocumentJoiner (reciprocal rank fusion). Needs a local embedding
  model download (set LOCAL_EMBEDDING_MODEL).
- ``full``: Qdrant + TEI embeddings (dense bge-m3 via the OpenAI-compatible
  endpoint, sparse bge-m3 via TEI ``/embed_sparse``) + QdrantHybridRetriever
  (RRF inside Qdrant) + optional TEI reranker + vLLM chat model.

Set HAYSTACK_MODE explicitly, or let it auto-detect: QDRANT_URL set means
``full``; LOCAL_EMBEDDING_MODEL set means ``local``; otherwise ``demo``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "") or default)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "y", "on")


@dataclass
class Settings:
    """All settings, read from the environment at construction time."""

    mode: str = "demo"

    # Document store
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "haystack-docs"
    qdrant_api_key: str = ""

    # Embeddings (TEI, full mode)
    tei_base_url: str = "http://localhost:8080/v1"
    tei_embedding_model: str = "BAAI/bge-m3"
    tei_embedding_dim: int = 1024
    # TEI native (non-OpenAI) base URL used for /embed_sparse and /rerank.
    # Usually the same host as tei_base_url without the trailing /v1.
    tei_native_base_url: str = "http://localhost:8080"
    tei_reranker_url: str = ""

    # LLM (vLLM OpenAI-compatible server, full mode)
    llm_base_url: str = "http://localhost:8000/v1"
    llm_model: str = "Qwen/Qwen3-32B"

    # Local embedding model (local mode only), e.g.
    # "sentence-transformers/all-MiniLM-L6-v2"
    local_embedding_model: str = ""

    # Retrieval / reranking
    top_k_retrieval: int = 50
    top_k_reranked: int = 5
    top_k_demo: int = 10
    enable_reranker: bool = True

    # Chunking — matches the modular-RAG design values (800 / 120).
    # Note: Haystack's DocumentSplitter counts words, not tokens, so these
    # are word counts approximating the 800-token design value.
    split_length: int = 800
    split_overlap: int = 120

    docs_dir: str = "docs"

    @classmethod
    def from_env(cls) -> "Settings":
        mode = _env("HAYSTACK_MODE", "").strip().lower()
        if not mode:
            if _env("QDRANT_URL"):
                mode = "full"
            elif _env("LOCAL_EMBEDDING_MODEL"):
                mode = "local"
            else:
                mode = "demo"
        if mode not in ("demo", "local", "full"):
            raise ValueError(f"Unknown HAYSTACK_MODE: {mode!r} (demo | local | full)")

        tei_base_url = _env("TEI_BASE_URL", "http://localhost:8080/v1")
        # The OpenAI client refuses to construct with no api_key at all,
        # even against servers that ignore it (TEI/vLLM). Default both
        # keys to the conventional dummy value; a real key in the
        # environment always wins. The app reads them back through
        # Secret.from_env_var, so pipelines stay serialisable.
        os.environ.setdefault("TEI_API_KEY", "not-needed")
        os.environ.setdefault("LLM_API_KEY", "not-needed")
        return cls(
            mode=mode,
            qdrant_url=_env("QDRANT_URL", "http://localhost:6333"),
            qdrant_collection=_env("QDRANT_COLLECTION", "haystack-docs"),
            qdrant_api_key=_env("QDRANT_API_KEY", ""),
            tei_base_url=tei_base_url,
            tei_embedding_model=_env("TEI_EMBEDDING_MODEL", "BAAI/bge-m3"),
            tei_embedding_dim=_env_int("TEI_EMBEDDING_DIM", 1024),
            tei_native_base_url=_env(
                "TEI_NATIVE_BASE_URL", tei_base_url.removesuffix("/v1")
            ),
            tei_reranker_url=_env("TEI_RERANKER_URL", ""),
            llm_base_url=_env("LLM_BASE_URL", "http://localhost:8000/v1"),
            llm_model=_env("LLM_MODEL", "Qwen/Qwen3-32B"),
            local_embedding_model=_env("LOCAL_EMBEDDING_MODEL", ""),
            top_k_retrieval=_env_int("TOP_K_RETRIEVAL", 50),
            top_k_reranked=_env_int("TOP_K_RERANKED", 5),
            top_k_demo=_env_int("TOP_K_DEMO", 10),
            enable_reranker=_env_bool("ENABLE_RERANKER", True),
            split_length=_env_int("SPLIT_LENGTH", 800),
            split_overlap=_env_int("SPLIT_OVERLAP", 120),
            docs_dir=_env("DOCS_DIR", "docs"),
        )

    @property
    def llm_configured(self) -> bool:
        """True when an LLM endpoint is configured (demo mode: LLM_BASE_URL set)."""
        return bool(os.environ.get("LLM_BASE_URL"))

    @property
    def reranker_configured(self) -> bool:
        return self.enable_reranker and bool(self.tei_reranker_url)

    def describe(self) -> dict:
        """Safe summary for logs/health endpoints (no secrets)."""
        return {
            "mode": self.mode,
            "qdrant_url": self.qdrant_url if self.mode == "full" else None,
            "qdrant_collection": self.qdrant_collection,
            "tei_embedding_model": self.tei_embedding_model,
            "llm_model": self.llm_model,
            "llm_configured": self.llm_configured,
            "reranker_configured": self.reranker_configured,
            "split_length": self.split_length,
            "split_overlap": self.split_overlap,
        }
