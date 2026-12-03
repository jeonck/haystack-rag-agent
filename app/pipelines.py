"""Haystack 3.5.0 pipelines: indexing, retrieval, query (RAG) and agent.

All component import paths below were verified against the installed
haystack-ai 3.5.0 / qdrant-haystack 14.0.0 / huggingface-api-haystack 3.1.2.
Changes vs the 2.31.1 version of this file (see README for the full list):

- ``HuggingFaceTEIRanker`` moved out of Haystack core into
  ``huggingface-api-haystack``:
  ``haystack_integrations.components.rankers.huggingface_api``.
- ``SentenceTransformersTextEmbedder`` / ``...DocumentEmbedder`` moved
  into ``sentence-transformers-haystack`` and are imported lazily inside
  the local-mode branches, so demo/full mode never need torch.
- The TEI sparse embedders are now OFFICIAL: ``huggingface-api-haystack``
  ships ``HuggingFaceTEISparseTextEmbedder`` /
  ``HuggingFaceTEISparseDocumentEmbedder`` (same TEI ``/embed_sparse``
  endpoint, same output sockets). The custom ``app.tei_sparse``
  implementation was deleted; that module is now only a re-export shim.
- ``QdrantBM25Retriever`` still does not exist in qdrant-haystack 14.0.0.
  Full-mode hybrid retrieval is ``QdrantHybridRetriever`` (dense + sparse,
  RRF fused inside Qdrant).

Pipeline shapes
---------------
Indexing (all modes):
    TextFileToDocument / MarkdownToDocument / PyPDFToDocument
      (only the converters for the file types actually present)
      -> DocumentCleaner
      -> DocumentSplitter (word-based, 800 / 120)
      -> [dense embedder] -> [sparse embedder, full mode only]
      -> DocumentWriter

Query:
- demo:  InMemoryBM25Retriever -> [ChatPromptBuilder -> OpenAIChatGenerator]
- local: SentenceTransformersTextEmbedder -> InMemoryEmbeddingRetriever -+
         InMemoryBM25Retriever ------------------------------------------+-> DocumentJoiner (RRF)
                                                                              -> [prompt -> generator]
- full:  OpenAITextEmbedder (TEI) -> QdrantHybridRetriever <- HuggingFaceTEISparseTextEmbedder
              -> [HuggingFaceTEIRanker] -> [prompt builder -> generator.messages]

The generator (and prompt builder) are added only when an LLM endpoint is
configured; otherwise the query pipeline is retrieval-only and returns the
passages with their sources.
"""

from __future__ import annotations

from pathlib import Path

from haystack import Document, Pipeline, component
from haystack.components.builders import ChatPromptBuilder
from haystack.components.converters import (
    MarkdownToDocument,
    PyPDFToDocument,
    TextFileToDocument,
)
from haystack.components.embedders import (
    OpenAIDocumentEmbedder,
    OpenAITextEmbedder,
)
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.components.joiners import DocumentJoiner
from haystack.components.preprocessors import DocumentCleaner, DocumentSplitter
from haystack.components.retrievers import (
    InMemoryBM25Retriever,
    InMemoryEmbeddingRetriever,
)
from haystack.components.writers import DocumentWriter
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack.document_stores.types import DuplicatePolicy
from haystack.utils import Secret
from haystack_integrations.components.embedders.huggingface_api import (
    HuggingFaceTEISparseDocumentEmbedder,
    HuggingFaceTEISparseTextEmbedder,
)
from haystack_integrations.components.rankers.huggingface_api import (
    HuggingFaceTEIRanker,
)
from haystack_integrations.components.retrievers.qdrant import (
    QdrantEmbeddingRetriever,
    QdrantHybridRetriever,
)
from haystack_integrations.document_stores.qdrant import QdrantDocumentStore

from app.config import Settings

# NOTE: SentenceTransformers embedders live in the separate
# sentence-transformers-haystack package since Haystack 3.0 and are
# imported lazily inside the local-mode branches below, so demo/full
# mode never need torch. See requirements-local.txt.

CITATION_PROMPT = """You answer questions about the Haystack RAG example app using ONLY the documents below.

Rules:
- Answer only from the documents. Do not use outside knowledge.
- Attach a citation like [source: <file>] to every factual claim, using the document's file name from its metadata.
- If the documents do not contain the answer, say exactly: "I don't have evidence for that in the indexed documents." Do not guess.
- Keep the answer short and direct.

Documents:
{% for doc in documents %}
--- [source: {{ doc.meta.get('file_path', 'unknown') }}] ---
{{ doc.content }}
{% endfor %}

Question: {{ query }}
Answer:"""


def get_document_store(settings: Settings):
    """Return the document store for the configured mode."""
    if settings.mode == "full":
        return QdrantDocumentStore(
            url=settings.qdrant_url,
            index=settings.qdrant_collection,
            embedding_dim=settings.tei_embedding_dim,
            use_sparse_embeddings=True,
            # Env-var secret (not a token secret) so the pipeline stays
            # serialisable with pipeline.dumps().
            api_key=Secret.from_env_var("QDRANT_API_KEY", strict=False)
            if settings.qdrant_api_key
            else None,
        )
    return InMemoryDocumentStore()


# Converters used by the indexing pipeline, keyed by file extension.
# MultiFileConverter is intentionally NOT used: it eagerly instantiates a
# converter for every file type (docx, html, xlsx, pptx, ...) and fails
# unless all of their optional dependencies are installed.
_CONVERTERS = {
    ".md": ("md_converter", MarkdownToDocument),
    ".txt": ("txt_converter", TextFileToDocument),
    ".pdf": ("pdf_converter", PyPDFToDocument),
}


def build_indexing_pipeline(
    settings: Settings, document_store, extensions: set[str] | None = None
) -> Pipeline:
    """Converters -> cleaner -> splitter -> [embedders] -> writer.

    Only the converters for ``extensions`` (default: .md/.txt/.pdf) are
    added, so indexing a directory of Markdown files needs no PDF or
    DOCX dependency beyond what is installed.
    """
    pipe = Pipeline()
    wanted = extensions or set(_CONVERTERS)
    for ext in sorted(wanted & set(_CONVERTERS)):
        name, cls = _CONVERTERS[ext]
        pipe.add_component(name, cls())
    pipe.add_component("cleaner", DocumentCleaner())
    pipe.add_component(
        "splitter",
        DocumentSplitter(
            split_by="word",
            split_length=settings.split_length,
            split_overlap=settings.split_overlap,
            # respect_sentence_boundary=True would require nltk + a punkt
            # download at runtime; plain word splitting keeps demo mode
            # dependency-free.
            respect_sentence_boundary=False,
        ),
    )
    for ext in sorted(wanted & set(_CONVERTERS)):
        name, _ = _CONVERTERS[ext]
        pipe.connect(f"{name}.documents", "cleaner.documents")
    pipe.connect("cleaner.documents", "splitter.documents")

    last = "splitter"
    if settings.mode == "full":
        pipe.add_component(
            "dense_embedder",
            OpenAIDocumentEmbedder(
                # Env-var secret so the pipeline stays serialisable;
                # TEI needs no key, the var is normally unset.
                api_key=Secret.from_env_var("TEI_API_KEY", strict=False),
                api_base_url=settings.tei_base_url,
                model=settings.tei_embedding_model,
                dimensions=settings.tei_embedding_dim,
            ),
        )
        pipe.add_component(
            "sparse_embedder",
            HuggingFaceTEISparseDocumentEmbedder(
                api_base_url=settings.tei_native_base_url
            ),
        )
        pipe.connect("splitter.documents", "dense_embedder.documents")
        pipe.connect("dense_embedder.documents", "sparse_embedder.documents")
        last = "sparse_embedder"
    elif settings.mode == "local":
        # Lazy import: sentence-transformers-haystack (and torch) is an
        # optional dependency, see requirements-local.txt.
        from haystack_integrations.components.embedders.sentence_transformers import (  # noqa: E501
            SentenceTransformersDocumentEmbedder,
        )

        pipe.add_component(
            "dense_embedder",
            SentenceTransformersDocumentEmbedder(
                model=settings.local_embedding_model
            ),
        )
        pipe.connect("splitter.documents", "dense_embedder.documents")
        last = "dense_embedder"

    pipe.add_component(
        "writer",
        DocumentWriter(
            document_store=document_store, policy=DuplicatePolicy.OVERWRITE
        ),
    )
    pipe.connect(f"{last}.documents", "writer.documents")
    return pipe


def build_retrieval_pipeline(settings: Settings, document_store) -> Pipeline:
    """Retrieval only — returns ``{"documents": [...]}``.

    demo:  BM25.
    local: dense + BM25 fused by DocumentJoiner (reciprocal rank fusion).
    full:  QdrantHybridRetriever (dense + sparse, RRF inside Qdrant).
    """
    pipe = Pipeline()
    if settings.mode == "full":
        pipe.add_component(
            "dense_embedder",
            OpenAITextEmbedder(
                api_key=Secret.from_env_var("TEI_API_KEY", strict=False),
                api_base_url=settings.tei_base_url,
                model=settings.tei_embedding_model,
                dimensions=settings.tei_embedding_dim,
            ),
        )
        pipe.add_component(
            "sparse_embedder",
            HuggingFaceTEISparseTextEmbedder(
                api_base_url=settings.tei_native_base_url
            ),
        )
        pipe.add_component(
            "retriever",
            QdrantHybridRetriever(
                document_store=document_store,
                top_k=settings.top_k_retrieval,
            ),
        )
        pipe.connect("dense_embedder.embedding", "retriever.query_embedding")
        pipe.connect(
            "sparse_embedder.sparse_embedding",
            "retriever.query_sparse_embedding",
        )
    elif settings.mode == "local":
        # Lazy import: sentence-transformers-haystack (and torch) is an
        # optional dependency, see requirements-local.txt.
        from haystack_integrations.components.embedders.sentence_transformers import (  # noqa: E501
            SentenceTransformersTextEmbedder,
        )

        pipe.add_component(
            "dense_embedder",
            SentenceTransformersTextEmbedder(model=settings.local_embedding_model),
        )
        pipe.add_component(
            "dense_retriever",
            InMemoryEmbeddingRetriever(
                document_store=document_store, top_k=settings.top_k_retrieval
            ),
        )
        pipe.add_component(
            "bm25_retriever",
            InMemoryBM25Retriever(
                document_store=document_store, top_k=settings.top_k_retrieval
            ),
        )
        pipe.add_component(
            "joiner",
            DocumentJoiner(
                join_mode="reciprocal_rank_fusion",
                top_k=settings.top_k_retrieval,
            ),
        )
        pipe.connect("dense_embedder.embedding", "dense_retriever.query_embedding")
        pipe.connect("dense_retriever.documents", "joiner.documents")
        pipe.connect("bm25_retriever.documents", "joiner.documents")
    else:  # demo
        pipe.add_component(
            "retriever",
            InMemoryBM25Retriever(
                document_store=document_store, top_k=settings.top_k_demo
            ),
        )

    if settings.mode == "full" and settings.reranker_configured:
        pipe.add_component(
            "reranker",
            HuggingFaceTEIRanker(
                url=settings.tei_reranker_url, top_k=settings.top_k_reranked
            ),
        )
        pipe.connect("retriever.documents", "reranker.documents")
    return pipe


def build_query_pipeline(settings: Settings, document_store) -> Pipeline:
    """Retrieval + (optional) citation-mandatory answer generation.

    Without a configured LLM endpoint the pipeline is retrieval-only:
    it returns documents and the caller formats them as passages.
    """
    pipe = build_retrieval_pipeline(settings, document_store)
    if not settings.llm_configured:
        return pipe

    # The retrieval pipeline's last component outputs "documents".
    last = "reranker" if "reranker" in pipe.graph.nodes else (
        "joiner" if "joiner" in pipe.graph.nodes else "retriever"
    )
    pipe.add_component(
        "prompt_builder", ChatPromptBuilder(template=CITATION_PROMPT)
    )
    pipe.add_component(
        "generator",
        OpenAIChatGenerator(
            # Env-var secret (strict=False): vLLM needs no key, and a
            # token secret would break pipeline.dumps().
            api_key=Secret.from_env_var("LLM_API_KEY", strict=False),
            api_base_url=settings.llm_base_url,
            model=settings.llm_model,
            generation_kwargs={"temperature": 0.0},
        ),
    )
    pipe.connect(f"{last}.documents", "prompt_builder.documents")
    # Haystack 3.x: the chat generator's input socket is "messages"
    # (list[ChatMessage] | str). The 2.x "prompt" socket is gone.
    pipe.connect("prompt_builder.prompt", "generator.messages")
    return pipe


def _retrieval_inputs(pipe: Pipeline, query: str) -> dict:
    """Build the run inputs for a retrieval pipeline from the query."""
    inputs: dict = {}
    if "dense_embedder" in pipe.graph.nodes:
        inputs["dense_embedder"] = {"text": query}
    if "sparse_embedder" in pipe.graph.nodes:
        inputs["sparse_embedder"] = {"text": query}
    if "bm25_retriever" in pipe.graph.nodes:
        inputs["bm25_retriever"] = {"query": query}
    elif "retriever" in pipe.graph.nodes and "dense_embedder" not in pipe.graph.nodes:
        # Demo mode: the retriever itself takes the raw query.
        inputs["retriever"] = {"query": query}
    return inputs


def run_retrieval(pipe: Pipeline, query: str, settings: Settings) -> list[Document]:
    """Run a retrieval pipeline and return the documents."""
    result = pipe.run(_retrieval_inputs(pipe, query))
    # The last component's output is always under "documents".
    for key in ("reranker", "joiner", "retriever"):
        if key in result:
            return result[key]["documents"]
    return result.get("documents", [])


def run_query(pipe: Pipeline, query: str, settings: Settings) -> dict:
    """Run a query pipeline; returns the raw pipeline result dict.

    Retrieval-only pipelines return {"documents": ...} under the last
    component's name; pipelines with a generator return the chat reply
    under ``generator`` (``replies``) plus the retrieved ``documents``.
    """
    inputs = _retrieval_inputs(pipe, query)
    if "prompt_builder" in pipe.graph.nodes:
        inputs["prompt_builder"] = {"query": query}
    return pipe.run(inputs)


def format_passages(documents: list[Document]) -> str:
    """Render retrieved documents as cited passages (no LLM needed)."""
    if not documents:
        return "No passages found in the indexed documents."
    parts = []
    for doc in documents:
        source = (doc.meta or {}).get("file_path", "unknown")
        score = f" (score {doc.score:.3f})" if doc.score is not None else ""
        parts.append(f"--- [source: {source}]{score} ---\n{doc.content}")
    return "\n\n".join(parts)


def collect_source_files(docs_dir: str | Path) -> list[str]:
    """Markdown / text / PDF files under a directory, sorted."""
    root = Path(docs_dir)
    exts = {".md", ".txt", ".pdf"}
    return sorted(
        str(p) for p in root.rglob("*") if p.is_file() and p.suffix.lower() in exts
    )


def index_docs(settings: Settings, document_store, docs_dir: str | Path) -> int:
    """Run the indexing pipeline over a directory; return docs written."""
    sources = collect_source_files(docs_dir)
    if not sources:
        return 0
    by_ext: dict[str, list[str]] = {}
    for src in sources:
        by_ext.setdefault(Path(src).suffix.lower(), []).append(src)
    pipe = build_indexing_pipeline(settings, document_store, set(by_ext))
    inputs = {}
    for ext, files in by_ext.items():
        name, _ = _CONVERTERS[ext]
        inputs[name] = {"sources": files}
    result = pipe.run(inputs)
    return result["writer"]["documents_written"]
