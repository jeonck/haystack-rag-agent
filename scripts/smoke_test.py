"""Smoke test: runs with NO API keys and NO model downloads.

What it proves
--------------
1. The indexing pipeline (converters -> cleaner -> splitter -> writer)
   indexes docs/ into an InMemoryDocumentStore.
2. The demo query pipeline (BM25 retrieval) returns relevant chunks for
   two questions.
3. The query pipeline serialises to YAML (pipeline.dumps()).
4. The full-mode query pipeline *constructs* (Qdrant store client is
   lazy, so no server is needed) — it is NOT run here.

Usage:
    python scripts/smoke_test.py [--docs docs]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import Settings
from app.pipelines import (
    build_query_pipeline,
    get_document_store,
    index_docs,
    run_retrieval,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", default="docs")
    args = parser.parse_args()

    settings = Settings(mode="demo")
    store = get_document_store(settings)

    # 1. Indexing
    written = index_docs(settings, store, args.docs)
    assert written > 0, "indexing wrote 0 chunks"
    print(f"[1/4] Indexed {written} chunks from {args.docs}.")
    sample = store.filter_documents()[0]
    print(f"      Sample chunk meta: {sample.meta}")

    # 2. Retrieval
    pipe = build_query_pipeline(settings, store)
    questions = [
        "How does hybrid retrieval work?",
        "What tools does the agent have?",
    ]
    for q in questions:
        docs = run_retrieval(pipe, q, settings)
        assert docs, f"no documents retrieved for {q!r}"
        print(f"[2/4] Q: {q}")
        for doc in docs[:3]:
            src = (doc.meta or {}).get("file_path", "?")
            score = f"{doc.score:.3f}" if doc.score is not None else "n/a"
            print(f"      - [{src}] score={score}: {doc.content[:100]!r}...")

    # 3. Serialisation
    dump = pipe.dumps()
    assert "InMemoryBM25Retriever" in dump, "dump missing the retriever"
    assert "DocumentCleaner" not in dump, "query pipeline should not contain the indexer"
    print("[3/4] Query pipeline dumps to YAML (first lines):")
    for line in dump.splitlines()[:12]:
        print(f"      {line}")

    # 4. Full-mode pipeline construction (no server needed, client is lazy).
    # In Haystack 3.x API keys resolve at warm-up, not construction, but the
    # dummy defaults are set here just as Settings.from_env does.
    import os

    os.environ.setdefault("TEI_API_KEY", "not-needed")
    os.environ.setdefault("LLM_API_KEY", "not-needed")
    full_settings = Settings(
        mode="full",
        qdrant_url="http://localhost:6333",
        tei_reranker_url="http://localhost:8081",
    )
    full_store = get_document_store(full_settings)
    full_pipe = build_query_pipeline(full_settings, full_store)
    full_dump = full_pipe.dumps()
    for needle in (
        "QdrantHybridRetriever",
        "HuggingFaceTEIRanker",
        "HuggingFaceTEISparseTextEmbedder",
        "OpenAITextEmbedder",
    ):
        assert needle in full_dump, f"full pipeline dump missing {needle}"
    print("[4/4] Full-mode query pipeline constructs OK "
          "(QdrantHybridRetriever + HuggingFaceTEIRanker + TEI embedders).")

    # 3.x deserialization is gated by a module allowlist. The full pipeline
    # now references only haystack / haystack_integrations modules (the
    # custom app.tei_sparse components are gone), so it must load back
    # without extra allowlisting.
    from haystack import Pipeline

    reloaded = Pipeline.loads(full_dump)
    assert "retriever" in reloaded.graph.nodes, "reloaded pipeline lost retriever"
    print("      Full-mode pipeline reloads from YAML (loads round-trip OK).")
    print("\nSmoke test PASSED. (LLM generation and live Qdrant/TEI/vLLM "
          "calls were NOT tested here.)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
