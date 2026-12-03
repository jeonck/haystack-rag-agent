"""Golden-set evaluation over the sample corpus (demo mode).

Metrics
-------
- retrieval recall@5: the gold document is among the top-5 retrieved
  chunks (matched on the source file name in the chunk metadata).
- citation: the answer (or, without an LLM, the returned passages)
  contains a ``[source: ...]`` marker naming the gold file.

LLM-based faithfulness scoring is intentionally out of scope: when an LLM
endpoint is configured the eval additionally checks that the generated
answer names its source file, and reports it as a weak citation proxy.
It does not claim a faithfulness score.

Usage:
    python scripts/eval.py [--docs docs] [--top-k 5]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import Settings
from app.pipelines import (
    build_query_pipeline,
    format_passages,
    get_document_store,
    index_docs,
    run_query,
)

GOLDEN = [
    {
        "question": "What is a Haystack pipeline?",
        "gold_source": "01-haystack-pipelines.md",
        "snippet": "directed graph of components",
    },
    {
        "question": "How does hybrid retrieval work?",
        "gold_source": "02-hybrid-retrieval.md",
        "snippet": "reciprocal rank fusion",
    },
    {
        "question": "What tools does the agent have?",
        "gold_source": "03-agent-tools.md",
        "snippet": "search_documents",
    },
    {
        "question": "What is the difference between InMemory and Qdrant stores?",
        "gold_source": "04-document-stores.md",
        "snippet": "InMemoryDocumentStore",
    },
    {
        "question": "How do embeddings work in full mode?",
        "gold_source": "05-embeddings.md",
        "snippet": "bge-m3",
    },
    {
        "question": "How do I run the app in full mode?",
        "gold_source": "06-running-the-app.md",
        "snippet": "docker compose up",
    },
    {
        "question": "What does the reranker do?",
        "gold_source": "02-hybrid-retrieval.md",
        "snippet": "top 50",
    },
    {
        "question": "Why is there no LLM in demo mode?",
        "gold_source": "05-embeddings.md",
        "snippet": "no model downloads",
    },
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", default="docs")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    settings = Settings(mode="demo")
    store = get_document_store(settings)
    written = index_docs(settings, store, args.docs)
    print(f"Indexed {written} chunks from {args.docs} (demo mode).")
    pipe = build_query_pipeline(settings, store)
    generated = settings.llm_configured
    print(f"LLM configured: {generated} (answers are "
          f"{'generated' if generated else 'retrieved passages only'}).")

    recall_hits = 0
    citation_hits = 0
    for item in GOLDEN:
        result = run_query(pipe, item["question"], settings)
        docs = []
        for key in ("reranker", "joiner", "retriever"):
            if key in result:
                docs = result[key]["documents"]
                break
        top_sources = [(d.meta or {}).get("file_path", "?") for d in docs[: args.top_k]]
        recalled = item["gold_source"] in top_sources
        recall_hits += recalled

        if "generator" in result:
            answer = result["generator"]["replies"][0].text or ""
        else:
            answer = format_passages(docs)
        cited = f"[source: {item['gold_source']}]" in answer
        citation_hits += cited

        mark = "PASS" if recalled and cited else "FAIL"
        print(
            f"[{mark}] recall@5={'yes' if recalled else 'NO'} "
            f"cite={'yes' if cited else 'NO'} "
            f"| {item['question']} -> top sources: {top_sources}"
        )

    n = len(GOLDEN)
    print(f"\nRetrieval recall@{args.top_k}: {recall_hits}/{n} = {recall_hits / n:.2f}")
    print(f"Citation rate:             {citation_hits}/{n} = {citation_hits / n:.2f}")
    return 0 if recall_hits == n and citation_hits == n else 1


if __name__ == "__main__":
    raise SystemExit(main())
