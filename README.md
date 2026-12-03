# Haystack RAG + Agent — example app

A small, readable example of **Haystack 2.x** doing hybrid RAG plus a thin
agent: an indexing pipeline, a hybrid retrieval pipeline with reranking, a
citation-mandatory answer step, and an agent with two tools. It runs in
three modes from one codebase, all configured by environment variables.

- **Demo mode (default)** — `InMemoryDocumentStore` + BM25. No services,
  no API keys, no model downloads. The chat UI answers from retrieved
  passages out of the box.
- **Local mode** — in-memory store + a sentence-transformers embedding
  model + BM25, fused with `DocumentJoiner` (reciprocal rank fusion).
- **Full mode** — Qdrant + TEI embeddings (dense bge-m3 + sparse bge-m3)
  + `QdrantHybridRetriever` (RRF inside Qdrant) + TEI reranker
  (bge-reranker-v2-m3, top 50 → top 5) + vLLM chat model (Qwen3-32B).

## Layout

```
app/
  config.py       all settings from env vars (nothing hardcoded)
  pipelines.py    indexing / retrieval / query pipelines
  tei_sparse.py   custom TEI /embed_sparse components (see below)
  agent.py        thin Agent: search_documents + calculator tools
  api.py          FastAPI app + static chat UI
  cli.py          python -m app.cli index | ask | serve
static/index.html minimal chat UI
docs/             sample corpus (6 short Markdown files about this app)
scripts/
  smoke_test.py   no keys, no downloads: index -> retrieve -> dump YAML
  eval.py         golden-set retrieval recall@5 + citation check
docker-compose.yml  Qdrant v1.20.3
```

## Quick start (demo mode)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m app.cli serve        # open http://localhost:8000
# or: python -m app.cli ask "How does hybrid retrieval work?"
```

## Full mode

```bash
docker compose up -d                       # Qdrant on :6333
# Start TEI (bge-m3 embeddings + bge-reranker-v2-m3) and vLLM (Qwen3-32B)
# on your GPU machine, then:
cp .env.example .env                       # fill in your URLs
python -m app.cli index docs/
python -m app.cli serve
```

Environment variables (see `.env.example` for the full list):
`QDRANT_URL`, `QDRANT_COLLECTION`, `TEI_BASE_URL` (OpenAI-compatible,
ends in `/v1`), `TEI_NATIVE_BASE_URL` (same host, no `/v1`, for
`/embed_sparse`), `TEI_RERANKER_URL` (base URL; the app appends `/rerank`),
`LLM_BASE_URL`, `LLM_MODEL`, `LOCAL_EMBEDDING_MODEL` (local mode),
`TOP_K_RETRIEVAL` (50), `TOP_K_RERANKED` (5), `SPLIT_LENGTH` (800),
`SPLIT_OVERLAP` (120).

## Eval

```bash
python scripts/smoke_test.py   # no keys, no downloads
python scripts/eval.py         # 8 golden Q&A: recall@5 + citation rate
```

## What was actually verified here (2026-12-03)

On a CPU-only VM with no API keys and no GPU, using haystack-ai **2.31.1**
(latest 2.x on PyPI) and qdrant-haystack **13.1.1**:

- Every component import path in `app/` was checked against the installed
  packages (converters, cleaner, splitter, embedders, retrievers, joiner,
  ranker, prompt builder, chat generator, writer, Agent, Tool).
- `scripts/smoke_test.py` passes: indexing writes chunks, BM25 retrieval
  returns relevant passages for two questions, the query pipeline dumps
  to YAML, and the full-mode pipeline constructs (Qdrant client is lazy).
- `scripts/eval.py` runs in demo mode (retrieval recall@5 + citation).

## What was NOT verified here

- **No end-to-end LLM answer was tested.** There is no LLM endpoint on
  this VM, so the generator path (`OpenAIChatGenerator` → vLLM) and the
  agent loop were constructed but never executed.
- **No live Qdrant / TEI / vLLM call was made.** There is no Docker or GPU
  here. Full mode needs those services; run the smoke test there first.
- **The TEI sparse embedders** (`app/tei_sparse.py`) call TEI's native
  `/embed_sparse` endpoint, which could not be exercised without a TEI
  server. The response parsing accepts the documented TEI shape and fails
  loudly on anything else.
- **Local mode** needs PyTorch + a model download (`requirements-local.txt`).
  The torch wheel download repeatedly failed on this VM's network, so the
  sentence-transformers path is import-checked only.

## Two things that do not exist in Haystack 2.31.1

Found while verifying imports — recorded here so nobody re-adds them:

- `TransformersRanker` was removed from `haystack.components.rankers`.
  Use `HuggingFaceTEIRanker` (TEI reranking) or
  `TransformersSimilarityRanker` (local cross-encoder).
- `QdrantBM25Retriever` does not exist in qdrant-haystack 13.1.1.
  Hybrid retrieval with Qdrant is `QdrantHybridRetriever`, which needs a
  dense embedding **and** a sparse embedding per query — the reason
  `app/tei_sparse.py` exists. There is also no `tei-haystack` package on
  PyPI and no TEI embedder in Haystack core.

## Chunking note

The modular-RAG design values are 800 tokens / 120 overlap. Haystack's
`DocumentSplitter` counts **words**, not tokens, so `SPLIT_LENGTH=800`
means 800 words with `respect_sentence_boundary=True` — an approximation
of the design value, stated honestly rather than silently relabelled.

## 빠른 시작 (Korean)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m app.cli serve   # http://localhost:8000 접속
```

기본값은 **데모 모드**입니다. 외부 서비스, API 키, 모델 다운로드 없이
바로 동작하고, `docs/` 샘플 문서에서 발췌문을 찾아 답합니다.
LLM을 연결하려면 `LLM_BASE_URL`을 OpenAI 호환 서버(vLLM 등)로 설정하세요.
전체 구성(Qdrant + TEI + vLLM)은 위 Full mode와 `.env.example`을 보세요.
이 VM에서는 LLM 생성, Qdrant/TEI/vLLM 실연결, 로컬 임베딩 모델은
검증하지 못했습니다. 자세한 검증 범위는 위 "What was actually verified"
절을 보세요.
