# Haystack RAG + Agent — example app

A small, readable example of **Haystack 3.x** doing hybrid RAG plus a thin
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
  tei_sparse.py   re-export shim for the official TEI sparse embedders
                  (custom implementation removed in the 3.x upgrade)
  agent.py        thin Agent: search_documents + calculator tools
  api.py          FastAPI app + static chat UI
  cli.py          python -m app.cli index | ask | serve
static/index.html minimal chat UI
docs/             sample corpus (6 short Markdown files about this app)
scripts/
  smoke_test.py   no keys, no downloads: index -> retrieve -> dump/load YAML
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

On a CPU-only VM with no API keys and no GPU, using haystack-ai **3.5.0**
(latest 3.x on PyPI), qdrant-haystack **14.0.0** and
huggingface-api-haystack **3.1.2**:

- Every component import path in `app/` was checked against the installed
  packages (converters, cleaner, splitter, embedders, retrievers, joiner,
  ranker, prompt builder, chat generator, writer, Agent, Tool).
- `scripts/smoke_test.py` passes: indexing writes chunks, BM25 retrieval
  returns relevant passages for two questions, the query pipeline dumps
  to YAML **and loads back** (`Pipeline.loads` round-trip), and the
  full-mode pipeline constructs (Qdrant client is lazy).
- `scripts/eval.py` runs in demo mode (retrieval recall@5 + citation).

## What changed in the 3.x upgrade (2.31.1 -> 3.5.0)

Haystack 3.x is an evolution of 2.x, not a rewrite, but several components
moved out of core. Each change below was verified against the installed
3.5.0 packages (see the [migration guide](https://docs.haystack.deepset.ai/docs/migration)):

- **`HuggingFaceTEIRanker` moved** from `haystack.components.rankers` to
  the `huggingface-api-haystack` package
  (`haystack_integrations.components.rankers.huggingface_api`). Added to
  `requirements.txt`.
- **TEI sparse embedders are now official.** `huggingface-api-haystack`
  3.x ships `HuggingFaceTEISparseTextEmbedder` /
  `HuggingFaceTEISparseDocumentEmbedder` (same TEI `/embed_sparse`
  endpoint, same output sockets). The custom `app/tei_sparse.py`
  implementation was deleted; the file is now only a re-export shim.
- **SentenceTransformers embedders moved** to `sentence-transformers-haystack`
  (`haystack_integrations.components.embedders.sentence_transformers`) and
  are imported lazily inside the local-mode branches, so demo/full mode
  never need torch. Added to `requirements-local.txt`.
- **`Agent` unchanged for this app**: `max_agent_steps` and the init-time
  `system_prompt` still exist in 3.x. (Runtime `system_prompt`/`user_prompt`
  args and the old `tool_invoker_kwargs` are gone, but this app never used
  them.)
- **Prompt builders now require template variables by default.** The
  citation prompt uses `{{ documents }}` and `{{ query }}` and both are
  always supplied at run time, so no change was needed.
- **Deserialization is allowlisted in 3.x.** Pipelines here reference only
  `haystack` / `haystack_integrations` modules, so `Pipeline.loads`
  works with no extra allowlisting (verified by the smoke test).
- **`Document.id` changed for documents with non-empty `meta`.** If you
  upgrade a Qdrant collection that was indexed with Haystack 2.x,
  **re-ingest it** — the old chunk IDs will not match the new ones.
- `TransformersRanker` is still gone (removed in 2.x); `QdrantBM25Retriever`
  still does not exist in qdrant-haystack 14.0.0 — hybrid retrieval with
  Qdrant is `QdrantHybridRetriever`.

## What was NOT verified here

- **No end-to-end LLM answer was tested.** There is no LLM endpoint on
  this VM, so the generator path (`OpenAIChatGenerator` → vLLM) and the
  agent loop were constructed but never executed.
- **No live Qdrant / TEI / vLLM call was made.** There is no Docker or GPU
  here. Full mode needs those services; run the smoke test there first.
- **The TEI sparse embedders** (now the official
  `HuggingFaceTEISparse*Embedder` from `huggingface-api-haystack`) call
  TEI's native `/embed_sparse` endpoint, which could not be exercised
  without a TEI server. They are constructed (not run) in the smoke test.
- **Local mode** needs PyTorch + a model download (`requirements-local.txt`).
  The torch download on this VM was progressing but too slow (killed after
  ~10 minutes); the `sentence-transformers-haystack` module path and class
  names were verified against the installed integration package instead,
  and the local-mode imports are lazy, so a full local-mode run still
  needs torch + a model download on the target machine.

## Chunking note

The modular-RAG design values are 800 tokens / 120 overlap. Haystack's
`DocumentSplitter` counts **words**, not tokens, so `SPLIT_LENGTH=800`
means 800 words with `respect_sentence_boundary=False` (the `True` setting
would need an nltk punkt download at runtime) — an approximation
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
