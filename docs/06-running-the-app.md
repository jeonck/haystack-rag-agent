# How do I run the app in full mode?

Full mode is the production shape: Qdrant for storage and hybrid
retrieval, TEI for embeddings and reranking, and vLLM for the chat model.
All three are external services, configured only through environment
variables — see `.env.example` for the full list.

1. Start Qdrant: `docker compose up -d`. This runs
   `qdrant/qdrant:v1.20.3` on `http://localhost:6333`.

2. Start TEI with the bge-m3 model for embeddings, and a second TEI
   instance (or the same one, if it serves both) with bge-reranker-v2-m3
   for reranking. Set `TEI_BASE_URL` to the embeddings endpoint's
   OpenAI-compatible base URL (ending in `/v1`) and `TEI_NATIVE_BASE_URL`
   to the same host without `/v1` (used for `/embed_sparse`).
   Set `TEI_RERANKER_URL` to the reranker's base URL; leave it empty to
   skip reranking.

3. Start vLLM with the Qwen3-32B model behind an OpenAI-compatible
   server, and set `LLM_BASE_URL` to its base URL (ending in `/v1`) and
   `LLM_MODEL` to `Qwen/Qwen3-32B`.

4. Index the documents: `QDRANT_URL=http://localhost:6333 python -m app.cli index docs/`

5. Serve the app: `python -m app.cli serve` and open
   `http://localhost:8000`. The chat UI offers both the RAG endpoint
   (`/api/query`) and the agent endpoint (`/api/agent`).

Demo mode needs none of this: `pip install -r requirements.txt` and
`python -m app.cli serve` is enough. The sample corpus is indexed on
startup and the UI answers from retrieved passages. Set `LLM_BASE_URL`
in demo mode and the same UI will generate cited answers instead of
returning passages.

Local mode sits in between: install `requirements-local.txt`, set
`LOCAL_EMBEDDING_MODEL` to a sentence-transformers model, and retrieval
becomes dense + BM25 fused with reciprocal rank fusion. It downloads a
model on first use and needs enough RAM/CPU for it.
