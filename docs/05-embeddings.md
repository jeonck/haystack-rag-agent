# Embeddings: TEI, OpenAI-compatible endpoints, and local models

Embeddings turn text into vectors so retrieval can rank by meaning. This
app supports three ways of producing them, one per mode.

In full mode the embedding model is bge-m3 served by Text Embeddings
Inference (TEI). The dense vectors come from TEI's OpenAI-compatible
endpoint: Haystack's `OpenAIDocumentEmbedder` and `OpenAITextEmbedder`
are pointed at `TEI_BASE_URL` (for example `http://localhost:8080/v1`)
with model `BAAI/bge-m3` and 1024 dimensions. The sparse vectors come
from TEI's native `/embed_sparse` endpoint, through the official
`HuggingFaceTEISparseDocumentEmbedder` and `HuggingFaceTEISparseTextEmbedder`
from the `huggingface-api-haystack` package. (Before the Haystack 3.x
upgrade these were small custom components in `app/tei_sparse.py`, because
Haystack 2.31 shipped no component for that endpoint; the official
embedders made the custom code unnecessary. Both dense and sparse vectors
are stored in Qdrant for hybrid retrieval.

In local mode the embeddings come from a sentence-transformers model
running in-process (set `LOCAL_EMBEDDING_MODEL`, for example
`sentence-transformers/all-MiniLM-L6-v2`). This needs PyTorch and a
model download, so it is opt-in and lives in `requirements-local.txt`
rather than the main requirements.

In demo mode there are no embeddings at all: retrieval is BM25 only.
That is a deliberate trade-off. BM25 over six short documents answers
the sample questions well, and demo mode's promise is that it runs with
no model downloads, no API keys and no external service.

The reranker is a separate concern from the embedder: in full mode
`HuggingFaceTEIRanker` calls TEI's `/rerank` endpoint (bge-reranker-v2-m3)
to reorder the top 50 retrieved chunks down to the top 5 before the
language model sees them.
