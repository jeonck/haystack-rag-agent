# Document stores: InMemory vs Qdrant

A document store holds the indexed chunks and answers retrieval queries.
This app uses two of them, chosen by mode.

`InMemoryDocumentStore` keeps everything in the process memory. It is
instant to start and needs no service, which is why demo mode and local
mode use it. It supports BM25 retrieval and embedding retrieval, and it
disappears when the process stops — restarting the app means re-indexing
the sample corpus, which takes about a second for the six files in
`docs/`.

`QdrantDocumentStore` talks to a Qdrant server over HTTP. Full mode uses
it with a collection named by `QDRANT_COLLECTION` (default
`haystack-docs`), 1024-dimensional dense vectors (bge-m3), cosine
similarity, and sparse vectors enabled for hybrid retrieval. Qdrant
persists the index, so indexing once is enough until the documents
change, and it scales far beyond what fits in one process's memory.

The store is the only part of the app that differs between modes in a
structural way: the indexing pipeline, the retrieval pipeline and the
answer prompt are the same shapes, and the code picks the store in
`get_document_store` in `app/pipelines.py`.

Run Qdrant locally with the provided `docker-compose.yml`
(`docker compose up -d`), which starts `qdrant/qdrant:v1.20.3` on ports
6333 (HTTP) and 6334 (gRPC) with a persistent volume.
