# How does hybrid retrieval work?

Hybrid retrieval combines two different ways of finding documents and
merges their rankings, so a document can win by meaning or by exact words.

Dense retrieval embeds the query and the documents into vectors (here with
the bge-m3 embedding model) and ranks by vector similarity. It understands
synonyms and paraphrases, but it can miss a document that uses the exact
technical term in an unusual way.

Sparse retrieval, usually BM25, ranks by exact term overlap. It is precise
on keywords, names and error codes, but it cannot tell that "lookup" and
"retrieval" mean almost the same thing here.

This app runs both branches and fuses them with reciprocal rank fusion
(RRF). RRF scores each document by the sum of `1 / (k + rank)` across the
branches, so a document ranked highly by either branch rises to the top,
and a document ranked highly by both wins clearly.

In demo mode there is no embedding model, so retrieval is BM25 only.
In local mode the dense branch uses a sentence-transformers model and the
two branches are fused by Haystack's `DocumentJoiner` with
`join_mode="reciprocal_rank_fusion"`. In full mode the dense and sparse
branches run inside Qdrant through `QdrantHybridRetriever`, which applies
RRF inside the database.

After retrieval, an optional reranker reads the query and each candidate
document together and reorders the top 50 down to the top 5. In full mode
the reranker is TEI serving bge-reranker-v2-m3. Reranking is the most
expensive step, so it only ever sees the small candidate set, never the
whole corpus.
