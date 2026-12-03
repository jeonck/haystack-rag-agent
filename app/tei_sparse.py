"""Custom Haystack components for TEI sparse embeddings (bge-m3 sparse head).

Why custom code exists here
----------------------------
Haystack 2.31 ships no component for TEI's native ``/embed_sparse``
endpoint: there is no ``tei-haystack`` package on PyPI and no TEI embedder
in ``haystack.components.embedders`` (verified against haystack-ai 2.31.1).
The dense side is covered by Haystack's own ``OpenAIDocumentEmbedder`` /
``OpenAITextEmbedder`` pointed at TEI's OpenAI-compatible ``/v1/embeddings``
endpoint. Only the sparse side needs these two small components.

They call TEI's ``POST {base_url}/embed_sparse`` with ``{"inputs": ...}``.
Per the TEI API, the response is a list of sparse embeddings, one per
input, each a list of ``{"index": int, "value": float}`` objects. The
parsing below also accepts a flat list (single input) and a dict wrapper,
so a TEI version that shapes the response differently fails loudly
instead of silently producing wrong vectors.

These components are NOT verified at runtime in this repo's CI-less
environment (no TEI server here). They are exercised only by construction
in the smoke test's pipeline-dump check, never by a live call. See README.
"""

from __future__ import annotations

import httpx
from haystack import Document, component
from haystack.dataclasses import SparseEmbedding


def _parse_sparse_response(payload, count: int) -> list[SparseEmbedding]:
    """Normalise TEI /embed_sparse output to one SparseEmbedding per input."""
    if isinstance(payload, dict):
        # Some TEI versions wrap results, e.g. {"data": [...]}.
        for key in ("data", "embeddings", "sparse_embeddings"):
            if key in payload:
                payload = payload[key]
                break
        else:
            raise ValueError(f"Unexpected /embed_sparse response object: {payload!r:.200}")

    if not isinstance(payload, list):
        raise ValueError(f"Unexpected /embed_sparse response type: {type(payload)}")

    # Single input may come back as a flat list of {"index","value"} pairs.
    if payload and isinstance(payload[0], dict) and "index" in payload[0]:
        payload = [payload]

    if len(payload) != count:
        raise ValueError(
            f"/embed_sparse returned {len(payload)} embeddings for {count} inputs"
        )

    out: list[SparseEmbedding] = []
    for item in payload:
        indices = [int(pair["index"]) for pair in item]
        values = [float(pair["value"]) for pair in item]
        out.append(SparseEmbedding(indices=indices, values=values))
    return out


@component
class TEISparseTextEmbedder:
    """Embed one query string into a TEI sparse embedding (bge-m3 sparse head)."""

    def __init__(self, base_url: str, timeout: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    @component.output_types(sparse_embedding=SparseEmbedding)
    def run(self, text: str) -> dict:
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(
                f"{self.base_url}/embed_sparse", json={"inputs": text}
            )
            resp.raise_for_status()
        (sparse,) = _parse_sparse_response(resp.json(), count=1)
        return {"sparse_embedding": sparse}


@component
class TEISparseDocumentEmbedder:
    """Attach TEI sparse embeddings to documents (dense embedding untouched).

    Chained after the dense document embedder in the indexing pipeline:
    splitter -> dense embedder -> this component -> writer.
    """

    def __init__(self, base_url: str, batch_size: int = 32, timeout: float = 60.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.batch_size = batch_size
        self.timeout = timeout

    @component.output_types(documents=list[Document])
    def run(self, documents: list[Document]) -> dict:
        if not documents:
            return {"documents": documents}
        texts = [doc.content or "" for doc in documents]
        sparse_list: list[SparseEmbedding] = []
        with httpx.Client(timeout=self.timeout) as client:
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start : start + self.batch_size]
                resp = client.post(
                    f"{self.base_url}/embed_sparse", json={"inputs": batch}
                )
                resp.raise_for_status()
                sparse_list.extend(_parse_sparse_response(resp.json(), count=len(batch)))
        for doc, sparse in zip(documents, sparse_list, strict=True):
            doc.sparse_embedding = sparse
        return {"documents": documents}
