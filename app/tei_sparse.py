"""Backwards-compatibility shim (Haystack 3.x upgrade).

The custom TEI ``/embed_sparse`` components that used to live here were
deleted in the Haystack 3.5 upgrade: ``huggingface-api-haystack`` 3.x
ships the official ``HuggingFaceTEISparseTextEmbedder`` and
``HuggingFaceTEISparseDocumentEmbedder`` (same TEI ``/embed_sparse``
endpoint, same output sockets). ``app.pipelines`` imports the official
components directly; this module only re-exports them under the old
names so older imports keep working.

The file itself remains because the GitHub snapshot-push flow used for
this repo cannot delete files — the custom implementation is gone, only
these re-exports are left.
"""

from __future__ import annotations

from haystack_integrations.components.embedders.huggingface_api import (
    HuggingFaceTEISparseDocumentEmbedder as TEISparseDocumentEmbedder,
    HuggingFaceTEISparseTextEmbedder as TEISparseTextEmbedder,
)

__all__ = ["TEISparseTextEmbedder", "TEISparseDocumentEmbedder"]
