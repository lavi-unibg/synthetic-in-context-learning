"""Runtime similarity of an evaluation task against the rows of one context pool (cosine, via the embedding cache)."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np

from vlmsa.retrieval.embeddings import EmbeddingConfig, EmbeddingStore, TEXT, IMAGE, item_key

RETRIEVAL_MODES = ("random", "tags", "text", "image")
EMBEDDING_MODES = {"text": TEXT, "image": IMAGE}


class RetrievalIndex:
    """``scores(target)`` -> float32 array aligned with the pool rows (``item["_row"]``); higher = more similar.

    Built once per experiment (matrix of the pool), then one matrix-vector product per target.
    """

    def __init__(self, mode: str, pool: Sequence[Dict[str, Any]], cfg: EmbeddingConfig):
        if mode not in EMBEDDING_MODES:
            raise ValueError(f"RetrievalIndex needs an embedding mode {sorted(EMBEDDING_MODES)}, got '{mode}'")
        self.mode, self.kind = mode, EMBEDDING_MODES[mode]
        self.store = EmbeddingStore(cfg.directory, self.kind, cfg.model_for(self.kind))
        self.pool_matrix = self.store.matrix([item_key(self.kind, it) for it in pool])  # EmbeddingMissing if absent

    def scores(self, target: Dict[str, Any]) -> np.ndarray:
        q = self.store.matrix([item_key(self.kind, target)])[0]
        return self.pool_matrix @ q
