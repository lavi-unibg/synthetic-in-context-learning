"""Question-text and image embeddings for similarity-based retrieval (the alternative to tag Jaccard).

The embeddings do NOT depend on the generative model, on the split or on the experiment, so they are computed once
(setup stage) into a content-addressed cache and only read afterwards:

    <directory>/text__<model>.npz    keys: sha1 of the (whitespace-normalised) question text   vecs: float16 [n, d]
    <directory>/image__<model>.npz   keys: sha1 of "<image path>|<file size>"                   vecs: float16 [n, d]

Being keyed by *content*, the same cache serves the raw tasks, the aligned (restyled) contexts and the refined pools:
whatever file a pool comes from, its questions/images are found if they were embedded once. Vectors are L2-normalised,
so the cosine similarity is a dot product.

Only the setup writes here (parallel runs would race on the same file): elsewhere a missing key is an error that
points at ``--only-setup``.
"""

from __future__ import annotations

import gc
import hashlib
import multiprocessing as mp
import os
import re
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from vlmsa.json_streamer import JSONStreamWriter
from vlmsa.log import logger
from vlmsa.inference.providers import get_local_snapshot

TEXT, IMAGE = "text", "image"
KINDS = (TEXT, IMAGE)


class EmbeddingMissing(RuntimeError):
    """Embeddings needed by a job are not in the cache (and this job may not build them)."""


@dataclass(frozen=True)
class EmbeddingConfig:
    directory: str = "data/samples/embeddings"
    text_model: str = "BAAI/bge-base-en-v1.5"
    image_model: str = "google/siglip-base-patch16-224"
    batch_size: int = 64

    @classmethod
    def from_dict(cls, d: Optional[Mapping[str, Any]]) -> "EmbeddingConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (d or {}).items() if k in known})

    def model_for(self, kind: str) -> str:
        return self.text_model if kind == TEXT else self.image_model


# ----------------------------------------------------------------------------- keys
def text_key(text: str) -> str:
    return "t:" + hashlib.sha1(" ".join(str(text).split()).encode("utf-8")).hexdigest()[:20]


def image_key(path: str | Path) -> str:
    p = Path(path)
    size = p.stat().st_size if p.is_file() else -1
    return "i:" + hashlib.sha1(f"{p.as_posix()}|{size}".encode("utf-8")).hexdigest()[:20]


def item_key(kind: str, item: Mapping[str, Any]) -> str:
    if kind == TEXT:
        return text_key(item.get("question") or "")
    path = item.get("image_path")
    if not path:
        raise EmbeddingMissing(f"task '{item.get('task_id')}' has no image_path: image retrieval is impossible for it")
    return image_key(path)


# ----------------------------------------------------------------------------- cache
class EmbeddingStore:
    """In-memory view of one ``<kind>__<model>.npz`` cache file."""

    def __init__(self, directory: str | Path, kind: str, model_name: str):
        self.kind, self.model_name = kind, model_name
        slug = re.sub(r"[^A-Za-z0-9._-]+", "_", model_name)
        self.path = Path(directory) / f"{kind}__{slug}.npz"
        self._index: Dict[str, int] = {}
        self._vecs: np.ndarray = np.zeros((0, 0), dtype=np.float16)
        if self.path.exists():
            with np.load(self.path, allow_pickle=False) as z:
                keys, self._vecs = z["keys"].tolist(), z["vecs"]
            self._index = {k: i for i, k in enumerate(keys)}

    def __len__(self) -> int:
        return len(self._index)

    def missing(self, keys: Iterable[str]) -> List[str]:
        return sorted({k for k in keys if k not in self._index})

    def add(self, keys: Sequence[str], vecs: np.ndarray) -> None:
        keys = list(keys)
        if not keys:
            return
        vecs = np.asarray(vecs, dtype=np.float16)
        if self._vecs.size and self._vecs.shape[1] != vecs.shape[1]:
            raise ValueError(f"{self.path.name}: dimension {vecs.shape[1]} != cached {self._vecs.shape[1]}")
        base, seen, fresh = len(self._index), set(self._index), []
        for i, k in enumerate(keys):  # first occurrence wins: rows and index must stay one-to-one
            if k not in seen:
                seen.add(k)
                fresh.append((i, k))
        if not fresh:
            return
        new_rows = vecs[[i for i, _ in fresh]]
        self._vecs = new_rows if not self._vecs.size else np.concatenate([self._vecs, new_rows])
        for j, (_, k) in enumerate(fresh):
            self._index[k] = base + j

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp.npz")
        keys = np.array(sorted(self._index, key=self._index.get), dtype=str)
        np.savez(tmp, keys=keys, vecs=self._vecs)
        os.replace(tmp, self.path)

    def matrix(self, keys: Sequence[str]) -> np.ndarray:
        """float32 [len(keys), d] (rows in the order of ``keys``); raises ``EmbeddingMissing`` if any is absent."""
        gone = self.missing(keys)
        if gone:
            raise EmbeddingMissing(
                f"{len(gone)} {self.kind} embedding(s) missing from {self.path}. "
                f"Run `python src/inference_pipeline.py --only-setup` (it builds every embedding)."
            )
        return self._vecs[[self._index[k] for k in keys]].astype(np.float32)


# ----------------------------------------------------------------------------- embedders (transformers, offline)
def _pick_device(device: Optional[str]) -> str:
    import torch
    return device or ("cuda" if torch.cuda.is_available() else "cpu")


def _l2(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)


class TextEmbedder:
    """Sentence embedder on plain ``transformers`` (no sentence-transformers dependency).

    Pooling: CLS for the BGE family, attention-masked mean otherwise (MiniLM, GTE, ...); ``pooling`` overrides.
    """

    def __init__(self, model_name: str, device: Optional[str] = None, max_length: int = 128, pooling: str = "auto"):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        self.device = _pick_device(device)
        self.max_length = max_length
        self.pooling = ("cls" if "bge" in model_name.lower() else "mean") if pooling == "auto" else pooling
        model_name = get_local_snapshot(model_name)  # if the model is in the local cache, use it (no download)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()
        if self.device == "cuda":
            self.model.half()
        logger.info(f"TextEmbedder '{model_name}' on {self.device} (pooling={self.pooling})")

    def embed(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        torch, out = self._torch, []
        for i in range(0, len(texts), batch_size):
            enc = self.tokenizer(list(texts[i:i + batch_size]), padding=True, truncation=True,
                                 max_length=self.max_length, return_tensors="pt").to(self.device)
            with torch.no_grad():
                h = self.model(**enc).last_hidden_state
            if self.pooling == "cls":
                v = h[:, 0]
            else:
                m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
                v = (h * m).sum(1) / m.sum(1).clamp(min=1)
            out.append(v.float().cpu().numpy())
        return _l2(np.concatenate(out)) if out else np.zeros((0, 0), dtype=np.float32)

    def close(self) -> None:
        self.model = self.tokenizer = None


class ImageEmbedder:
    """Image-tower embedder: CLIP/SigLIP (``get_image_features``) or any vision backbone with a pooled output (DINOv2)."""

    def __init__(self, model_name: str, device: Optional[str] = None):
        import torch
        from transformers import AutoImageProcessor, AutoModel

        self._torch = torch
        self.device = _pick_device(device)
        model_name = get_local_snapshot(model_name)  # if the model is in the local cache, use it (no download)
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        try:  # safetensors first (no torch.load), default weights otherwise
            model = AutoModel.from_pretrained(model_name, use_safetensors=True)
        except Exception as err:
            logger.warning(f"Loading '{model_name}' with use_safetensors=True failed ({err}); using default weights.")
            model = AutoModel.from_pretrained(model_name)
        self.model = model.to(self.device).eval()
        if self.device == "cuda":
            self.model.half()
        logger.info(f"ImageEmbedder '{model_name}' on {self.device}")

    def embed(self, paths: Sequence[str], batch_size: int = 64) -> np.ndarray:
        from PIL import Image

        torch, out = self._torch, []
        dtype = next(self.model.parameters()).dtype
        for i in range(0, len(paths), batch_size):
            images = []
            for p in paths[i:i + batch_size]:
                with Image.open(p) as im:  # a missing/corrupted image must stop the setup, not become a zero vector
                    images.append(im.convert("RGB"))
            pix = self.processor(images=images, return_tensors="pt")["pixel_values"].to(self.device, dtype)
            with torch.no_grad():
                if hasattr(self.model, "get_image_features"):
                    v = self.model.get_image_features(pixel_values=pix)
                else:
                    o = self.model(pixel_values=pix)
                    v = o.pooler_output if getattr(o, "pooler_output", None) is not None else o.last_hidden_state[:, 0]
            out.append(v.float().cpu().numpy())
        return _l2(np.concatenate(out)) if out else np.zeros((0, 0), dtype=np.float32)

    def close(self) -> None:
        self.model = self.processor = None


def build_embedder(kind: str, model_name: str):
    return TextEmbedder(model_name) if kind == TEXT else ImageEmbedder(model_name)


# ----------------------------------------------------------------------------- setup: coverage + build
def collect_items(files: Iterable[str | Path]) -> Tuple[Dict[str, str], Dict[str, str]]:
    """{key: text} and {key: image path} for every task of ``files`` (task files, aligned contexts, ...)."""
    texts: Dict[str, str] = {}
    images: Dict[str, str] = {}
    for f in files:
        for item in JSONStreamWriter.iter_json_items(f):
            q = item.get("question")
            if q:
                texts.setdefault(text_key(q), " ".join(str(q).split()))
            p = item.get("image_path")
            if p:
                images.setdefault(image_key(p), str(p))
    return texts, images


def _embed_worker(directory: str, kind: str, model_name: str, items: List[Tuple[str, str]], batch_size: int) -> None:
    """Runs in a spawned process: the GPU memory of the embedder is fully released on exit."""
    store = EmbeddingStore(directory, kind, model_name)
    embedder = build_embedder(kind, model_name)
    try:
        for start in range(0, len(items), batch_size * 16):
            chunk = items[start:start + batch_size * 16]
            store.add([k for k, _ in chunk], embedder.embed([v for _, v in chunk], batch_size=batch_size))
            store.save()  # incremental: an interrupted setup resumes without recomputing
            logger.info(f"[EMB {kind}] {min(start + len(chunk), len(items))}/{len(items)}")
    finally:
        embedder.close()
        del embedder
        gc.collect()


def ensure_embeddings(files: Sequence[str | Path], cfg: EmbeddingConfig, allow_build: bool,
                      kinds: Sequence[str] = KINDS) -> None:
    """Every question/image of ``files`` must be in the cache; builds the missing ones only if ``allow_build``."""
    texts, images = collect_items(files)
    for kind, payload in ((TEXT, texts), (IMAGE, images)):
        if kind not in kinds:
            continue
        model = cfg.model_for(kind)
        store = EmbeddingStore(cfg.directory, kind, model)
        gone = store.missing(payload)
        if not gone:
            logger.info(f"[EMB {kind} CACHE HIT] {len(payload)} item(s) | {model}")
            continue
        if not allow_build:
            raise EmbeddingMissing(f"{len(gone)}/{len(payload)} {kind} embedding(s) missing ({model}). "
                                   f"Run `--only-setup` first (or pass --build-missing).")
        logger.info(f"[EMB {kind}] embedding {len(gone)} new item(s) with '{model}'...")
        proc = mp.get_context("spawn").Process(
            target=_embed_worker, args=(cfg.directory, kind, model, [(k, payload[k]) for k in gone], cfg.batch_size))
        proc.start()
        proc.join()
        if proc.exitcode != 0:
            raise RuntimeError(f"embedding subprocess ({kind}, {model}) failed with exit code {proc.exitcode}")
