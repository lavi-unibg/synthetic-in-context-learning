"""Image resolution settings of an experiment (one source of truth for providers, names and caches).

Resolution is expressed as a PIXEL BUDGET (``max_pixels``): images are down-scaled keeping the aspect ratio and never
up-scaled (``image_cache.resize_to_max_pixels``). Two budgets:

    max_pixels          the TARGET image (the one being asked about)                    -> its detail decides the answer
    context_max_pixels  the images shown in the in-context examples (``--image-in-context``) -> only a demonstration
                        (None = same as the target)

Why two: the examples multiply the image tokens (n_shots x tokens/image) while their fine detail matters little.
``per_model`` overrides both for a model whose processor does not follow the pixel count, e.g. Phi-3.5-vision, whose
HD transform up-scales to 336-px crops anyway, so a small budget only blurs the image at no token saving.

The config travels to the spawned worker processes in the ``VLMSA_IMAGE_CONFIG`` environment variable (inherited by
``spawn``), and its ``tag()`` goes into experiment, refined-pool and cache names: results obtained at different
resolutions can never be mixed or silently reused.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Tuple

ENV_VAR = "VLMSA_IMAGE_CONFIG"
_KEYS = ("max_pixels", "context_max_pixels")


def _pos_int(value: Any, what: str, allow_none: bool = False) -> Optional[int]:
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{what} is required")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or int(value) != value or int(value) < 28 * 28:
        raise ValueError(f"{what} must be an integer number of pixels >= {28 * 28}, got {value!r}")
    return int(value)


def _fmt(px: Optional[int]) -> str:
    if px is None:
        return "same"
    side = math.isqrt(px)
    return str(side) if side * side == px else f"{px}p"


@dataclass(frozen=True)
class ImageConfig:
    max_pixels: int = 448 * 448
    context_max_pixels: Optional[int] = 336 * 336     # LLaVA-1.6 costs the same tokens at 224^2 and 336^2: free detail
    per_model: Mapping[str, Mapping[str, Optional[int]]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _pos_int(self.max_pixels, "images.max_pixels")
        _pos_int(self.context_max_pixels, "images.context_max_pixels", allow_none=True)
        for model, ov in self.per_model.items():
            bad = set(ov) - set(_KEYS)
            if bad:
                raise ValueError(f"images.per_model['{model}']: unknown key(s) {sorted(bad)} (allowed: {list(_KEYS)})")
            for k, v in ov.items():
                _pos_int(v, f"images.per_model['{model}'].{k}", allow_none=(k == "context_max_pixels"))

    # ---------------------------------------------------------------- queries
    def for_model(self, model_name: str) -> Tuple[int, Optional[int]]:
        """(target budget, context budget) effective for ``model_name``."""
        ov = self.per_model.get(model_name, {})
        target = ov.get("max_pixels", self.max_pixels)
        ctx = ov["context_max_pixels"] if "context_max_pixels" in ov else (
            self.context_max_pixels if "max_pixels" not in ov else None)  # a model with its own target budget: same for context
        return int(target), (None if ctx is None else int(ctx))

    def canonical(self) -> Dict[str, Any]:
        return {"max_pixels": self.max_pixels, "context_max_pixels": self.context_max_pixels,
                "per_model": {m: dict(sorted(ov.items())) for m, ov in sorted(self.per_model.items())}}

    def tag(self) -> str:
        """Readable and collision-free: ``px448_ctx224`` (+ ``-<hash>`` when per-model overrides exist)."""
        base = f"px{_fmt(self.max_pixels)}_ctx{_fmt(self.context_max_pixels)}"
        if self.per_model:
            base += "-" + hashlib.sha1(json.dumps(self.canonical()["per_model"], sort_keys=True).encode()).hexdigest()[:6]
        return base

    # ---------------------------------------------------------------- (de)serialisation
    @classmethod
    def from_dict(cls, d: Optional[Mapping[str, Any]]) -> "ImageConfig":
        d = dict(d or {})
        unknown = set(d) - {"max_pixels", "context_max_pixels", "per_model"}
        if unknown:
            raise ValueError(f"images: unknown key(s) {sorted(unknown)}")
        kw = {k: d[k] for k in ("max_pixels", "context_max_pixels") if k in d}
        return cls(per_model=dict(d.get("per_model") or {}), **kw)

    def to_env(self) -> str:
        return json.dumps(self.canonical(), sort_keys=True)

    @classmethod
    def from_env(cls) -> "ImageConfig":
        raw = os.environ.get(ENV_VAR)
        return cls.from_dict(json.loads(raw)) if raw else cls()
