"""Bounded LRU cache of decoded, down-scaled RGB images.

The same context example is retrieved by many targets (a handful of context items serves hundreds of
prompts), so decoding and resizing it once instead of once per prompt saves a lot of CPU. The entry bound
keeps memory flat (256 entries of at most ``max_pixels`` x 3 bytes: ~150 MB at 448x448). Entries are keyed by path AND
pixel budget, because target and context images of the same file can have different budgets. Images are read-only.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Union

from PIL import Image

from vlmsa.log import logger


def resize_to_max_pixels(img: Image.Image, max_pixels: int) -> Image.Image:
    """Down-scales ``img`` keeping the aspect ratio so that width*height <= ``max_pixels``."""
    width, height = img.size
    if width * height <= max_pixels:
        return img
    scale = math.sqrt(max_pixels / (width * height))
    # floor, not round: rounding can overshoot the budget (259x194 = 50246 px for 50176), and the budget is also the cap
    # given to the Qwen processor. Flooring both sides guarantees width*height <= max_pixels.
    size = (max(1, int(width * scale)), max(1, int(height * scale)))
    logger.debug(f"Resampling {width}x{height} -> {size[0]}x{size[1]}")
    return img.resize(size, Image.Resampling.BILINEAR)


class ImageCache:
    def __init__(self, max_pixels: int = 224 * 224, max_entries: int = 256):
        self.max_pixels = max_pixels
        self.max_entries = max_entries
        self._store: "OrderedDict[str, Image.Image]" = OrderedDict()
        self.hits = self.misses = 0

    def load(self, path: Union[str, Path], max_pixels: Optional[int] = None) -> Image.Image:
        """``max_pixels`` overrides the cache default for this image (None = default)."""
        px = max_pixels or self.max_pixels
        resolved = Path(str(path).replace("\\", "/")).resolve()
        key = f"{resolved}|{px}"
        if key in self._store:
            self._store.move_to_end(key)
            self.hits += 1
            return self._store[key]
        if not resolved.is_file():
            raise FileNotFoundError(f"Image not found: {resolved}")
        with Image.open(resolved) as raw:
            img = resize_to_max_pixels(raw.convert("RGB"), px)
        self.misses += 1
        self._store[key] = img
        if len(self._store) > self.max_entries:
            self._store.popitem(last=False)
        return img

    def load_many(self, paths: Iterable[Union[str, Path]], max_pixels: Optional[Sequence[Optional[int]]] = None) -> List[Image.Image]:
        """Missing files raise; unreadable ones are logged and skipped (the prompt then has fewer images).
        ``max_pixels``: optional pixel budget per path (same order; None entries = cache default)."""
        paths = list(paths)
        budgets = list(max_pixels) if max_pixels is not None else [None] * len(paths)
        if len(budgets) != len(paths):
            raise ValueError("max_pixels must have one entry per path")
        images = []
        for p, px in zip(paths, budgets):
            try:
                images.append(self.load(p, px))
            except FileNotFoundError:
                raise
            except Exception as err:  # corrupted / unsupported image
                logger.error(f"Failed to load image '{p}': {err}")
        return images

    def clear(self) -> None:
        self._store.clear()
