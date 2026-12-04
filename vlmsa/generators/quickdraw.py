import json
import os
from typing import Any, Dict, List, Optional, Tuple, Union
from PIL import Image, ImageDraw
import requests
from dotenv import find_dotenv, load_dotenv

from vlmsa.generators.base import BaseAssetGenerator
from vlmsa.log import logger


class QuickDrawGenerator(BaseAssetGenerator):
    """Downloads sketches from Google QuickDraw and renders them as transparent RGBA images.

    Drawings are streamed from ``QUICKDRAW_BASE_URL`` in batches and cached in memory per category.
    """

    def __init__(self, default_size: Tuple[int, int] = (128, 128)):
        self.default_size = default_size
        load_dotenv(find_dotenv(), override=True)
        self.base_url = os.getenv(
            "QUICKDRAW_BASE_URL",
            "https://storage.googleapis.com/quickdraw_dataset/full/simplified/{}.ndjson",
        )
        self.categories_url = os.getenv(
            "QUICKDRAW_CATEGORIES_URL",
            "https://raw.githubusercontent.com/googlecreativelab/quickdraw-dataset/master/categories.txt",
        )
        self._categories_cache: Optional[List[str]] = None
        self._drawing_cache: Dict[str, List[Dict[str, Any]]] = {}
        self.session = requests.Session()

    def close(self):
        """Closes the HTTP session to release network resources."""
        if hasattr(self, "session") and self.session:
            self.session.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def get_available_objects(self, force_refresh: bool = False) -> List[str]:
        """Returns the official list of QuickDraw categories (cached after the first call)."""
        if self._categories_cache is not None and not force_refresh:
            return self._categories_cache

        logger.info(f"Fetching QuickDraw categories from: {self.categories_url}")
        try:
            response = self.session.get(self.categories_url, timeout=10)
            if response.status_code == 200:
                categories = [
                    line.strip()
                    for line in response.text.splitlines()
                    if line.strip()
                ]
                self._categories_cache = sorted(categories)
                return self._categories_cache
                
            logger.error(
                f"Failed to fetch category list. HTTP Status: {response.status_code}"
            )
            return []
        except requests.exceptions.RequestException as e:
            logger.exception(f"Network error fetching QuickDraw categories: {e}")
            return []

    def get_asset(
    self,
    object_id: str,
    size: Tuple[int, int] = (128, 128),
    stroke_color: Union[str, Tuple[int, ...]] = (0, 0, 0, 255),
    stroke_width: int = 4,
    batch_size: int = 100,
    **kwargs,
    ) -> Dict[str, Any]:
        """Returns one recognized drawing of ``object_id`` rendered as a transparent RGBA image.

        ``fill_color``, when given, is used as the stroke colour.
        """
        category = object_id.strip()
        available = (
            self._categories_cache
            if self._categories_cache is not None
            else self.get_available_objects()
        )

        if category not in available:
            raise ValueError(
                f"Category '{category}' is not available in QuickDraw. "
                f"Check get_available_objects() for valid names."
            )

        if "fill_color" in kwargs and kwargs["fill_color"] is not None:
            stroke_color = kwargs["fill_color"]

        # Refill the per-category cache when it is empty.
        if category not in self._drawing_cache or not self._drawing_cache[category]:
            self._drawing_cache[category] = self._fetch_samples_from_network(
                category, count=batch_size
            )

        data = self._drawing_cache[category].pop(0)

        strokes = data["drawing"]
        img = self._render_stroke_to_rgba(
            drawing_strokes=strokes,
            target_size=size,
            stroke_color=stroke_color,
            base_stroke_width=stroke_width,
        )

        return {
            "category": category,
            "key_id": str(data["key_id"]),
            "image": img,
        }

    def _render_stroke_to_rgba(
        self,
        drawing_strokes: List[List[List[int]]],
        target_size: Tuple[int, int],
        stroke_color: Union[str, Tuple[int, ...]],
        base_stroke_width: int = 4,
    ) -> Image.Image:
        """Draws the strokes (QuickDraw coordinates are on a 256x256 grid) on a transparent canvas."""
        img = Image.new("RGBA", target_size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)

        scale_x = target_size[0] / 256.0
        scale_y = target_size[1] / 256.0
        line_width = max(1, round(base_stroke_width * min(scale_x, scale_y)))

        for stroke in drawing_strokes:
            x_coords, y_coords = stroke
            scaled_points = [
                (round(x * scale_x), round(y * scale_y))
                for x, y in zip(x_coords, y_coords)
            ]

            if len(scaled_points) > 1:
                draw.line(scaled_points, fill=stroke_color, width=line_width)

        return img

    def _fetch_samples_from_network(
    self, category: str, count: int = 5
    ) -> List[Dict[str, Any]]:
        """Streams the category file and returns the first ``count`` recognized drawings."""
        url = self.base_url.format(category.replace(" ", "%20"))
        samples = []

        logger.info(f"Downloading batch of {count} samples for category '{category}'...")

        try:
            with self.session.get(url, stream=True, timeout=15) as response:
                if response.status_code != 200:
                    raise RuntimeError(
                        f"Failed to stream category '{category}'. HTTP Status: {response.status_code}"
                    )

                for line in response.iter_lines():
                    if not line:
                        continue

                    data = json.loads(line.decode("utf-8"))

                    if data.get("recognized", True):
                        samples.append(data)
                        if len(samples) >= count:
                            break

            if not samples:
                raise RuntimeError(
                    f"No valid recognized samples found for '{category}'."
                )

            return samples

        except requests.exceptions.RequestException as e:
            logger.exception(
                f"Network error streaming category '{category}': {e}"
            )
            raise