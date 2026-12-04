import math
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
from PIL import Image, ImageDraw

from vlmsa.generators.base import BaseAssetGenerator
from vlmsa.log import logger


class PrimitiveGenerator(BaseAssetGenerator):
    """Draws simple geometric shapes (circle, triangle, square, ...) as transparent RGBA images."""

    def __init__(self, default_size: Tuple[int, int] = (128, 128)):
        self.default_size = default_size
        self._shapes: Dict[str, Callable[[float, float, float], Any]] = {
            "circle": lambda cx, cy, r: "ellipse",
            "triangle": lambda cx, cy, r: self._regular_polygon(
                cx, cy, r, sides=3, rotation_deg=-90
            ),
            "square": lambda cx, cy, r: self._regular_polygon(
                cx, cy, r, sides=4, rotation_deg=-45
            ),
            "pentagon": lambda cx, cy, r: self._regular_polygon(
                cx, cy, r, sides=5, rotation_deg=-90
            ),
            "hexagon": lambda cx, cy, r: self._regular_polygon(
                cx, cy, r, sides=6, rotation_deg=-90
            ),
            "star": lambda cx, cy, r: self._star_polygon(
                cx, cy, r, num_points=5, inner_ratio=0.4, rotation_deg=-90
            ),
            "cross": lambda cx, cy, r: self._cross_polygon(
                cx, cy, r, thickness_ratio=0.35
            ),
        }

    def get_available_objects(self) -> List[str]:
        return list(self._shapes.keys())

    def get_asset(
        self,
        object_id: str,
        size: Tuple[int, int] = (128, 128),
        fill_color: Union[str, Tuple[int, ...]] = (70, 130, 180, 255),
        outline_color: Optional[Union[str, Tuple[int, ...]]] = (0, 0, 0, 255),
        outline_width: int = 3,
        **kwargs,
    ) -> Dict[str, Any]:
        """Generates a primitive asset conforming to the BaseAssetGenerator contract."""
        shape_type = object_id.lower()
        if shape_type not in self._shapes:
            raise ValueError(
                f"Shape '{shape_type}' not found in PrimitiveGenerator."
            )

        img = self._render_shape_image(
            shape_type, size, fill_color, outline_color, outline_width
        )
        key_id = f"prim_{shape_type}_{uuid.uuid4().hex[:8]}"

        return {
            "category": shape_type,
            "key_id": key_id,
            "image": img,
        }

    def _render_shape_image(
        self, shape_type, size, fill_color, outline_color, outline_width
    ) -> Image.Image:
        width, height = size
        img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)

        cx, cy = width / 2.0, height / 2.0
        padding = 6
        radius = (min(width, height) / 2.0) - padding

        result = self._shapes[shape_type](cx, cy, radius)

        if result == "ellipse":
            bbox = [cx - radius, cy - radius, cx + radius, cy + radius]
            draw.ellipse(
                bbox,
                fill=fill_color,
                outline=outline_color,
                width=outline_width,
            )
        else:
            draw.polygon(
                result,
                fill=fill_color,
                outline=outline_color,
                width=outline_width,
            )
        return img

    # Vertex helpers: return the polygon points centred on (cx, cy).
    @staticmethod
    def _regular_polygon(cx, cy, radius, sides, rotation_deg=0.0):
        return [
            (
                cx + radius * math.cos(math.radians(rotation_deg + i * (360.0 / sides))),
                cy + radius * math.sin(math.radians(rotation_deg + i * (360.0 / sides))),
            )
            for i in range(sides)
        ]

    @staticmethod
    def _star_polygon(cx, cy, radius, num_points=5, inner_ratio=0.4, rotation_deg=-90.0):
        points = []
        total_vertices = num_points * 2
        inner_radius = radius * inner_ratio
        for i in range(total_vertices):
            r = radius if i % 2 == 0 else inner_radius
            angle = math.radians(rotation_deg + i * (360.0 / total_vertices))
            points.append((cx + r * math.cos(angle), cy + r * math.sin(angle)))
        return points

    @staticmethod
    def _cross_polygon(cx, cy, radius, thickness_ratio=0.35):
        t, r = radius * thickness_ratio, radius
        return [
            (cx - t, cy - r), (cx + t, cy - r), (cx + t, cy - t),
            (cx + r, cy - t), (cx + r, cy + t), (cx + t, cy + t),
            (cx + t, cy + r), (cx - t, cy + r), (cx - t, cy + t),
            (cx - r, cy + t), (cx - r, cy - t), (cx - t, cy - t),
        ]