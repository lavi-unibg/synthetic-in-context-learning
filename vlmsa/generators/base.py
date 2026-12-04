from abc import ABC, abstractmethod
from typing import Any, Dict, List, Tuple
from PIL import Image


class BaseAssetGenerator(ABC):
    """Interface of the asset generators (primitives, QuickDraw, ...) used by the renderers."""

    @abstractmethod
    def get_available_objects(self) -> List[str]:
        """Returns the list of category names or shapes this generator can produce."""
        pass

    @abstractmethod
    def get_asset(
        self,
        object_id: str,
        size: Tuple[int, int] = (128, 128),
        **kwargs,
    ) -> Dict[str, Any]:
        """Fetches/generates a single raw asset.

        Returns a dictionary containing at least:
        - 'category': str
        - 'key_id': str
        - 'image': PIL.Image (in RGBA mode)
        """
        pass