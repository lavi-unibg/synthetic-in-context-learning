from abc import ABC, abstractmethod
from typing import Any, Dict, Optional


class BaseRenderer(ABC):
    """Abstract Base Class for scene renderers.

    Handles rendering lifecycle: scene transformation -> engine execution -> metadata export.
    """

    @abstractmethod
    def transform_scene(
        self, scene_spec: Dict[str, Any], transform_config: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Applies engine-specific transformations to the scene specification

        (e.g., rotating 3D camera, shifting 2D coordinates, changing lighting/background).
        """
        pass

    @abstractmethod
    def render_scene(
        self,
        scene_spec: Dict[str, Any],
        transform_config: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """Executes the rendering pipeline and returns saved image path along with

        updated spatial metadata (bounding boxes, camera info, VQA annotations).
        """
        pass

    @abstractmethod
    def render_random_scene(
        self,
        max_images: int, 
        prefix: str,
        transform_config: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """Executes the rendering pipeline and returns saved image path along with

        updated spatial metadata (bounding boxes, camera info, VQA annotations).
        """
        pass