import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from vlmsa.log import logger


class DataRetriever:
    """Loads the (image, scene JSON) pairs written by the renderers under ``data/generated/<source>/``."""

    def __init__(self, generated_dir: Optional[str] = "data/generated"):
        self.generated_dir = Path(generated_dir)

    def get_available_sources(self) -> List[str]:
        """Returns the source folders found in ``data/generated/`` (e.g. ``['primitive', 'quickdraw']``)."""
        if not self.generated_dir.exists():
            logger.warning(f"Directory '{self.generated_dir}' does not exist.")
            return []

        return [
            d.name
            for d in self.generated_dir.iterdir()
            if d.is_dir() and not d.name.startswith(".")
        ]

    def load_scenes_from_source(self, source_name: str) -> List[Dict[str, Any]]:
        """Loads every scene of a source together with its image path.

        Expects:
          data/generated/<source_name>/images/
          data/generated/<source_name>/scenes/
        """
        source_dir = self.generated_dir / source_name
        images_dir = source_dir / "images"
        scenes_dir = source_dir / "scenes"

        if not scenes_dir.exists() or not images_dir.exists():
            logger.warning(
                f"Missing 'images' or 'scenes' directory in {source_dir}"
            )
            return []

        loaded_items = []
        json_files = sorted(list(scenes_dir.glob("*.json")))

        for json_path in json_files:
            base_name = json_path.stem

            # Match image extension (.png or .jpg)
            img_path = images_dir / f"{base_name}.png"
            if not img_path.exists():
                img_path = images_dir / f"{base_name}.jpg"

            if not img_path.exists():
                logger.warning(
                    "Corresponding image missing for metadata file"
                    f" '{json_path.name}'"
                )
                continue

            with open(json_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)

            loaded_items.append({
                "source": source_name,
                "scene_id": base_name,
                "image_path": img_path.as_posix(),
                "scene_path": json_path.as_posix(),
                "metadata": metadata,
            })

        return loaded_items

    def load_all_generated_scenes(
        self, sources: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """Loads the scenes of the given sources, or of every source found when ``sources`` is None."""
        target_sources = sources or self.get_available_sources()
        all_scenes = []

        for src in target_sources:
            scenes = self.load_scenes_from_source(src)
            logger.info(f"Retrieved {len(scenes)} scenes from source: '{src}'")
            all_scenes.extend(scenes)

        return all_scenes