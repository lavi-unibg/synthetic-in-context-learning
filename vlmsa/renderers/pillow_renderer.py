import os
import json
import random
from typing import Any, Dict, List, Tuple
from vlmsa.log import logger
from PIL import Image


class PillowRenderer:
    """2D renderer that places objects on 5 focal points (center, left, right, above, below).

    Each object gets a random offset, rotation and (optionally) colour; overlapping placements are
    rejected, so every saved scene has an unambiguous layout for the generated questions.
    """

    def _get_focal_points(self, width: int, height: int) -> Dict[str, Tuple[int, int]]:
        """Calculates the 2D coordinates for the 5 focal points on the canvas."""
        cx, cy = width // 2, height // 2
        offset_x = width // 4
        offset_y = height // 4

        return {
            "center": (cx, cy),
            "left": (cx - offset_x, cy),
            "right": (cx + offset_x, cy),
            "above": (cx, cy - offset_y),
            "below": (cx, cy + offset_y),
        }

    def render_random_scenes(
        self,
        generator: Any,
        colors_palette: List[Dict[str, Any]],
        config: Dict[str, Any],
        max_images: int = 10,
        prefix: str = "scene_",
        min_objects_per_scene: int = 2,
        max_objects_per_scene: int = 4,
        max_offset: int = 25,
        overlap_margin: int = 15,
        optional_img_dir: str = None,
        optional_scene_dir: str = None,
        colorable: bool = True,
    ) -> int:
        """Renders ``max_images`` scenes and saves, for each one, a PNG image and a JSON scene description.

        ``config`` keys: ``canvas_size``, ``background_color``, ``output_image_dir``, ``output_scene_dir``.
        ``optional_img_dir`` / ``optional_scene_dir`` are sub-folders appended to the output folders.
        With ``colorable=False`` the assets keep their own colour and ``color`` is ``None`` in the metadata.
        Returns the number of scenes actually saved.
        """

        obj_names = generator.get_available_objects()
        canvas_size: Tuple[int, int] = config.get("canvas_size", (512, 512))
        width, height = canvas_size
        background = tuple(config.get("background_color", (248, 249, 250, 255)))

        base_img_dir = config.get("output_image_dir")
        base_scene_dir = config.get("output_scene_dir")

        output_image_dir = (
            os.path.join(base_img_dir, optional_img_dir)
            if optional_img_dir
            else base_img_dir
        )
        output_scene_dir = (
            os.path.join(base_scene_dir, optional_scene_dir)
            if optional_scene_dir
            else base_scene_dir
        )

        os.makedirs(output_image_dir, exist_ok=True)
        os.makedirs(output_scene_dir, exist_ok=True)

        image_count = 0
        attempts = 0
        max_attempts = max_images * 50

        focal_points = self._get_focal_points(width, height)
        focal_names = list(focal_points.keys())

        # Objects are scaled down to this size so that neighbouring focal points do not collide.
        max_obj_dim = min(width, height) // 4

        while image_count < max_images and attempts < max_attempts:
            attempts += 1

            num_objects = min(
                random.randint(min_objects_per_scene, max_objects_per_scene),
                len(focal_names),
            )

            if len(obj_names) >= num_objects:
                selected_names = random.sample(obj_names, num_objects)
            else:
                selected_names = random.choices(obj_names, k=num_objects)

            assigned_focals = random.sample(focal_names, num_objects)

            canvas = Image.new("RGBA", canvas_size, background)
            placed_objects: List[Dict[str, Any]] = []
            scene_valid = True

            for name, focal_key in zip(selected_names, assigned_focals):
                if(colorable):
                    color_info = random.choice(colors_palette)
                    color_rgba = tuple(color_info["rgba"])
                    color_name = color_info["name"]

                asset_data = generator.get_asset(name, fill_color=color_rgba if(colorable) else None)
                base_img: Image.Image = asset_data["image"]

                rotation = random.choice([0, 15, 30, 45, 60, 75, 90, 135, 180, 225, 270])
                rotated_img = base_img.rotate(
                    rotation, expand=True, resample=Image.Resampling.BICUBIC
                )

                if rotated_img.width > max_obj_dim or rotated_img.height > max_obj_dim:
                    rotated_img.thumbnail((max_obj_dim, max_obj_dim), Image.Resampling.BICUBIC)

                w, h = rotated_img.size
                base_x, base_y = focal_points[focal_key]

                pos_found = False
                for _ in range(30):
                    dx = random.randint(-max_offset, max_offset)
                    dy = random.randint(-max_offset, max_offset)

                    pos_x = base_x + dx
                    pos_y = base_y + dy

                    top_left = (int(pos_x - w / 2), int(pos_y - h / 2))
                    bbox = [top_left[0], top_left[1], top_left[0] + w, top_left[1] + h]

                    # The object must stay inside the canvas (2 px padding) and not overlap the others.
                    within_canvas = (
                        bbox[0] >= 2 and bbox[1] >= 2 and
                        bbox[2] <= width - 2 and bbox[3] <= height - 2
                    )

                    if within_canvas and not self._check_overlap(bbox, placed_objects, margin=overlap_margin):
                        placed_objects.append({
                            "name": name,
                            "key_id": asset_data.get("key_id", f"obj_{name}"),
                            "color": color_name if(colorable) else None,
                            "color_rgba": color_info["rgba"] if(colorable) else None,
                            "focal_region": focal_key,
                            "rotation": rotation,
                            "position": [pos_x, pos_y],
                            "bbox": bbox,
                            "image": rotated_img,
                            "top_left": top_left,
                        })
                        pos_found = True
                        break

                if not pos_found:
                    scene_valid = False
                    break

            if not scene_valid:
                continue

            for obj in placed_objects:
                img = obj["image"]
                canvas.paste(img, obj["top_left"], mask=img)

            img_filename = f"{prefix}{image_count:06d}.png"
            scene_filename = f"{prefix}{image_count:06d}.json"

            img_path = os.path.join(output_image_dir, img_filename)
            scene_path = os.path.join(output_scene_dir, scene_filename)

            canvas.convert("RGB").save(img_path)

            scene_metadata = {
                "scene_index": image_count,
                "image_filename": img_filename,
                "canvas_size": [width, height],
                "objects_count": len(placed_objects),
                "objects": [
                    {
                        "name": obj["name"],
                        "key_id": obj["key_id"],
                        "color": obj["color"],
                        "color_rgba": obj["color_rgba"],
                        "focal_region": obj["focal_region"],
                        "rotation": obj["rotation"],
                        "position_2d": obj["position"],
                        "bbox": obj["bbox"],
                    }
                    for obj in placed_objects
                ],
            }

            with open(scene_path, "w", encoding="utf-8") as f:
                json.dump(scene_metadata, f, indent=2)

            logger.info(f"[{image_count + 1}/{max_images}] Saved scene -> {img_path}")
            image_count += 1

        if image_count < max_images:
            logger.warning(f"Only generated {image_count}/{max_images} scenes. Consider reducing 'max_offset' or object dimensions.")

        return image_count

    @staticmethod
    def _check_overlap(
        bbox1: List[int], placed_objects: List[Dict[str, Any]], margin: int = 15
    ) -> bool:
        """Checks if two 2D Bounding Boxes overlap (AABB check with margin)."""
        for obj in placed_objects:
            bbox2 = obj["bbox"]
            if not (
                bbox1[2] + margin < bbox2[0] or
                bbox1[0] - margin > bbox2[2] or
                bbox1[3] + margin < bbox2[1] or
                bbox1[1] - margin > bbox2[3]
            ):
                return True
        return False