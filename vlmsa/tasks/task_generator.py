import json
import math
import os
import random
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Union

from vlmsa.json_streamer import JSONStreamWriter
from vlmsa.log import logger

try:  # optional: streaming reader for large JSON arrays
    import ijson
except ImportError:
    ijson = None


class VQATaskGenerator:
    """Builds multiple-choice (MCQ) tasks from the generated scenes.

    2D scenes (Pillow: primitives, QuickDraw) and 3D scenes (Blender) are recognised from their
    metadata. Tasks are streamed to disk one scene at a time, and the tasks already prepared under
    ``data/raw/**/tasks.json`` (CLEVR, SpatialMQA, EmbSpatial, ...) are appended to the same file.

    Every task has the fields ``task_id``, ``source``, ``image_path``, ``question``, ``options``
    (``{"A": ..., "B": ...}``), ``answer_letter``, ``answer_text``, ``question_type`` and ``metadata``.
    """

    # Distractor pools
    DEFAULT_COLORS = [
        "red",
        "blue",
        "green",
        "yellow",
        "purple",
        "orange",
        "teal",
    ]
    FOCAL_REGIONS = ["center", "left", "right", "above", "below"]

    # 8 directions: cardinal and diagonal
    SPATIAL_RELATIONS_2D = [
        "above",
        "below",
        "left",
        "right",
        "above and to the right",
        "above and to the left",
        "below and to the right",
        "below and to the left",
    ]

    SPATIAL_RELATIONS_3D = [
        "front",
        "behind",
        "left",
        "right",
        "above",
        "below",
    ]
    COUNT_POOL = [1, 2, 3, 4, 5, 6]

    def __init__(
        self,
        color_palette: Optional[List[str]] = None,
        default_output_path: Optional[str] = None,
    ):
        self.color_pool = color_palette or self.DEFAULT_COLORS
        self.default_output_path = (
            default_output_path or os.getenv("TASKS_PATH") or "tasks.json"
        )

    def _iter_scenes(self, scenes_path: Path) -> Iterator[Dict[str, Any]]:
        """Yields the scenes stored in a JSON array file."""
        if not scenes_path.exists():
            err_msg = f"Scenes file not found at path: {scenes_path.resolve()}"
            logger.error(err_msg)
            raise FileNotFoundError(err_msg)

        logger.info(
            f"Streaming scenes from dataset file: {scenes_path.resolve()}"
        )

        with open(scenes_path, "rb") as f:
            if ijson is not None:
                for scene in ijson.items(f, "item"):
                    yield scene
            else:
                logger.warning(
                    "library 'ijson' is not installed. Falling back to json.load(). "
                    "For optimal memory efficiency on huge datasets, install ijson via `pip install ijson`."
                )
                f.seek(0)
                scenes = json.load(f)
                for scene in scenes:
                    yield scene

    def _build_mcq(
        self,
        correct_answer: Any,
        candidate_pool: List[Any],
        num_options: int = 4,
    ) -> Dict[str, Any]:
        """Shuffles the correct answer with random distractors from ``candidate_pool`` into options A, B, C, D."""
        correct_str = str(correct_answer).strip().lower()

        distractors = list({
            str(c).strip().lower()
            for c in candidate_pool
            if str(c).strip().lower() != correct_str
        })

        if len(distractors) >= num_options - 1:
            selected_distractors = random.sample(distractors, num_options - 1)
        else:
            selected_distractors = distractors

        choices = [correct_str] + selected_distractors
        random.shuffle(choices)

        letters = ["A", "B", "C", "D", "E"][: len(choices)]
        options_dict = {
            letter: choice for letter, choice in zip(letters, choices)
        }

        correct_letter = [
            k for k, v in options_dict.items() if v == correct_str
        ][0]

        return {
            "options": options_dict,
            "answer_letter": correct_letter,
            "answer_text": correct_str,
        }

    # =========================================================================
    # METHODS FOR 2D SCENES (Pillow, QuickDraw, Primitives)
    # =========================================================================

    @staticmethod
    def _get_2d_object_label(
        obj: Dict[str, Any], all_objects: List[Dict[str, Any]]
    ) -> str:
        """Shortest description that identifies the object in the scene: name, then colour, then region."""
        name = obj.get("name", "object")
        color = obj.get("color")
        region = obj.get("focal_region")

        same_name_count = sum(
            1 for o in all_objects if o.get("name") == name
        )
        same_color_name_count = sum(
            1
            for o in all_objects
            if o.get("name") == name and o.get("color") == color
        )
        if same_name_count == 1:
            return f"the {name}"
        if same_color_name_count == 1 and color is not None:
            return f"the {color} {name}"

        if region:
            if color is not None:
                return f"the {color} {name} on the {region}"
            return f"the {name} on the {region}"

        return f"the {name}"

    @staticmethod
    def _compute_relative_position_2d(
        obj_target: Dict[str, Any], obj_ref: Dict[str, Any]
    ) -> str:
        """Direction of ``obj_target`` w.r.t. ``obj_ref``, as one of 8 sectors of 45 degrees."""
        pos_target = obj_target.get("position_2d") or [
            (obj_target["bbox"][0] + obj_target["bbox"][2]) / 2,
            (obj_target["bbox"][1] + obj_target["bbox"][3]) / 2,
        ]
        pos_ref = obj_ref.get("position_2d") or [
            (obj_ref["bbox"][0] + obj_ref["bbox"][2]) / 2,
            (obj_ref["bbox"][1] + obj_ref["bbox"][3]) / 2,
        ]

        dx = pos_target[0] - pos_ref[0]
        # Image Y axis grows downwards.
        dy = -(pos_target[1] - pos_ref[1])

        angle_deg = math.degrees(math.atan2(dy, dx))

        if -22.5 <= angle_deg < 22.5:
            return "right"
        elif 22.5 <= angle_deg < 67.5:
            return "above and to the right"
        elif 67.5 <= angle_deg < 112.5:
            return "above"
        elif 112.5 <= angle_deg < 157.5:
            return "above and to the left"
        elif angle_deg >= 157.5 or angle_deg < -157.5:
            return "left"
        elif -157.5 <= angle_deg < -112.5:
            return "below and to the left"
        elif -112.5 <= angle_deg < -67.5:
            return "below"
        else:  # -67.5 <= angle_deg < -22.5
            return "below and to the right"

    def _generate_pillow_2d_tasks(
        self, scene_item: Dict[str, Any]
    ) -> Iterator[Dict[str, Any]]:
        """Count, colour, focal-position and relative-position tasks of a 2D scene."""
        metadata = scene_item["metadata"]
        objects = metadata.get("objects", [])
        image_path = scene_item["image_path"]
        source = scene_item["source"]
        scene_index = metadata.get("scene_index", 0)

        # 1. Count MCQ
        count_val = len(objects)
        mcq_count = self._build_mcq(count_val, self.COUNT_POOL)
        yield {
            "task_id": f"{source}_{scene_index}_count",
            "source": source,
            "image_path": image_path,
            "question": "How many objects are in the image?",
            "options": mcq_count["options"],
            "answer_letter": mcq_count["answer_letter"],
            "answer_text": mcq_count["answer_text"],
            "question_type": "count",
            "metadata": {"objects_count": count_val},
        }

        # 2. Per-Object MCQ (Color & Focal Region)
        for idx, obj in enumerate(objects):
            obj_name = obj.get("name", "object")
            obj_color = obj.get("color")
            focal_region = obj.get("focal_region")

            if obj_color is not None and focal_region:
                mcq_color = self._build_mcq(obj_color, self.color_pool)
                yield {
                    "task_id": f"{source}_{scene_index}_color_{idx}",
                    "source": source,
                    "image_path": image_path,
                    "question": (
                        f"What color is the {obj_name} on the {focal_region}?"
                    ),
                    "options": mcq_color["options"],
                    "answer_letter": mcq_color["answer_letter"],
                    "answer_text": mcq_color["answer_text"],
                    "question_type": "color",
                    "metadata": {
                        "target_object": obj_name,
                        "region": focal_region,
                    },
                }

            if focal_region:
                obj_label = self._get_2d_object_label(obj, objects)
                mcq_focal = self._build_mcq(focal_region, self.FOCAL_REGIONS)
                yield {
                    "task_id": f"{source}_{scene_index}_focal_pos_{idx}",
                    "source": source,
                    "image_path": image_path,
                    "question": f"Where is {obj_label} located?",
                    "options": mcq_focal["options"],
                    "answer_letter": mcq_focal["answer_letter"],
                    "answer_text": mcq_focal["answer_text"],
                    "question_type": "focal_position",
                    "metadata": {
                        "target_object": obj_name,
                        "color": obj_color,
                    },
                }

        # 3. Relative Position MCQ (2D Pairs with 8 directions)
        for i, obj_target in enumerate(objects):
            for j, obj_ref in enumerate(objects):
                if i == j:
                    continue

                label_target = self._get_2d_object_label(obj_target, objects)
                label_ref = self._get_2d_object_label(obj_ref, objects)

                if label_target == label_ref:
                    continue

                rel_pos = self._compute_relative_position_2d(
                    obj_target, obj_ref
                )
                mcq_rel = self._build_mcq(rel_pos, self.SPATIAL_RELATIONS_2D)

                yield {
                    "task_id": f"{source}_{scene_index}_rel_pos_{i}_{j}",
                    "source": source,
                    "image_path": image_path,
                    "question": (
                        f"Where is {label_target} relative to {label_ref}?"
                    ),
                    "options": mcq_rel["options"],
                    "answer_letter": mcq_rel["answer_letter"],
                    "answer_text": mcq_rel["answer_text"],
                    "question_type": "relative_position",
                    "metadata": {
                        "target_object": obj_target.get("name"),
                        "reference_object": obj_ref.get("name"),
                        "spatial_relation": rel_pos,
                    },
                }

    # =========================================================================
    # METHODS FOR 3D SCENES (Blender)
    # =========================================================================
    def _determine_relation_from_caption(self, caption: str, relations: List[str] ):
        """Returns the first relation of ``relations`` contained in ``caption``, or ``"unknown"``."""
        caption_lower = (caption or "").lower()
        for relation in relations: 
            if relation.lower() in caption_lower:
                return relation

        return "unknown" 
    
    def _generate_blender_3d_tasks(
        self, scene_item: Dict[str, Any]
    ) -> Iterator[Dict[str, Any]]:
        """Translational, reflectional, intrinsic and count tasks of a 3D (Blender) scene."""
        metadata = scene_item["metadata"]
        source = scene_item["source"]
        image_path = scene_item["image_path"]
        scene_index = metadata.get("image_index", 0)
        translational_relation = self._determine_relation_from_caption(caption = metadata.get("translational_relation_caption", None),relations = self.SPATIAL_RELATIONS_3D)
        reflectional_relation = self._determine_relation_from_caption(caption = metadata.get("reflectional_relation_caption", None),relations = self.SPATIAL_RELATIONS_3D)

        ground_obj = metadata["ground_object"]
        figure_obj = metadata["figure_object"]

        ground_name = ground_obj.get("name", "ground object")
        figure_name = figure_obj.get("name", "figure object")

        mcq_translational = None if translational_relation == "unknown" else self._build_mcq(translational_relation, self.SPATIAL_RELATIONS_3D)
        if mcq_translational is not None:
            yield {
                "task_id": f"{source}_{scene_index}_3d_tansla_rel",
                "source": source,
                "image_path": image_path,
                "question": (
                    f"Where is the {figure_name} relative to the {ground_name} using a translational frame of reference?"
                ),
                "options": mcq_translational["options"],
                "answer_letter": mcq_translational["answer_letter"],
                "answer_text": mcq_translational["answer_text"],
                "question_type": "translational_position",
                "metadata": {
                    "figure": figure_name,
                    "ground": ground_name,
                    "caption": metadata.get("translational_relation_caption"),
                },
            }

        mcq_reflectional = None if reflectional_relation == "unknown" else self._build_mcq(reflectional_relation, self.SPATIAL_RELATIONS_3D)
        if mcq_reflectional is not None:
            yield {
                "task_id": f"{source}_{scene_index}_3d_reflec_rel",
                "source": source,
                "image_path": image_path,
                "question": (
                    f"Where is the {figure_name} relative to the {ground_name} using a reflectional frame of reference?"
                ),
                "options": mcq_reflectional["options"],
                "answer_letter": mcq_reflectional["answer_letter"],
                "answer_text": mcq_reflectional["answer_text"],
                "question_type": "reflectional_position",
                "metadata": {
                    "figure": figure_name,
                    "ground": ground_name,
                    "caption": metadata.get("reflectional_relation_caption"),
                },
            }

        figure_intrinsic_rel = figure_obj.get("intrinsic_relation", None)

        mcq_spatial = self._build_mcq(figure_intrinsic_rel, self.SPATIAL_RELATIONS_3D)
        yield {
            "task_id": f"{source}_{scene_index}_3d_spatial_rel",
            "source": source,
            "image_path": image_path,
            "question": (
                f"from the {figure_name}'s perspective, where is the {ground_name}?"
            ),
            "options": mcq_spatial["options"],
            "answer_letter": mcq_spatial["answer_letter"],
            "answer_text": mcq_spatial["answer_text"],
            "question_type": "relative_position",
            "metadata": {
                "figure": figure_name,
                "ground": ground_name,
                "caption": metadata.get("translational_relation_caption"),
            },
        }

        mcq_count = self._build_mcq(2, [1, 2, 3, 4, 5])
        yield {
            "task_id": f"{source}_{scene_index}_count",
            "source": source,
            "image_path": image_path,
            "question": "How many main objects are in the scene?",
            "options": mcq_count["options"],
            "answer_letter": mcq_count["answer_letter"],
            "answer_text": mcq_count["answer_text"],
            "question_type": "count",
            "metadata": {"objects_count": 2},
        }

    # =========================================================================
    # MAIN ENTRY POINTS
    # =========================================================================

    def generate_tasks_for_scene(
        self, scene_item: Dict[str, Any]
    ) -> Iterator[Dict[str, Any]]:
        """Dispatches a scene to the 2D or 3D task builder."""
        metadata = scene_item.get("metadata", {})
        if "ground_object" in metadata:
            yield from self._generate_blender_3d_tasks(scene_item)
        else:
            yield from self._generate_pillow_2d_tasks(scene_item)

    def generate_all_tasks(
        self,
        scenes: Union[str, Path, Iterable[Dict[str, Any]]],
        output_path: Optional[str] = None,
    ) -> Path:
        """Writes the tasks of every scene, then appends the tasks found in ``data/raw``.

        Args:
            scenes: Either a file path (str / Path) to stream scenes from disk,
                    or an Iterable/Generator of scene dictionaries.
            output_path: Target JSON path. Defaults to TASKS_PATH from .env or 'tasks.json'.

        Returns:
            Path: Path to the generated output JSON file.
        """
        target_path = Path(output_path or self.default_output_path)
        logger.info(
            f"--- Starting Task Generation (Streaming to: '{target_path}') ---"
        )

        if isinstance(scenes, (str, Path)):
            scene_stream = self._iter_scenes(Path(scenes))
        else:
            scene_stream = scenes

        writer = JSONStreamWriter(target_path)
        scenes_processed = 0

        try:
            for scene in scene_stream:
                for task in self.generate_tasks_for_scene(scene):
                    writer.write_item(task)

                scenes_processed += 1
            self.join_tasks_from_raw_sources(writer, raw_dir_path="data/raw")
        finally:
            writer.close()

        logger.info(
            f"Successfully generated {writer.count} total MCQ VQA tasks from "
            f"{scenes_processed} scenes. Saved and overwritten at: '{target_path.resolve()}'"
        )

        return target_path

    def join_tasks_from_raw_sources(self,
    writer: JSONStreamWriter, raw_dir_path: str = "data/raw"
    ) -> None:
        """Appends to ``writer`` the tasks of every ``tasks.json`` found (recursively) under ``raw_dir_path``.

        A file may hold a top-level array or an object with a ``tasks`` array.
        """
        raw_dir = Path(raw_dir_path)

        if not raw_dir.exists():
            logger.warning("Target directory '%s' does not exist.", raw_dir)
            return

        tasks_files = list(raw_dir.rglob("tasks.json"))

        if not tasks_files:
            logger.warning("No 'tasks.json' files found under '%s'.", raw_dir)
            return

        total_added = 0

        for tasks_file in tasks_files:
            try:
                added_from_file = 0

                if ijson is not None:
                    with open(tasks_file, "rb") as f:
                        for task in ijson.items(f, "item"):
                            writer.write_item(task)
                            added_from_file += 1

                        if added_from_file == 0:
                            f.seek(0)
                            for task in ijson.items(f, "tasks.item"):
                                writer.write_item(task)
                                added_from_file += 1
                else:
                    with open(tasks_file, "r", encoding="utf-8") as f:
                        content = json.load(f)

                    if isinstance(content, list):
                        tasks_list = content
                    elif isinstance(content, dict):
                        tasks_list = content.get("tasks", [content])
                    else:
                        logger.warning(
                            "Unrecognized JSON structure in file '%s'. Skipping file.",
                            tasks_file,
                        )
                        continue

                    for task in tasks_list:
                        writer.write_item(task)
                        added_from_file += 1

                total_added += added_from_file
                logger.info(
                    "Successfully loaded %d task(s) from: %s",
                    added_from_file,
                    tasks_file,
                )

            except Exception as err:
                logger.error(
                    "Failed to process file '%s': %s",
                    tasks_file,
                    err,
                    exc_info=True,
                )

        logger.info(
            "Finished merging raw tasks. Added %d task(s) from %d file(s).",
            total_added,
            len(tasks_files),
        )