"""Dataset pipeline: builds the unified file of spatial-reasoning MCQ tasks.

Stages (each one can be switched on or off from ``src/dataset_config.json`` or from the command line):

1. Scene generation (synthetic datasets) -> ``data/generated/<source>/{images,scenes}``
   - ``primitive``: 2D geometric shapes rendered with Pillow
   - ``quickdraw``: 2D sketches from Google QuickDraw rendered with Pillow
   - ``blender``: 3D scenes rendered with Blender
2. Task import (datasets that ship their own questions) -> ``data/raw/<source>/tasks.json``
   - ``clevr``: CLEVR scenes and questions (Blender 2.79b)
   - ``spatial_mqa``: SpatialMQA (Hugging Face) with COCO 2017 images
   - ``embspatial``: EmbSpatial-Bench (Hugging Face)
3. Task generation: MCQ tasks are created from every generated scene and merged with every
   ``data/raw/**/tasks.json`` into a single file (``TASKS_PATH``).

Command-line arguments override the values read from the configuration file.
Run ``python src/dataset_pipeline.py --help`` for the full list.
"""

import argparse
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv(usecwd=True), override=True)

from vlmsa.log import logger  # noqa: E402  (needs the environment loaded first)

DEFAULT_CONFIG_PATH = Path(__file__).parent.resolve() / "dataset_config.json"
DEFAULT_PILLOW_CONFIG = "vlmsa/renderers/config_pillow.json"
DEFAULT_TASKS_PATH = "data/tasks/tasks.json"

SYNTHETIC_DATASETS = ("primitive", "quickdraw", "blender")
IMPORTED_DATASETS = ("clevr", "spatial_mqa", "embspatial")
ALL_DATASETS = SYNTHETIC_DATASETS + IMPORTED_DATASETS
# Datasets whose size is set by a number of images to render.
RENDERED_DATASETS = ("primitive", "quickdraw", "blender", "clevr")

SPATIAL_MQA_DIR = "data/raw/spatialMQA"
EMBSPATIAL_DIR = "data/raw/embspatial"
CLEVR_DIR = "data/raw/clevr"


# ----------------------------------------------------------------------------- configuration
def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate spatial-reasoning MCQ tasks from synthetic and public datasets. "
                    "Every option overrides the corresponding value of the configuration file.",
    )
    p.add_argument("--config", default=str(DEFAULT_CONFIG_PATH),
                   help="Pipeline configuration file (JSON). Default: src/dataset_config.json.")

    g = p.add_argument_group("datasets")
    g.add_argument(
        "--datasets", nargs="*", choices=ALL_DATASETS, default=None, metavar="NAME",
        help=f"Datasets to build, replacing the 'datasets' section of the config. "
             f"Choices: {', '.join(ALL_DATASETS)}. Pass the flag with no value to build none "
             f"(only regenerate tasks from data already on disk).",
    )
    for name in RENDERED_DATASETS:
        g.add_argument(f"--{name}-images", type=int, default=None, metavar="N",
                       help=f"Number of {name} images to render.")
    g.add_argument("--spatial-mqa-max-tasks", type=int, default=None, metavar="N",
                   help="Keep only the first N SpatialMQA tasks (file order: train, dev, test).")
    g.add_argument("--embspatial-limit", type=int, default=None, metavar="N",
                   help="Convert only the first N EmbSpatial records (quick tests).")

    g = p.add_argument_group("paths (override the environment variables)")
    g.add_argument("--tasks-path", default=None, help="Output file of the unified tasks [env: TASKS_PATH].")
    g.add_argument("--pillow-config", default=None, help="Pillow renderer configuration [env: CONFIG_PILLOW_PATH].")
    g.add_argument("--coco-path", default=None, help="COCO 2017 folder for SpatialMQA images [env: COCO_PATH].")
    g.add_argument("--embspatial-json", default=None,
                   help="Local EmbSpatial-Bench JSON file; skips the download [env: EMBSPATIAL_JSON].")
    g.add_argument("--embspatial-repo-id", default=None,
                   help="Hugging Face dataset repo of EmbSpatial-Bench [env: EMBSPATIAL_REPO_ID].")

    p.add_argument("--seed", type=int, default=None, help="Random seed (scene layout, distractors, options order).")
    return p.parse_args(argv)


def load_config(args: argparse.Namespace) -> Dict[str, Any]:
    """Reads the JSON configuration and applies the command-line overrides."""
    with open(args.config, "r", encoding="utf-8") as f:
        config = json.load(f)

    config.setdefault("datasets", {})
    config.setdefault("num_images", {})

    if args.datasets is not None:
        config["datasets"] = {name: name in args.datasets for name in ALL_DATASETS}
    for name in RENDERED_DATASETS:
        value = getattr(args, f"{name}_images")
        if value is not None:
            config["num_images"][name] = value
    if args.spatial_mqa_max_tasks is not None:
        config["spatial_mqa_max_tasks"] = args.spatial_mqa_max_tasks
    if args.embspatial_limit is not None:
        config["embspatial_limit"] = args.embspatial_limit
    if args.seed is not None:
        config["seed"] = args.seed

    unknown = set(config["datasets"]) - set(ALL_DATASETS)
    if unknown:
        raise ValueError(f"Unknown dataset(s) in config: {sorted(unknown)}. Valid names: {list(ALL_DATASETS)}")

    # Paths: command line > environment variable > default.
    config["paths"] = {
        "tasks": args.tasks_path or os.getenv("TASKS_PATH") or DEFAULT_TASKS_PATH,
        "pillow_config": args.pillow_config or os.getenv("CONFIG_PILLOW_PATH") or DEFAULT_PILLOW_CONFIG,
        "coco": args.coco_path or os.getenv("COCO_PATH") or "data/COCO2017",
        "embspatial_json": args.embspatial_json or os.getenv("EMBSPATIAL_JSON"),
        "embspatial_repo_id": args.embspatial_repo_id or os.getenv("EMBSPATIAL_REPO_ID") or "Phineas476/EmbSpatial-Bench",
    }
    return config


# ----------------------------------------------------------------------------- stages
def generate_pillow_scenes(config: Dict[str, Any]) -> None:
    from vlmsa.generators.primitive import PrimitiveGenerator
    from vlmsa.generators.quickdraw import QuickDrawGenerator
    from vlmsa.renderers.pillow_renderer import PillowRenderer

    with open(config["paths"]["pillow_config"], "r", encoding="utf-8") as f:
        config_pillow = json.load(f)

    renderer = PillowRenderer()
    render_config = {
        "canvas_size": (config_pillow["canvas"]["width"], config_pillow["canvas"]["height"]),
        "background_color": tuple(config_pillow["canvas"].get("background_color", (248, 249, 250, 255))),
        "output_image_dir": config_pillow["paths"]["output_image_dir"],
        "output_scene_dir": config_pillow["paths"]["output_scene_dir"],
    }
    gen_cfg = config_pillow["generation"]
    common = dict(
        colors_palette=config_pillow["colors"],
        config=render_config,
        prefix=gen_cfg["prefix"],
        min_objects_per_scene=gen_cfg["min_objects_per_scene"],
        max_objects_per_scene=gen_cfg["max_objects_per_scene"],
        max_offset=gen_cfg["max_offset"],
        overlap_margin=gen_cfg["overlap_margin"],
    )

    if config["datasets"].get("primitive"):
        renderer.render_random_scenes(
            generator=PrimitiveGenerator(),
            max_images=config["num_images"].get("primitive", 35),
            optional_img_dir="primitive/images",
            optional_scene_dir="primitive/scenes",
            **common,
        )

    if config["datasets"].get("quickdraw"):
        # QuickDraw sketches are black strokes: they are not recoloured.
        with QuickDrawGenerator() as gen:
            renderer.render_random_scenes(
                generator=gen,
                max_images=config["num_images"].get("quickdraw", 51),
                optional_img_dir="quickdraw/images",
                optional_scene_dir="quickdraw/scenes",
                colorable=False,
                **common,
            )


def generate_blender_datasets(config: Dict[str, Any]) -> None:
    from vlmsa.blender.generator import BlenderSceneGenerator

    blender = BlenderSceneGenerator()
    if config["datasets"].get("blender"):
        blender.render_random_scenes(max_images=config["num_images"].get("blender", 75), filename_prefix="sample")

    if config["datasets"].get("clevr"):
        # The original CLEVR scripts only run on Blender 2.79b.
        blender.blender_bin = os.getenv("BLENDER_279B_PATH") or blender.blender_bin
        blender.generate_standardized_clevr_dataset(
            clevr_repo_dir="vlmsa/clevr",
            output_dir=CLEVR_DIR,
            num_images=config["num_images"].get("clevr", 30),
        )


def import_embspatial(config: Dict[str, Any]) -> None:
    from vlmsa.embspatial.adapter import EmbSpatialAdapter

    adapter = EmbSpatialAdapter(output_dir=EMBSPATIAL_DIR)
    bench_json = config["paths"]["embspatial_json"] or adapter.download_bench_file(
        repo_id=config["paths"]["embspatial_repo_id"]
    )
    adapter.process_dataset(bench_json, limit=config.get("embspatial_limit"))


def import_spatial_mqa(config: Dict[str, Any]) -> None:
    from vlmsa.spatialMQA.adapter import SpatialMQAAdapter

    adapter = SpatialMQAAdapter(
        images_dir=f"{SPATIAL_MQA_DIR}/images",
        tasks_dir=SPATIAL_MQA_DIR,
        coco_source_dir=config["paths"]["coco"],
    )
    # The cap follows the file order (train -> dev -> test): a value smaller than the train split
    # leaves dev and test empty.
    adapter.load_dataset(maxTasks=config.get("spatial_mqa_max_tasks"))
    check_spatial_mqa(f"{SPATIAL_MQA_DIR}/tasks.json")


def check_spatial_mqa(tasks_json: str) -> None:
    """Sanity check of the converted SpatialMQA tasks.

    Missing COCO images stop the pipeline, since any later stage would fail on them. Tasks whose answer
    matches no option (``answer_letter = None``) are only reported, unless a whole split is left without
    usable tasks.
    """
    with open(tasks_json, "r", encoding="utf-8") as f:
        tasks = json.load(f)
    by_split: Dict[str, Dict[str, int]] = {}
    for t in tasks:
        d = by_split.setdefault(t["metadata"]["original_split"], {"tasks": 0, "no_image": 0, "no_answer": 0})
        d["tasks"] += 1
        d["no_image"] += 0 if Path(t["image_path"]).is_file() else 1
        d["no_answer"] += 1 if t.get("answer_letter") is None else 0
    for split, d in by_split.items():
        logger.info(f"SpatialMQA [{split}]: {d['tasks']} tasks | missing images: {d['no_image']} "
                    f"| no ground-truth letter: {d['no_answer']}")

    missing = sum(d["no_image"] for d in by_split.values())
    if missing:
        raise RuntimeError(f"SpatialMQA: {missing} task(s) point to a COCO image that is not available locally. "
                           f"Set COCO_PATH (or --coco-path) to a folder with train2017/ and val2017/ and run again.")
    empty = [s for s, d in by_split.items() if d["tasks"] - d["no_answer"] == 0]
    if empty:
        raise RuntimeError(f"SpatialMQA: split(s) {empty} have no task with a usable ground-truth answer.")
    if any(d["no_answer"] for d in by_split.values()):
        logger.warning("SpatialMQA: some tasks have no ground-truth letter (see the counts above).")


def generate_tasks(config: Dict[str, Any]) -> Path:
    from vlmsa.tasks.retriever import DataRetriever
    from vlmsa.tasks.task_generator import VQATaskGenerator

    scenes = DataRetriever().load_all_generated_scenes()
    if not scenes:
        logger.warning("No generated scenes found in data/generated/: only the tasks in data/raw/ will be used.")
    # Tasks of the generated scenes are written first, then every data/raw/**/tasks.json is appended.
    return VQATaskGenerator().generate_all_tasks(scenes, output_path=config["paths"]["tasks"])


# ----------------------------------------------------------------------------- main
def main(argv: Optional[List[str]] = None) -> None:
    config = load_config(parse_args(argv))
    datasets = config["datasets"]

    if config.get("seed") is not None:
        random.seed(config["seed"])

    enabled = [name for name, on in datasets.items() if on]
    logger.info(f"Datasets to build: {enabled or 'none'}")

    if datasets.get("primitive") or datasets.get("quickdraw"):
        generate_pillow_scenes(config)
    if datasets.get("blender") or datasets.get("clevr"):
        generate_blender_datasets(config)
    if datasets.get("embspatial"):
        import_embspatial(config)
    if datasets.get("spatial_mqa"):
        import_spatial_mqa(config)

    tasks_path = generate_tasks(config)
    logger.info(f"Unified task file: {tasks_path}")


if __name__ == "__main__":
    main()
