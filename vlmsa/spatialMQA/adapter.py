"""Adapter: SpatialMQA (HF ``liuziyan/SpatialMQA``) -> the project's standardized MCQ task format.

The question files are read directly from Hugging Face; the images are COCO 2017 pictures and must be
available locally (``coco_source_dir``): the ones needed are copied to ``images_dir``.

Output (``<tasks_dir>/``)::

    tasks.json   one array with the tasks of the three splits; ``metadata.original_split`` keeps the
                 split published with the dataset (train / validation / test).
    images/      the COCO images referenced by the tasks.
"""

import json
import os
import shutil
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from vlmsa.log import logger


class SpatialMQAAdapter:
    base_hf_url = "hf://datasets/liuziyan/SpatialMQA/"
    splits = {
        "train": "train.jsonl",
        "validation": "dev.jsonl",
        "test": "test.jsonl",
    }

    def __init__(
        self,
        images_dir: str | Path = "data/raw/spatialMQA/images",
        tasks_dir: str | Path = "data/raw/spatialMQA",
        coco_source_dir: str | Path = None,
    ):
        self.images_dir = Path(images_dir)
        self.tasks_dir = Path(tasks_dir)
        self.coco_source_dir = Path(coco_source_dir) if coco_source_dir else None

        os.makedirs(self.images_dir, exist_ok=True)
        os.makedirs(self.tasks_dir, exist_ok=True)

    def load_dataset(self, maxTasks: int = None):
        """Converts the dataset to ``tasks.json`` and copies the needed COCO images.

        ``maxTasks`` keeps only the first N tasks in file order (train, then validation, then test).
        """
        all_images = set()
        converted_list = []

        for split_name, filename in self.splits.items():
            if maxTasks is not None and len(converted_list) >= maxTasks:
                break

            logger.info(f"SpatialMQA: reading split '{split_name}'...")
            df = pd.read_json(self.base_hf_url + filename, lines=True)

            for _, row in df.iterrows():
                if maxTasks is not None and len(converted_list) >= maxTasks:
                    break

                img_name = row["image"]
                all_images.add(img_name)

                # The answer is given as text: its letter is the option with the same text
                # (None if no option matches; such tasks are reported by the pipeline).
                options_dict = {}
                answer_letter = None
                for i, opt in enumerate(row["options"]):
                    letter = chr(65 + i)
                    options_dict[letter] = opt
                    if opt == row["answer"]:
                        answer_letter = letter

                q_lower = row["question"].lower()
                if "if you are" in q_lower or "if you were" in q_lower or "perspective" in q_lower or q_lower.startswith("for the"):
                    question_type = "perspective_substitution"
                else:
                    question_type = "relative_position"

                converted_list.append({
                    "task_id": f"spatialmqa_{len(converted_list)}",
                    "source": "SpatialMQA",
                    "image_path": (self.images_dir / img_name).as_posix(),
                    "question": row["question"],
                    "options": options_dict,
                    "answer_letter": answer_letter,
                    "answer_text": row["answer"],
                    "question_type": question_type,
                    "metadata": {
                        "original_image": img_name,
                        "original_split": split_name,
                    },
                })

        out_path = self.tasks_dir / "tasks.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(converted_list, f, ensure_ascii=False, indent=2)
        logger.info(f"SpatialMQA: {len(converted_list)} tasks saved to {out_path}")

        transferred_count, missing_count = self._copy_images(all_images)
        logger.info(f"SpatialMQA: images in {self.images_dir} "
                    f"(newly copied: {transferred_count}, missing: {missing_count})")

    def _copy_images(self, image_names):
        """Copies the images not yet in ``images_dir`` from the COCO folder. Returns (copied, missing)."""
        search_dirs = []
        if self.coco_source_dir and self.coco_source_dir.exists():
            search_dirs.extend([
                self.coco_source_dir,
                self.coco_source_dir / "train2017",
                self.coco_source_dir / "val2017",
                self.coco_source_dir / "test2017",
            ])
        search_dirs.extend([
            Path("data/COCO2017/images"),
            Path("data/COCO2017/images/train2017"),
            Path("data/COCO2017/images/val2017"),
            Path("data/COCO2017/images/test2017"),
        ])

        transferred_count = 0
        missing_count = 0
        for img_name in tqdm(sorted(image_names), desc="Copying SpatialMQA images"):
            dest_path = self.images_dir / img_name
            if dest_path.exists():
                continue
            found_source = next((d / img_name for d in search_dirs if (d / img_name).exists()), None)
            if found_source:
                shutil.copy(found_source, dest_path)
                transferred_count += 1
            else:
                missing_count += 1
                logger.warning(f"SpatialMQA: image not found in the COCO folders: {img_name}")
        return transferred_count, missing_count


if __name__ == "__main__":
    adapter = SpatialMQAAdapter(coco_source_dir=os.getenv("COCO_PATH") or "data/COCO2017/")
    adapter.load_dataset()
