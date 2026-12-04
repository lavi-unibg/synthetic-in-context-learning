"""``--test-image`` diagnostic: checks that a model really receives and sees the images.

The image of the first task is sent several times; set ``VLMSA_TEST_EXTRA_IMAGE`` to the path of a DIFFERENT image to
also check that the model can tell the images apart.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from vlmsa.inference.stages import LazyProvider, run_isolated
from vlmsa.log import logger

_EXTRA_IMAGE = os.environ.get("VLMSA_TEST_EXTRA_IMAGE", "")


def first_task(tasks_path: Path | str) -> Optional[Dict[str, Any]]:
    """First task of a JSON array / JSONL file, or of the first readable file in a directory."""
    path = Path(tasks_path)
    if not path.exists():
        return None
    files = list(path.glob("*.json")) + list(path.glob("*.jsonl")) if path.is_dir() else [path]
    for fp in files:
        try:
            text = fp.read_text(encoding="utf-8").strip()
            if text.startswith("["):
                data = json.loads(text)
                if data:
                    return data[0]
            else:
                for line in text.splitlines():
                    if line.strip():
                        return json.loads(line)
        except Exception:
            continue
    return None


def _image_paths(task: Dict[str, Any]) -> List[str]:
    for key in ("image_paths", "image_path", "image", "images"):
        val = task.get(key)
        if val:
            return [str(v) for v in val] if isinstance(val, list) else [str(val)]
    return []


def _test_image_worker(model: str, task: Dict[str, Any], provider_factory: Callable, n_images: int) -> str:
    paths = _image_paths(task)
    extra = [_EXTRA_IMAGE] if _EXTRA_IMAGE and Path(_EXTRA_IMAGE).is_file() else []
    paths = paths + [paths[0]] * max(0, n_images - 1 - len(extra)) + extra
    placeholders = "".join(f"Image {i + 1}: [IMAGE_PLACEHOLDER]\n" for i in range(len(paths)))
    prompt = (
        f"{placeholders}Describe what you see in the images. If you are given more images describe the "
        "differences. How many images were given?"
    )
    logger.info(f"Sending test prompt with {len(paths)} image(s)")
    with LazyProvider(provider_factory, model) as provider:
        response = provider.predict(prompt=prompt, image_paths=paths)
    logger.info(f"\n{'=' * 60}\n[TEST IMAGE] {model} | task {task.get('task_id', 'N/A')}\n{response}\n{'=' * 60}")
    return response


def run_test_image_pipeline(models: List[str], provider_factory: Callable, tasks_path: Path | str, label: str, n_images: int = 1) -> None:
    task = first_task(tasks_path)
    if not models or not task:
        logger.error(f"[TEST IMAGE] Nothing to test (models={len(models)}, task found={bool(task)}).")
        return
    logger.info(f"================ [TEST IMAGE: {label.upper()} MODELS] ================")
    for model in models:
        run_isolated(_test_image_worker, model=model, task=task, provider_factory=provider_factory, n_images=n_images)
