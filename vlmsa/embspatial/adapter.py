"""Adapter: EmbSpatial-Bench (HF ``Phineas476/EmbSpatial-Bench``) -> the project's standardized MCQ task format.

Source schema (one JSON array, one record per question)::

    question: str            objects: [{"bbox": [..], "name": str}, ...]     relation: str   (close/far/left/right/...)
    question_id: str         image: str (base64 JPEG)                        answer: int     (index into answer_options)
    data_source: str (mp3d,...)   scene_id: str                              answer_options: [str, ...]

Output (``<output_dir>/``)::

    tasks.json              one array with every valid task. The name matters: ``VQATaskGenerator.join_tasks_from_raw_sources``
                            merges every ``tasks.json`` found under ``data/raw``.
    images/<sha1>.jpg       raw bytes as shipped (no re-encoding). Named by content hash, so questions asked on the same
                            picture share the same file (tools that exclude same-image examples by file name stay correct).
    corrupted_samples.json  records dropped, with the reason.

No train/val/test split is made here. Every task keeps ``metadata.scene_id`` / ``metadata.data_source`` so that a
later split can be made by scene (questions on the same scene are strongly correlated).
"""

from __future__ import annotations

import argparse
import base64
import binascii
import io
import json
import os
import re
import hashlib
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from PIL import Image

from vlmsa.log import logger

try:  # optional streaming reader: the benchmark embeds every image as base64, so the file is large
    import ijson
except ImportError:  # pragma: no cover
    ijson = None

SOURCE_NAME = "EmbSpatial"
DEFAULT_REPO_ID = "Phineas476/EmbSpatial-Bench"
_DATA_URI = re.compile(r"^data:image/[a-zA-Z0-9.+-]+;base64,", re.IGNORECASE)


class EmbSpatialAdapter:
    """Converts the EmbSpatial-Bench JSON file into ``<output_dir>/tasks.json`` and ``<output_dir>/images/``."""

    def __init__(self, output_dir: str | Path = "data/raw/embspatial", source_name: str = SOURCE_NAME):
        self.source_name = source_name
        self.base_dir = Path(output_dir)
        self.images_dir = self.base_dir / "images"
        self.images_dir.mkdir(parents=True, exist_ok=True)

    def download_bench_file(self, repo_id: str = DEFAULT_REPO_ID, filename: Optional[str] = None) -> Path:
        """Downloads the benchmark JSON from Hugging Face (requires network access).

        The repo also holds ``embspatial_sft.json`` with a different schema, so ``load_dataset`` cannot be used and the
        right file must be picked. ``filename`` forces it; otherwise the single non-SFT ``.json`` file is used.
        """
        from huggingface_hub import HfApi, hf_hub_download

        if filename is None:
            files = [f for f in HfApi().list_repo_files(repo_id, repo_type="dataset") if f.lower().endswith(".json")]
            candidates = [f for f in files if "sft" not in f.lower()]
            if len(candidates) != 1:
                raise RuntimeError(
                    f"Cannot pick the benchmark file automatically in {repo_id}: json files = {files}. "
                    f"Pass filename=... explicitly."
                )
            filename = candidates[0]
        logger.info(f"Downloading '{filename}' from dataset '{repo_id}'...")
        return Path(hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset", local_dir=self.base_dir / "source"))

    @staticmethod
    def _iter_records(path: Path) -> Iterator[Dict[str, Any]]:
        if ijson is not None:
            with open(path, "rb") as f:
                yield from ijson.items(f, "item")
            return
        logger.warning("ijson not installed: loading the whole benchmark file in memory (pip install ijson to stream).")
        with open(path, "r", encoding="utf-8") as f:
            content = json.load(f)
        if not isinstance(content, list):
            raise ValueError(f"Expected a top-level JSON array in {path}, got {type(content).__name__}")
        yield from content

    @staticmethod
    def _decode_image(b64: str) -> Tuple[bytes, str]:
        """base64 (optionally quoted / data-URI) -> (bytes, extension). Raises ValueError on anything unusable."""
        if not isinstance(b64, str) or not b64.strip():
            raise ValueError("empty image field")
        s = b64.strip().strip("\"'")
        s = _DATA_URI.sub("", s)
        try:
            raw = base64.b64decode(s, validate=False)
        except (binascii.Error, ValueError) as err:
            raise ValueError(f"invalid base64: {err}")
        if raw[:3] == b"\xff\xd8\xff":
            return raw, "jpg"
        if raw[:8] == b"\x89PNG\r\n\x1a\n":
            return raw, "png"
        raise ValueError("decoded bytes are neither JPEG nor PNG")

    def _save_image(self, raw: bytes, ext: str) -> Tuple[Path, Tuple[int, int]]:
        path = self.images_dir / f"{hashlib.sha1(raw).hexdigest()[:20]}.{ext}"
        with Image.open(io.BytesIO(raw)) as img:  # header only: raises on a corrupted file
            size = img.size
            if not (path.is_file() and path.stat().st_size == len(raw)):
                path.write_bytes(raw)
        return path, size

    def _convert(self, rec: Dict[str, Any]) -> Dict[str, Any]:
        """One benchmark record -> one task; raises ValueError with the reason if the record is unusable."""
        question = str(rec.get("question") or "").strip()
        options_list = rec.get("answer_options")
        if not question:
            raise ValueError("missing question")
        if not isinstance(options_list, (list, tuple)) or len(options_list) < 2:
            raise ValueError("answer_options missing or with fewer than 2 options")
        try:
            answer_idx = int(rec.get("answer"))
        except (TypeError, ValueError):
            raise ValueError(f"non-integer answer: {rec.get('answer')!r}")
        if not 0 <= answer_idx < len(options_list):
            raise ValueError(f"answer index {answer_idx} out of range for {len(options_list)} options")
        if len({str(o).strip().lower() for o in options_list}) != len(options_list):
            raise ValueError("duplicate options (the answer would be ambiguous)")

        raw, ext = self._decode_image(rec.get("image"))
        image_path, (width, height) = self._save_image(raw, ext)

        options = {chr(65 + i): str(o).strip() for i, o in enumerate(options_list)}
        letter = chr(65 + answer_idx)
        qid = str(rec.get("question_id") or "").strip()
        if not qid:
            raise ValueError("missing question_id")
        relation = str(rec.get("relation") or "unspecified").strip().lower()
        return {
            "task_id": f"embspatial_{qid}",
            "status": "valid",
            "source": self.source_name,
            "image_path": image_path.as_posix(),
            "question": question,
            "options": options,
            "answer_letter": letter,
            "answer_text": options[letter],
            "question_type": relation,
            "metadata": {
                "original_id": qid,
                "data_source": rec.get("data_source"),
                "scene_id": rec.get("scene_id"),
                "relation": relation,
                "objects": [{"name": o.get("name"), "bbox": [int(v) for v in o.get("bbox", [])]} for o in (rec.get("objects") or [])],
                "image_size": [width, height],
            },
        }

    def process_dataset(
        self, source_json: str | Path, output_json_name: str = "tasks.json", limit: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """Converts the benchmark file. ``limit`` keeps only the first N records (quick tests; file order is not random)."""
        source_json = Path(source_json)
        valid: List[Dict[str, Any]] = []
        corrupted: List[Dict[str, Any]] = []
        seen_ids: set = set()

        for i, rec in enumerate(self._iter_records(source_json)):
            if limit is not None and i >= limit:
                break
            qid = rec.get("question_id", f"row{i}")
            try:
                task = self._convert(rec)
                if task["task_id"] in seen_ids:
                    raise ValueError("duplicate question_id")
                seen_ids.add(task["task_id"])
                valid.append(task)
            except Exception as err:  # one bad record must not abort the whole conversion
                corrupted.append({"task_id": f"embspatial_{qid}", "status": "corrupted", "reason": str(err)})

        if not valid:
            raise RuntimeError(f"No valid task could be built from {source_json} ({len(corrupted)} corrupted).")

        out_path = self.base_dir / output_json_name
        tmp = out_path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(valid, f, ensure_ascii=False, indent=1)
        os.replace(tmp, out_path)
        (self.base_dir / "corrupted_samples.json").write_text(json.dumps(corrupted, ensure_ascii=False, indent=1), encoding="utf-8")

        logger.info(f"EmbSpatial: {len(valid)} valid / {len(corrupted)} corrupted -> {out_path.resolve()}")
        logger.info(f"  unique images: {len({t['image_path'] for t in valid})} | scenes: "
                    f"{len({(t['metadata']['data_source'], t['metadata']['scene_id']) for t in valid})}")
        logger.info(f"  by relation: {dict(sorted(Counter(t['question_type'] for t in valid).items()))}")
        logger.info(f"  by data_source: {dict(sorted(Counter(str(t['metadata']['data_source']) for t in valid).items()))}")
        # Position-bias check: should be roughly uniform.
        logger.info(f"  answer letters: {dict(sorted(Counter(t['answer_letter'] for t in valid).items()))}")
        return valid


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Convert EmbSpatial-Bench to the project's task format")
    ap.add_argument("--repo-id", default=os.getenv("EMBSPATIAL_REPO_ID", DEFAULT_REPO_ID))
    ap.add_argument("--filename", default=None, help="Benchmark file inside the repo (auto-detected if omitted)")
    ap.add_argument("--local-json", default=None, help="Use this local benchmark file instead of downloading")
    ap.add_argument("--output-dir", default="data/raw/embspatial")
    ap.add_argument("--limit", type=int, default=None, help="Only the first N records (quick tests)")
    a = ap.parse_args()

    adapter = EmbSpatialAdapter(output_dir=a.output_dir)
    src = Path(a.local_json) if a.local_json else adapter.download_bench_file(a.repo_id, a.filename)
    adapter.process_dataset(src, limit=a.limit)
