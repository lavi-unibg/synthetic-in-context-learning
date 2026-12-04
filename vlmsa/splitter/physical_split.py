"""Physical train / val / test split of the unified task file (setup stage).

A split dataset ``X`` stops existing as a source and becomes three sources: ``X_train``, ``X_val``, ``X_test``.
The ``source`` field is rewritten (the original name goes to ``origin_source``, the split to ``split``), so everything
downstream that already keys on ``source`` (alignment, ``TaskSplitter.split_by_origin``, refined-pool and result cache
names) separates the three parts without any further change, and a stale cache built on the unsplit dataset can never
be picked up: its name does not contain the new source names.

Roles (the rest of the project relies on this convention):
    X_train  context pool for retrieval / SCoRE
    X_val    style exemplars of the query/context aligner (test items are never shown to the support model)
    X_test   evaluation

Datasets that are not listed in the ``splits`` config (clevr, blender, ...) are left untouched.

Two modes (``inference_config.json`` -> ``splits``):

    "EmbSpatial": {"mode": "ratio", "ratios": [0.6, 0.1, 0.3], "group_by": ["metadata.data_source", "metadata.scene_id"]}
        Groups (here: scenes) are shuffled with a seeded RNG and assigned whole, so no group is in two splits.
    "SpatialMQA": {"mode": "original", "field": "metadata.original_split",
                   "map": {"train": "train", "validation": "val", "test": "test"},
                   "group_by": ["metadata.original_image"]}
        Uses the split published with the dataset; ``group_by`` is optional and only used to REPORT groups (images)
        that appear in more than one split.

Tasks without a usable ground truth (no ``answer_letter``) cannot be evaluated nor used as examples: they are dropped
from the split sources and counted in the report.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from vlmsa.json_streamer import JSONStreamWriter
from vlmsa.log import logger

SPLITS: Tuple[str, str, str] = ("train", "val", "test")


# ----------------------------------------------------------------------------- naming
def split_source_name(source: str, split: str) -> str:
    return f"{source}_{split}"


def base_source(name: str) -> str:
    """``EmbSpatial_test`` -> ``EmbSpatial`` (names without a split suffix are returned unchanged)."""
    for s in SPLITS:
        if name.endswith(f"_{s}"):
            return name[: -(len(s) + 1)]
    return name


def val_style_source(eval_source: str, known_sources: Iterable[str]) -> str:
    """Source whose items the aligner may show as "target style": the VAL part of the eval dataset when it exists
    (so that no test question/answer is ever fed to the support model), otherwise the eval source itself."""
    candidate = split_source_name(base_source(eval_source), "val")
    return candidate if candidate in set(known_sources) else eval_source


# ----------------------------------------------------------------------------- config
def validate_split_config(cfg: Dict[str, Dict[str, Any]]) -> None:
    for src, c in cfg.items():
        mode = c.get("mode")
        if mode == "ratio":
            r = c.get("ratios")
            if not (isinstance(r, (list, tuple)) and len(r) == 3 and all(x >= 0 for x in r) and abs(sum(r) - 1.0) < 1e-6):
                raise ValueError(f"splits[{src}].ratios must be [train, val, test] summing to 1, got {r}")
            if not c.get("group_by"):
                raise ValueError(f"splits[{src}].group_by is required in 'ratio' mode (e.g. the scene): "
                                 f"splitting questions independently would leak scenes across splits")
        elif mode == "original":
            if not c.get("field") or not isinstance(c.get("map"), dict) or not c["map"]:
                raise ValueError(f"splits[{src}] in 'original' mode needs 'field' and a non-empty 'map'")
            bad = set(c["map"].values()) - set(SPLITS)
            if bad:
                raise ValueError(f"splits[{src}].map targets must be in {SPLITS}, got {sorted(bad)}")
        else:
            raise ValueError(f"splits[{src}].mode must be 'ratio' or 'original', got {mode!r}")


def split_config_hash(cfg: Dict[str, Any], seed: int) -> str:
    return hashlib.sha1(json.dumps({"splits": cfg, "seed": seed}, sort_keys=True).encode()).hexdigest()[:8]


def split_target_path(tasks_path: str | Path, cfg: Dict[str, Any], seed: int) -> Path:
    """The split file name carries a hash of (config, seed): another split never reuses the files of this one."""
    p = Path(tasks_path)
    return p.with_name(f"{p.stem}_split_{split_config_hash(cfg, seed)}{p.suffix}")


# ----------------------------------------------------------------------------- helpers
def _get(task: Dict[str, Any], dotted: str) -> Any:
    cur: Any = task
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _group_key(task: Dict[str, Any], group_by: Sequence[str]) -> str:
    parts = [_get(task, k) for k in group_by]
    if any(p is None for p in parts):
        raise ValueError(f"task '{task.get('task_id')}' has no value for group_by {list(group_by)}")
    return "/".join(str(p) for p in parts)


def _has_ground_truth(task: Dict[str, Any]) -> bool:
    letter = task.get("answer_letter")
    return bool(letter) and letter in (task.get("options") or {})


def assign_groups(group_sizes: Dict[str, int], ratios: Sequence[float], seed: int | str) -> Dict[str, str]:
    """Whole groups -> split, so that the split sizes (in tasks) track ``ratios``. Deterministic for a given seed,
    independent of the order of the file."""
    groups = sorted(group_sizes)
    random.Random(str(seed)).shuffle(groups)
    total = sum(group_sizes.values())
    targets = {s: r * total for s, r in zip(SPLITS, ratios) if r > 0}
    filled = {s: 0 for s in targets}
    out: Dict[str, str] = {}
    for g in groups:
        choice = max(targets, key=lambda s: (targets[s] - filled[s]) / max(targets[s], 1.0))
        out[g] = choice
        filled[choice] += group_sizes[g]
    return out


# ----------------------------------------------------------------------------- main
def build_split_file(src_path: str | Path, dst_path: str | Path, cfg: Dict[str, Dict[str, Any]], seed: int) -> Dict[str, Any]:
    """Streams ``src_path`` twice and writes ``dst_path`` atomically. Returns (and stores next to it) the report."""
    validate_split_config(cfg)
    src_path, dst_path = Path(src_path), Path(dst_path)

    # pass 1: sizes of the groups of the 'ratio' sources
    sizes: Dict[str, Dict[str, int]] = {s: defaultdict(int) for s, c in cfg.items() if c["mode"] == "ratio"}
    for task in JSONStreamWriter.iter_json_items(src_path):
        s = task.get("source")
        if s in sizes and _has_ground_truth(task):
            sizes[s][_group_key(task, cfg[s]["group_by"])] += 1
    assignment = {s: assign_groups(sizes[s], cfg[s]["ratios"], f"{seed}:{s}") for s in sizes}

    # pass 2: rewrite
    stats: Dict[str, Dict[str, Any]] = {}
    dropped: Counter = Counter()
    seen_sources: set = set()
    overlap: Dict[str, Dict[str, set]] = {s: defaultdict(set) for s, c in cfg.items() if c["mode"] == "original" and c.get("group_by")}
    tmp = dst_path.with_name(dst_path.name + ".tmp")
    n_total = 0
    try:
        with JSONStreamWriter(tmp) as writer:
            for task in JSONStreamWriter.iter_json_items(src_path):
                s = task.get("source")
                seen_sources.add(s)
                c = cfg.get(s)
                if c is None:
                    writer.write_item(task)
                    n_total += 1
                    continue
                if not _has_ground_truth(task):
                    dropped[s] += 1
                    continue
                if c["mode"] == "ratio":
                    split = assignment[s][_group_key(task, c["group_by"])]
                else:
                    raw = _get(task, c["field"])
                    if raw not in c["map"]:
                        raise ValueError(f"splits[{s}]: value {raw!r} of '{c['field']}' (task '{task.get('task_id')}') "
                                         f"is not in map {sorted(c['map'])}")
                    split = c["map"][raw]
                    if s in overlap:
                        overlap[s][_group_key(task, c["group_by"])].add(split)
                task = dict(task)
                task["origin_source"] = s
                task["split"] = split
                task["source"] = split_source_name(s, split)
                writer.write_item(task)
                n_total += 1
                st = stats.setdefault(s, {sp: {"n": 0, "groups": set(), "by_type": Counter(), "answer_letters": Counter()} for sp in SPLITS})[split]
                st["n"] += 1
                st["by_type"][task.get("question_type")] += 1
                st["answer_letters"][task["answer_letter"]] += 1
                if c.get("group_by"):
                    st["groups"].add(_group_key(task, c["group_by"]))
        os.replace(tmp, dst_path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise

    missing = sorted(set(cfg) - seen_sources)
    if missing:
        logger.warning(f"[SPLIT] sources configured but absent from {src_path.name}: {missing}")

    report: Dict[str, Any] = {
        "config": cfg, "seed": seed, "source_file": src_path.name, "n_tasks_written": n_total,
        "dropped_without_ground_truth": dict(dropped), "configured_but_missing": missing, "sources": {},
    }
    for s, per_split in stats.items():
        report["sources"][s] = {
            sp: {"n": v["n"], "n_groups": len(v["groups"]), "by_question_type": dict(sorted(v["by_type"].items(), key=str)),
                 "answer_letters": dict(sorted(v["answer_letters"].items()))}
            for sp, v in per_split.items()
        }
        if s in overlap:
            shared = sum(1 for sp in overlap[s].values() if len(sp) > 1)
            report["sources"][s]["groups_in_more_than_one_split"] = shared
            if shared:
                logger.warning(f"[SPLIT] {s}: {shared} {cfg[s]['group_by']} value(s) appear in more than one of the "
                               f"original splits (same picture, different questions): train/test are not picture-disjoint.")
        if cfg[s]["mode"] == "ratio":  # by construction 0, checked anyway
            inv: Dict[str, set] = defaultdict(set)
            for g, sp in assignment[s].items():
                inv[g].add(sp)
            assert all(len(v) == 1 for v in inv.values())

    dst_path.with_name(dst_path.stem + "_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    for s, d in report["sources"].items():
        logger.info(f"[SPLIT] {s}: " + " | ".join(f"{sp}={d[sp]['n']}" for sp in SPLITS if sp in d))
    for s, n in dropped.items():
        logger.warning(f"[SPLIT] {s}: {n} task(s) dropped (no valid answer_letter).")
    return report


def ensure_split(tasks_path: str | Path, cfg: Dict[str, Dict[str, Any]], seed: int, allow_build: bool) -> Path:
    """Path of the split task file; built only if ``allow_build`` (setup), otherwise it must already exist."""
    if not cfg:
        return Path(tasks_path)
    validate_split_config(cfg)
    target = split_target_path(tasks_path, cfg, seed)
    if target.exists() and target.stat().st_size > 0:
        logger.info(f"[SPLIT CACHE HIT] {target.name}")
        return target
    if not allow_build:
        raise FileNotFoundError(f"Split task file missing: {target}. Run `--only-setup` first (or pass --build-missing).")
    logger.info(f"[SPLIT] Building {target.name} from {Path(tasks_path).name}...")
    build_split_file(tasks_path, target, cfg, seed)
    return target
