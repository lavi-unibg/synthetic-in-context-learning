"""
Setup stage (``--only-setup``): the heavy, once-only artifacts every other job depends on.

    1. tagging of the raw task file            (support model, one load)
    2. physical train/val/test split          (CPU, seconds): ``X`` -> ``X_train`` / ``X_val`` / ``X_test`` sources
    3. alignment of each context dataset to each evaluation dataset style   (support model, ONE load for all pairs)
    4. question-text and image embeddings of every task and aligned context (embedding models, retrieval variants)
    5. the two baselines (direct / reasoning)  -> built by experiment_builder and run by the evaluation stage

The other runs (refinement, evaluation), possibly launched in parallel, never build these artifacts: if one is
missing they fail immediately with a clear message instead of each loading a model and racing on the same files.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from vlmsa.inference.providers import VLLMOfflineProvider
from vlmsa.json_streamer import JSONStreamWriter
from vlmsa.inference.tasks_refiner import TaskTagger, run_batch_alignment_in_subprocess, run_tagging_in_subprocess
from vlmsa.log import logger
from vlmsa.retrieval.embeddings import EmbeddingConfig, EmbeddingMissing, ensure_embeddings
from vlmsa.splitter.physical_split import ensure_split
from vlmsa.splitter.splitter import TaskSplitter

CtxEntry = Union[str, Sequence[str]]


class SetupArtifactMissing(RuntimeError):
    """A setup artifact is missing in a job that is not allowed to build it."""


def atomic_sources(dataset_ctx: Iterable[CtxEntry]) -> List[str]:
    return sorted({s for e in dataset_ctx for s in ([e] if isinstance(e, str) else e)})


def _task_ids(path: Union[str, Path]) -> set:
    return {t.get("task_id") for t in JSONStreamWriter.iter_json_items(path)}


def ensure_tagged(splitter: TaskSplitter, support_model: Optional[str], allow_build: bool) -> None:
    """Points ``splitter.tasks_path`` at the tagged task file, building it only if allowed.

    An existing tagged file is reused only if it covers exactly the tasks of the raw file: after a dataset is added,
    removed or regenerated the old tagged file is STALE, and silently reusing it would drop or keep the wrong tasks.
    """
    if not support_model:
        return
    target = TaskTagger.get_target_path(splitter.tasks_path)
    stale = target.exists() and _task_ids(target) != _task_ids(splitter.tasks_path)
    if (not target.exists() or stale) and not allow_build:
        reason = "is STALE (its tasks differ from the raw task file)" if stale else "is missing"
        raise SetupArtifactMissing(f"Tagged task file {reason}: {target}. Run `--only-setup` first (or pass --build-missing).")
    if stale:
        logger.warning(f"[SETUP] '{target.name}' is stale (task set differs from the raw file): tagging again.")
    logger.info(f"[SETUP] Tagging with support model: {support_model}")
    splitter.tasks_path = run_tagging_in_subprocess(
        provider_cls=VLLMOfflineProvider, model_name=support_model, input_path=splitter.tasks_path, batch_size=1024,
        force_overwrite=stale,
    )


def ensure_split_tasks(splitter: TaskSplitter, split_cfg: Dict[str, Any], seed: int, allow_build: bool) -> None:
    """Points ``splitter.tasks_path`` at the physically split task file (after tagging, so the expensive tagging
    never depends on the split configuration). No-op without a ``splits`` config."""
    if not split_cfg:
        return
    try:
        splitter.tasks_path = str(ensure_split(splitter.tasks_path, split_cfg, seed, allow_build))
    except FileNotFoundError as err:
        raise SetupArtifactMissing(str(err)) from err


def alignment_pairs(dataset_eval: Sequence[str], dataset_ctx: Iterable[CtxEntry], splitter: TaskSplitter) -> List[Tuple[str, str]]:
    """(ctx_source, eval_source) pairs that need an aligned context (same-source pairs do not)."""
    return [(c, e) for e in dataset_eval for c in atomic_sources(dataset_ctx) if splitter.needs_alignment(c, e)]


def ensure_alignment(
    splitter: TaskSplitter, support_model: Optional[str], pairs: Sequence[Tuple[str, str]], allow_build: bool,
    style_source: Callable[[str], str] = lambda eval_src: eval_src,
) -> None:
    """``style_source(eval_src)`` = the source whose items are shown to the support model as "target style" (the
    pipeline passes the VAL split of the eval dataset: test questions and answers must not be fed to any model)."""
    missing = [(c, e) for c, e in pairs if not splitter.get_aligned_context_path(c, e).exists()]
    if not missing:
        logger.info("[SETUP CACHE HIT] All aligned contexts already exist.")
        return
    if not allow_build:
        names = ", ".join(f"{c}->{e}" for c, e in missing)
        raise SetupArtifactMissing(f"Aligned contexts missing ({names}). Run `--only-setup` first (or pass --build-missing).")
    if not support_model:
        raise SetupArtifactMissing("Alignment requested but no support model is configured.")

    logger.info(f"[SETUP] Aligning {len(missing)} (context, eval) pair(s) with ONE load of '{support_model}'.")
    run_batch_alignment_in_subprocess(
        provider_cls=VLLMOfflineProvider,
        model_name=support_model,
        input_path=splitter.tasks_path,
        jobs=[(style_source(e), c, splitter.get_aligned_context_path(c, e)) for c, e in missing],
        batch_size=1024,
    )


def ensure_embedding_cache(
    splitter: TaskSplitter, cfg: EmbeddingConfig, pairs: Sequence[Tuple[str, str]], allow_build: bool
) -> None:
    """Question and image embeddings of the (split) task file and of every existing aligned context file.

    Aligned contexts restyle the question text, so their questions are embedded too; refined pools only add
    rationales to the same questions, so they need nothing more. Run after the alignment.
    """
    files = [Path(splitter.tasks_path)]
    for ctx_src, eval_src in pairs:
        aligned = Path(splitter.get_aligned_context_path(ctx_src, eval_src))
        if aligned.exists():
            files.append(aligned)
    try:
        ensure_embeddings(files, cfg, allow_build)
    except EmbeddingMissing as err:
        raise SetupArtifactMissing(str(err)) from err
