"""
Experiment Builder Module.

Builds the declarative job matrix of the pipeline:

* two baselines per (model, eval dataset), produced by ``--only-setup``:
    - ``baseline_direct``    : answer with the option letter only (no reasoning, no context);
    - ``baseline_reasoning`` : zero-shot chain of thought (reasoning prompt, no context);
* SCoRE experiments: RAG over atomic or combined context datasets, optionally refined by SCoRE.

A job is an immutable :class:`Job`; stages never mutate it, they return a copy pointing at the next
version of the context (raw -> refined -> combined) via :meth:`Job.with_context`.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from vlmsa.json_streamer import JSONStreamWriter
from vlmsa.log import logger
from vlmsa.splitter.splitter import TaskSplitter

CtxEntry = Union[str, Sequence[str]]

BASELINE_DIRECT = "baseline_direct"
BASELINE_REASONING = "baseline_reasoning"
CONTEXT = "context"
RETRIEVAL_TAGS = {"random": "_randomCTX", "tags": "_similarityCTX", "text": "_textEmbCTX", "image": "_imageEmbCTX"}


def sanitize_file_name(file_name: str) -> str:
    """Replaces invalid OS filename characters with underscores for safe saving."""
    return re.sub(r'[\\/:*?"<>|]', "_", file_name)


@dataclass(frozen=True)
class Job:
    kind: str
    exp_name: str
    model: str
    eval_name: str
    eval_path: Path
    output_path: Path
    summary_path: Path
    context_name: Optional[str] = None
    context_sources: Tuple[str, ...] = ()       # atomic sources of a combined context
    context_path: Optional[Path] = None         # raw -> refined -> combined, updated by the stages
    is_combined: bool = False
    refine_only: bool = False                   # atomic source needed only to build a combined context
    num_rag_examples: int = 0
    score_mode: Optional[str] = None            # "GT-Guided" | "No-GT" | None (plain RAG)
    score_iterations: int = 0
    score_temperature: float = 0.7
    include_cot: bool = False                   # the examples show their SCoRE rationale
    reasoning: bool = True                      # the TARGET is asked to reason (False: option letter only)
    image_in_context: bool = False
    retrieval: str = "tags"                     # "random" | "tags" | "text" | "image" (see rag / retrieval.index)
    align_query_context: bool = False
    image_tag: str = ""                         # ImageConfig.tag(): results at different resolutions never mix
    image_config: Dict[str, Any] = field(default_factory=dict)

    @property
    def model_s(self) -> str:
        return sanitize_file_name(self.model)

    @property
    def refinable(self) -> bool:
        """True for atomic contexts that SCoRE must refine (Stage 1)."""
        return self.kind == CONTEXT and not self.is_combined and bool(self.score_mode) and self.score_iterations > 0

    def with_context(self, path: Union[str, Path]) -> "Job":
        return replace(self, context_path=Path(path))

    def summary_meta(self) -> dict:
        """Experiment descriptors stored in the summary file."""
        return {
            "kind": self.kind,
            "align_query_context": self.align_query_context,
            "retrieval": self.retrieval,
            "reasoning": self.reasoning,
            "image_tag": self.image_tag,
            "image_config": self.image_config,
            "score_temperature": self.score_temperature if self.score_iterations > 1 else 0.0,
        }


# ----------------------------------------------------------------------------- naming
def experiment_name(
    kind: str,
    model: str,
    eval_name: str,
    ctx_name: Optional[str] = None,
    num_rag_examples: int = 0,
    score_mode: Optional[str] = None,
    score_iterations: int = 0,
    image_in_context: bool = False,
    retrieval: str = "tags",
    align_query_context: bool = False,
    reasoning: bool = True,
    image_tag: str = "",
) -> str:
    """Single source of truth for experiment names (also used as result/summary file names)."""
    m = sanitize_file_name(model)
    res = f"_{image_tag}" if image_tag else ""
    if kind == BASELINE_DIRECT:
        return f"baseline_zeroshot_{m}_{eval_name}{res}"
    if kind == BASELINE_REASONING:
        return f"baseline_reasoning_{m}_{eval_name}{res}"

    score_tag = f"_SCoRE_{score_mode}_i{score_iterations}" if score_mode else ""
    # Without SCoRE the examples are plain solved questions and the prompt mode (reasoning / direct) is an
    # experimental axis; SCoRE always implies reasoning, so it needs no mode tag.
    mode_tag = "" if score_mode else ("_reasoning" if reasoning else "_direct")
    img_tag = "imageCTX" if image_in_context else "noimageCTX"
    random_tag = RETRIEVAL_TAGS[retrieval]  # "tags" -> "_similarityCTX" (Jaccard on LLM tags)
    align_tag = "_alignedCTX" if align_query_context else "_rawCTX"
    return (
        f"model_{m}_eval_{eval_name}_ctx_{ctx_name}_{num_rag_examples}shot"
        f"{score_tag}{mode_tag}_{img_tag}{random_tag}{align_tag}{res}"
    )


def _paths(output_dir: Path, kind: str, exp_name: str) -> Tuple[Path, Path]:
    safe = sanitize_file_name(exp_name)
    prefix = "" if kind != CONTEXT else "results_"  # baseline names already start with "baseline_"
    return output_dir / "results" / f"{prefix}{safe}.jsonl", output_dir / f"summary_{safe}.json"


# ----------------------------------------------------------------------------- matrix
def _baseline_jobs(model: str, eval_name: str, eval_path: Path, output_dir: Path, image_tag: str = "",
                   image_config: Optional[Dict[str, Any]] = None) -> List[Job]:
    jobs = []
    for kind, cot in ((BASELINE_DIRECT, False), (BASELINE_REASONING, True)):
        name = experiment_name(kind, model, eval_name, image_tag=image_tag)
        out, summ = _paths(output_dir, kind, name)
        jobs.append(Job(kind=kind, exp_name=name, model=model, eval_name=eval_name, eval_path=eval_path,
                        output_path=out, summary_path=summ, include_cot=cot, reasoning=cot,
                        image_tag=image_tag, image_config=dict(image_config or {})))
    return jobs


def build_experiment_matrix(
    models: List[str],
    dataset_eval: List[str],
    dataset_ctx: List[CtxEntry],
    num_rag_examples: int,
    output_dir: Path,
    splitter: TaskSplitter,
    score_mode: Optional[str] = None,
    score_iterations: int = 0,
    score_temperature: float = 0.7,
    image_in_context: bool = False,
    retrieval: str = "tags",
    align_query_context: bool = False,
    reasoning: bool = True,
    image_tag: str = "",
    image_config: Optional[Dict[str, Any]] = None,
    include_baselines: bool = True,
    include_contexts: bool = True,
) -> List[Job]:
    """Builds the job list for one invocation (one SCoRE configuration).

    ``include_baselines`` / ``include_contexts`` let ``--only-setup`` produce only the baselines and the
    evaluation array only the context experiments (no baseline race between parallel array tasks).
    """
    if retrieval not in RETRIEVAL_TAGS:
        raise ValueError(f"retrieval must be one of {sorted(RETRIEVAL_TAGS)}, got '{retrieval}'")
    if score_mode and not reasoning:
        raise ValueError("SCoRE examples carry a rationale: they need reasoning=True (use --score-mode none for direct ICL).")
    if include_contexts and image_in_context and num_rag_examples > 0:
        from vlmsa.inference.factories import max_images_per_prompt  # lazy: factories pulls the providers
        for model in models:
            limit = max_images_per_prompt(model)
            if num_rag_examples + 1 > limit:  # examples + the target; vLLM would reject EVERY prompt of the job
                raise ValueError(
                    f"{model}: {num_rag_examples} examples with images + the target = {num_rag_examples + 1} images per prompt, "
                    f"but limit_mm_per_prompt allows {limit} (factories.MODEL_ENGINE_CONFIGS). Use at most {limit - 1} examples "
                    f"with --image-in-context, or --no-image-in-context.")
    explicit = {c for c in dataset_ctx if isinstance(c, str)}
    combined = [tuple(c) for c in dataset_ctx if not isinstance(c, str)]
    atomic = sorted(explicit | {s for c in combined for s in c})

    jobs: List[Job] = []
    for model in models:
        for eval_src in dataset_eval:
            eval_path, _ = splitter.split_by_origin(eval_origin=eval_src, context_origin=None)

            if include_baselines:
                jobs += _baseline_jobs(model, eval_src, eval_path, output_dir, image_tag, image_config)
            if not include_contexts:
                continue

            common = dict(
                model=model, eval_name=eval_src, eval_path=eval_path, num_rag_examples=num_rag_examples,
                score_mode=score_mode, score_iterations=score_iterations, score_temperature=score_temperature,
                include_cot=bool(score_mode), reasoning=reasoning, image_in_context=image_in_context, retrieval=retrieval,
                align_query_context=align_query_context, image_tag=image_tag, image_config=dict(image_config or {}),
            )

            def make(ctx_name: str, **extra) -> Job:
                name = experiment_name(
                    CONTEXT, model, eval_src, ctx_name, num_rag_examples, score_mode, score_iterations,
                    image_in_context, retrieval, align_query_context, reasoning, image_tag,
                )
                out, summ = _paths(output_dir, CONTEXT, name)
                return Job(kind=CONTEXT, exp_name=name, context_name=ctx_name, output_path=out, summary_path=summ,
                           **common, **extra)

            for ctx_src in atomic:  # Stage 1/2 sources (some only feed a combined context)
                raw_path, ctx_name = splitter.get_atomized_context_path(ctx_src, eval_src, align_query_context)
                jobs.append(make(ctx_name, context_path=raw_path, refine_only=ctx_src not in explicit))

            for sources in combined:  # merged contexts: the context path is resolved after Stage 2
                jobs.append(make("_".join(sorted(sources)), context_sources=tuple(sorted(sources)), is_combined=True))

    return jobs


# ----------------------------------------------------------------------------- combined contexts
def get_or_create_combined_context(job: Job, splitter: TaskSplitter) -> Path:
    """Merges the (refined) atomic contexts of a combined job; cached on disk."""
    out_path = splitter.get_combined_context_path(
        job.model_s, job.context_sources, job.score_mode, job.score_iterations,
        job.eval_name, job.align_query_context,
    )
    if out_path.exists() and out_path.stat().st_size > 0:
        logger.info(f"[COMBINED CTX CACHE HIT] {out_path.name}")
        return out_path

    logger.info(f"[COMBINED CTX] Merging {list(job.context_sources)} (eval: {job.eval_name})...")
    # Streamed (one task in memory at a time) and written atomically: parallel jobs never read a half-written pool.
    tmp_path = out_path.with_name(f"{out_path.stem}.tmp.json")
    count = 0
    try:
        with JSONStreamWriter(tmp_path) as writer:
            for src in job.context_sources:
                raw_path, effective = splitter.get_atomized_context_path(src, job.eval_name, job.align_query_context)
                if job.score_mode:
                    source_path = splitter.get_refined_context_path(
                        job.model_s, effective, job.score_mode, job.score_iterations,
                        align_query_context=job.align_query_context,
                    )
                    if not source_path.exists():
                        raise FileNotFoundError(f"[COMBINED CTX] Missing refined context for '{src}': {source_path}")
                else:
                    source_path = raw_path
                for task in JSONStreamWriter.iter_json_items(source_path):
                    writer.write_item(task)
                    count += 1
        os.replace(tmp_path, out_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    logger.info(f"[COMBINED CTX] Merged {count} tasks into: {out_path}")
    return out_path
