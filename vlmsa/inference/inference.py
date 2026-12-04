"""
Experiment runner.

Evaluates one dataset with one provider: retrieval + payload assembly, chunked batch inference,
incremental checkpointing (resume after interruptions / time-outs) and summary statistics.
"""

from __future__ import annotations

from time import perf_counter
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from tqdm import tqdm

from vlmsa.inference.checkpoint import CheckpointManager, HPCGracefulShutdown
from vlmsa.inference.payload_builder import prepare_task_payload
from vlmsa.inference.providers import BaseVLMProvider
from vlmsa.inference.rag import extract_answer_letter, load_context_pool, retrieve_context_examples
from vlmsa.json_streamer import JSONStreamWriter
from vlmsa.log import logger
from vlmsa.retrieval.embeddings import EmbeddingConfig
from vlmsa.retrieval.index import EMBEDDING_MODES, RETRIEVAL_MODES, RetrievalIndex

UNKNOWN = "UNKNOWN"


# ----------------------------------------------------------------------------- statistics
def _breakdown(results: List[Dict[str, Any]], key: str) -> Dict[str, Dict[str, Any]]:
    groups: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"total": 0, "correct": 0, "unknown": 0})
    for r in results:
        g = groups[r.get(key) or "unspecified"]
        g["total"] += 1
        g["correct"] += bool(r.get("is_correct"))
        g["unknown"] += r.get("prediction_letter") == UNKNOWN
    out = {}
    for name, g in groups.items():
        tot = g["total"]
        out[name] = {
            **g,
            "accuracy_percentage": round(100.0 * g["correct"] / tot, 2),
            "unknown_rate_percentage": round(100.0 * g["unknown"] / tot, 2),
        }
    return out


def compute_summary_statistics(results: List[Dict[str, Any]], total_eval_tasks: int) -> Dict[str, Any]:
    """Aggregated and per-question-type / per-source statistics.

    Accuracy and unknown rate are computed over ``total_eval_tasks`` (an interrupted run is penalised, not
    inflated); ``completed_tasks`` / ``is_complete`` tell partial summaries apart. Throughput and elapsed time
    are filled in by ``CheckpointManager.save_summary``.
    """
    n_done = len(results)
    correct = sum(1 for r in results if r.get("is_correct"))
    unknown = sum(1 for r in results if r.get("prediction_letter") == UNKNOWN)
    truncated = sum(1 for r in results if r.get("truncated"))
    too_long = sum(1 for r in results if r.get("prompt_too_long"))
    ptoks = sorted(r["prompt_tokens"] for r in results if r.get("prompt_tokens"))  # measured by the engine (images included)
    valid = n_done - unknown
    pct = lambda num, den: round(100.0 * num / den, 2) if den else 0.0  # noqa: E731
    return {
        "correct_count": correct,
        "unknown_count": unknown,
        "truncated_count": truncated,
        "truncated_rate_percentage": pct(truncated, n_done),
        "prompt_too_long_count": too_long,
        "prompt_rejected_reasons": {k: sum(1 for r in results if r.get("reject_reason") == k) for k in ("context", "images")},
        "prompt_tokens_mean": round(sum(ptoks) / len(ptoks), 1) if ptoks else None,
        "prompt_tokens_p95": ptoks[min(len(ptoks) - 1, int(0.95 * len(ptoks)))] if ptoks else None,
        "prompt_tokens_max": ptoks[-1] if ptoks else None,
        "completed_tasks": n_done,
        "is_complete": total_eval_tasks > 0 and n_done >= total_eval_tasks,
        "accuracy_percentage": pct(correct, total_eval_tasks),
        "unknown_rate_percentage": pct(unknown, total_eval_tasks),
        "accuracy_valid_only_percentage": pct(correct, valid),
        "breakdown_by_question_type": _breakdown(results, "question_type"),
        "breakdown_by_source": _breakdown(results, "source"),
    }


# ----------------------------------------------------------------------------- phases
def _build_payloads(
    tasks: List[Dict[str, Any]],
    context_pool_path: Optional[Path],
    num_rag_examples: int,
    retrieval: str,
    seed: int,
    system_prompt: Optional[str],
    include_cot: bool,
    image_in_context: bool,
    embedding_cfg: Optional[EmbeddingConfig] = None,
    reasoning: Optional[bool] = None,
) -> List[Dict[str, Any]]:
    """Retrieval + payload assembly in a single pass over the remaining tasks.

    ``retrieval``: "random" | "tags" (Jaccard of the LLM tags) | "text" (cosine of question embeddings) |
    "image" (cosine of image embeddings). The embedding modes only change the similarity signal.
    """
    use_context = num_rag_examples > 0
    if use_context and (context_pool_path is None or not context_pool_path.exists()):
        # Never degrade silently to zero-shot under the name of a RAG experiment.
        raise FileNotFoundError(f"Context pool required for {num_rag_examples}-shot RAG but not found: {context_pool_path}")

    pool = load_context_pool(context_pool_path) if use_context else None
    index = None
    if not use_context:
        logger.info("No context requested: running without in-context examples.")
    elif retrieval in EMBEDDING_MODES:
        index = RetrievalIndex(retrieval, pool, embedding_cfg or EmbeddingConfig())  # EmbeddingMissing -> setup not run
        logger.info(f"Retrieval by {retrieval} embeddings ({index.store.model_name}) over {len(pool)} context item(s).")

    payloads = []
    for task in tqdm(tasks, desc="Preparing payloads", unit="task"):
        candidates, metadata = (
            retrieve_context_examples(
                target_task=task, context_pool=pool, num_examples=num_rag_examples,
                random_selection=(retrieval == "random"), seed=seed,
                similarity=index.scores(task) if index is not None else None, similarity_kind=retrieval,
            )
            if use_context
            else (None, {})
        )
        payloads.append(
            prepare_task_payload(
                task=task, context_pool_indexed=candidates, num_rag_examples=num_rag_examples,
                system_prompt=system_prompt, include_cot=include_cot, image_in_context=image_in_context,
                retrieval_metadata=metadata, reasoning=reasoning,
            )
        )
    return payloads


def _result_record(payload: Dict[str, Any], raw_response: str) -> Dict[str, Any]:
    task = payload["task"]
    truncated = bool(getattr(raw_response, "truncated", False))
    # A cut-off generation has no reliable final answer (a letter picked from half a rationale is noise): it counts
    # as UNKNOWN and is reported in the summary, the fix is a larger max_tokens, not a guess.
    too_long = bool(getattr(raw_response, "prompt_too_long", False))  # rejected by the engine (context / images): never ran
    prompt_tokens = getattr(raw_response, "prompt_tokens", None)
    prediction = UNKNOWN if (truncated or too_long) else extract_answer_letter(raw_response, options=task.get("options", None))
    ground_truth = task.get("answer_letter") or task.get("answer")
    return {
        "task_id": task.get("task_id"),
        "source": task.get("source"),
        "task_tags": task.get("task_tags"),
        "question_type": task.get("question_type"),
        "ground_truth": ground_truth,
        "options": task.get("options", {}),
        "image_paths": payload["image_paths"],
        "prediction_raw": raw_response,
        "prediction_letter": prediction,
        "truncated": truncated,
        "prompt_too_long": too_long,
        "reject_reason": getattr(raw_response, "reject_reason", None),
        "prompt_tokens": prompt_tokens,
        "is_correct": prediction == ground_truth,
        "context_used_ids": payload.get("context_used_ids", []),
        "retrieval_metadata": payload.get("retrieval_metadata", {}),
        "prompt_text": payload["prompt"],
    }


def _infer(
    payloads: List[Dict[str, Any]],
    provider: BaseVLMProvider,
    checkpoint: CheckpointManager,
    shutdown: HPCGracefulShutdown,
    exp_name: str,
    chunk_size: int,
    max_workers: int,
    keep_in_memory: bool,
) -> List[Dict[str, Any]]:
    """Chunked inference; every record is flushed to disk as soon as its chunk completes."""
    new_results: List[Dict[str, Any]] = []
    checkpoint.open_writer()
    try:
        for start in tqdm(range(0, len(payloads), chunk_size), desc=f"Evaluating [{exp_name}]", unit="chunk"):
            if shutdown.shutdown_requested:
                logger.warning(f"Interruption caught: pausing [{exp_name}] at task {start}/{len(payloads)}.")
                break
            chunk = payloads[start : start + chunk_size]
            for payload, raw in zip(chunk, provider.predict_batch(chunk, max_workers=max_workers)):
                record = _result_record(payload, raw)
                if keep_in_memory:
                    new_results.append(record)
                else:
                    checkpoint.save_record(record)
    finally:
        checkpoint.close()
    return new_results


def _derive_summary_path(out_file: Optional[Path]) -> Optional[Path]:
    if out_file is None:
        return None
    name = out_file.name
    stem = name[len("results_"):-len(".jsonl")] if name.startswith("results_") and name.endswith(".jsonl") else out_file.stem
    base = out_file.parent.parent if out_file.parent.name == "results" else out_file.parent
    return base / f"summary_{stem}.json"


# ----------------------------------------------------------------------------- public API
def run_experiment(
    eval_tasks_path: Union[str, Path],
    provider: BaseVLMProvider,
    context_pool_path: Optional[Union[str, Path]] = None,
    num_rag_examples: int = 1,
    exp_name: str = "baseline",
    system_prompt: Optional[str] = None,
    output_results_path: Optional[Union[str, Path]] = None,
    max_workers: int = 1,
    chunk_size: int = 512,
    include_cot: bool = False,
    image_in_context: bool = False,
    score_mode: Optional[str] = None,
    score_iterations: Optional[int] = 0,
    eval_name: Optional[str] = None,
    ctx_name: Optional[str] = None,
    retrieval: Optional[str] = None,
    embedding_cfg: Optional[EmbeddingConfig] = None,
    reasoning: Optional[bool] = None,
    summary_path: Optional[Union[str, Path]] = None,
    seed: int = 0,
    eval_temperature: Optional[float] = None,
    extra_summary: Optional[Dict[str, Any]] = None,
    shutdown: Optional[HPCGracefulShutdown] = None,
) -> Dict[str, Any]:
    """Runs (or resumes, or cache-hits) one experiment and returns its summary dict.

    The summary file is written exactly once, here, through the checkpoint manager.
    """
    if reasoning is None:  # default: reasoning whenever CoT is requested or examples are given
        reasoning = bool(include_cot or num_rag_examples > 0)
    retrieval = retrieval or "tags"
    if retrieval not in RETRIEVAL_MODES:
        raise ValueError(f"retrieval must be one of {RETRIEVAL_MODES}, got '{retrieval}'")
    t_wall = perf_counter()
    load0 = getattr(provider, "load_seconds", 0.0)  # model load time is excluded from the elapsed time (0 if not lazy)
    eval_path = Path(eval_tasks_path)
    ctx_path = Path(context_pool_path) if context_pool_path else None
    out_file = Path(output_results_path) if output_results_path else None
    shutdown = shutdown or HPCGracefulShutdown()
    checkpoint = CheckpointManager(out_file, summary_file=summary_path or _derive_summary_path(out_file))

    all_tasks = list(JSONStreamWriter.iter_json_items(eval_path))
    total = len(all_tasks)

    # prompt_type: "reasoning" = the target is asked to reason, "direct" = option letter only (see rag.build_prompt)
    meta = {
        "experiment_name": exp_name,
        "model_name": getattr(provider, "model_name", "unknown"),
        "eval_dataset": eval_name,
        "context_dataset": ctx_name,
        "num_rag_examples": num_rag_examples,
        "retrieval": retrieval,
        "random_selection": retrieval == "random",
        "image_in_context": image_in_context,
        "include_cot": include_cot,
        "reasoning": reasoning,
        "prompt_type": "reasoning" if reasoning else "direct",
        "score_mode": score_mode,
        "score_iterations": score_iterations,
        "eval_temperature": eval_temperature,
        "total_eval_tasks": total,
        "results_path": str(out_file) if out_file else None,
        **(extra_summary or {}),
    }

    if total == 0:
        logger.warning(f"No tasks found in evaluation file: {eval_path}")
        return {**meta, "accuracy_percentage": 0.0, "unknown_rate_percentage": 0.0, "elapsed_time_seconds": 0.0}

    # --- cache hit: everything already on disk, the model is never touched
    if checkpoint.is_complete(total):
        logger.info(f"Skipping [{exp_name}]: all {total} tasks already completed in '{out_file}'.")
        stats = compute_summary_statistics(checkpoint.existing_results, total)
        return {**meta, **checkpoint.save_summary({**meta, **stats}, current_run_elapsed=0.0)}

    remaining = [t for t in all_tasks if t.get("task_id") not in checkpoint.completed_ids]
    logger.info(
        f"Running [{exp_name}] | model: {meta['model_name']} | shots: {num_rag_examples} | "
        f"remaining: {len(remaining)}/{total}"
    )

    payloads = _build_payloads(
        remaining, ctx_path, num_rag_examples, retrieval, seed, system_prompt, include_cot, image_in_context,
        embedding_cfg, reasoning,
    )
    new_results = _infer(
        payloads, provider, checkpoint, shutdown, exp_name, chunk_size, max_workers, keep_in_memory=out_file is None
    )

    results = checkpoint.existing_results + new_results
    stats = compute_summary_statistics(results, total)
    if stats["truncated_count"]:
        logger.warning(
            f"[{exp_name}] {stats['truncated_count']} generations hit max_tokens ({stats['truncated_rate_percentage']}%): "
            f"counted as UNKNOWN. Raise max_tokens (and check max_model_len) before trusting this accuracy."
        )
    if stats["prompt_too_long_count"]:
        why = stats["prompt_rejected_reasons"]
        logger.warning(
            f"[{exp_name}] {stats['prompt_too_long_count']} prompt(s) were rejected by the engine and NOT run "
            f"(counted as UNKNOWN): {why['context']} longer than max_model_len (longest seen {stats['prompt_tokens_max']} tokens), "
            f"{why['images']} with more images than limit_mm_per_prompt. Use fewer examples or a lower image budget "
            f"(images.max_pixels / context_max_pixels), or raise max_model_len / limit_mm_per_prompt (factories.py)."
        )
    load_s = getattr(provider, "load_seconds", 0.0) - load0
    run_s = max(perf_counter() - t_wall - load_s, 1e-3)  # must be > 0: save_summary treats <= 0 as a cache hit
    final = checkpoint.save_summary({**meta, **stats, "model_load_seconds": round(load_s, 2)}, current_run_elapsed=run_s)

    logger.info(
        f"{'Completed' if stats['is_complete'] else 'PAUSED'} [{exp_name}] in {final['elapsed_time_seconds']}s -> "
        f"accuracy {stats['accuracy_percentage']}% ({stats['correct_count']}/{total}) | "
        f"unknown {stats['unknown_rate_percentage']}% | valid-only {stats['accuracy_valid_only_percentage']}%"
    )
    return {**meta, **final, "results": results if out_file is None else None}
