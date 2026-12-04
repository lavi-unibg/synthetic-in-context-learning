"""
Pipeline stages (all heavy work runs in isolated spawn processes so GPU memory is released between models).

    Stage 1  refine_stage    SCoRE refinement of atomic context pools   (one process per model)
    Stage 2  combine_stage   merge of atomic contexts into combined pools (CPU only)
    Stage 3  evaluate_stage  RAG evaluation and baselines               (one process per model)

Every stage is a pure function ``jobs -> jobs``: it never mutates a job, it returns copies whose
``context_path`` points at the next version of the context. Stages are fail-closed: a job whose context
could not be produced is dropped, never evaluated against an older/unrefined context under a SCoRE name.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import queue as queue_module
from time import perf_counter
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from vlmsa.inference.checkpoint import HPCGracefulShutdown
from vlmsa.inference.experiment_builder import Job, get_or_create_combined_context
from vlmsa.inference.inference import run_experiment
from vlmsa.inference.memlog import log_memory
from vlmsa.inference.score_refiner import SCoRERefiner
from vlmsa.retrieval.embeddings import EmbeddingConfig
from vlmsa.log import logger
from vlmsa.splitter.splitter import TaskSplitter

ProviderFactory = Callable[[str], Any]


# ============================================================================
# Infrastructure: isolated execution and lazy model loading
# ============================================================================
def _isolated_entry(target: Callable, kwargs: Dict[str, Any], out: "mp.Queue") -> None:
    os.environ["VLLM_ALLOW_LONG_MAX_MODEL_LEN"] = "1"
    try:
        out.put(("ok", target(**kwargs)))
    except BaseException:  # report to the parent, then fail with a non-zero exit code
        out.put(("error", traceback.format_exc()))
        raise


def run_isolated(target: Callable, **kwargs: Any) -> Tuple[bool, Any]:
    """Runs ``target(**kwargs)`` in a spawn process. Returns ``(success, result_or_traceback)``.

    The result queue is drained while the child is alive (joining first can deadlock on large payloads).
    """
    ctx = mp.get_context("spawn")
    out: "mp.Queue" = ctx.Queue()
    proc = ctx.Process(target=_isolated_entry, args=(target, kwargs, out))
    proc.start()
    message: Optional[Tuple[str, Any]] = None
    while proc.is_alive() or message is None:
        try:
            message = out.get(timeout=1.0)
            break
        except queue_module.Empty:
            if not proc.is_alive():
                break
    proc.join()
    if proc.exitcode == 0 and message and message[0] == "ok":
        return True, message[1]
    detail = message[1] if message else f"exit code {proc.exitcode}"
    logger.error(f"[ISOLATED PROCESS FAILED] {getattr(target, '__name__', target)}: {detail}")
    return False, detail


class LazyProvider:
    """Lazily loads a provider and decides whether it can be reused between pools.

    Memory measurement lives in ``memlog.py``; callers only need to call ``reuse()``
    after finishing a pool. The default is to retain the provider indefinitely.
    """

    def __init__(
        self, factory: ProviderFactory, model: str, temperature: Optional[float] = None,
        restart_each_pool: bool = False, restart_rss_gib: float = 0.0,
    ):
        self._factory, self.model_name, self._temperature = factory, model, temperature
        self._provider: Any = None
        self.restart_each_pool = bool(restart_each_pool)
        self.restart_rss_gib = max(0.0, float(restart_rss_gib))
        self.load_seconds = 0.0  # cumulative model load time (excluded from the experiment timing)

    def _get(self) -> Any:
        if self._provider is None:
            logger.info(f"[PROVIDER] Loading model '{self.model_name}'...")
            t0 = perf_counter()
            self._provider = self._factory(self.model_name)
            if self._temperature is not None:
                try:
                    self._provider.set_temperature(self._temperature)
                except Exception as err:  # e.g. providers without sampling temperature
                    logger.debug(f"set_temperature skipped: {err}")
            self.load_seconds += perf_counter() - t0
        return self._provider

    def predict_batch(self, payloads: List[Dict[str, Any]], max_workers: int = 1) -> List[str]:
        return self._get().predict_batch(payloads, max_workers=max_workers)

    def predict_batch_n(self, payloads: List[Dict[str, Any]], n: int, max_workers: int = 1) -> List[List[str]]:
        return self._get().predict_batch_n(payloads, n=n, max_workers=max_workers)

    def predict_task(self, payload: Dict[str, Any]) -> str:
        return self._get().predict_task(payload)

    def predict(self, prompt: str, image_paths: List[str], system_prompt: Optional[str] = None) -> str:
        return self._get().predict(prompt=prompt, image_paths=image_paths, system_prompt=system_prompt)

    def get_temperature(self) -> float:
        return self._get().get_temperature()

    def set_temperature(self, temperature: float) -> None:
        self._get().set_temperature(temperature)

    def reuse(self) -> bool:
        """Keep the loaded provider for the next pool, or recycle it according to policy.

        Returns ``True`` when the provider remains available for reuse and ``False``
        when it was closed. No provider is loaded just to make this decision.
        """
        if self._provider is None:
            logger.info(f"[PROVIDER] '{self.model_name}' was not loaded; nothing to recycle.")
            return True

        # Imported here to keep the memory-policy dependency local to this method.
        from vlmsa.inference.memlog import provider_reuse_memory_gib

        measured, source = provider_reuse_memory_gib()
        threshold_hit = self.restart_rss_gib > 0 and measured >= self.restart_rss_gib
        should_restart = self.restart_each_pool or threshold_hit
        if not should_restart:
            logger.info(
                f"[PROVIDER] Reusing '{self.model_name}' for next pool "
                f"(memory={measured:.2f} GiB from {source}; "
                f"restart threshold={self.restart_rss_gib:.2f} GiB)."
            )
            return True

        reason = (
            "restart-each-pool" if self.restart_each_pool
            else f"memory threshold ({measured:.2f} GiB >= {self.restart_rss_gib:.2f} GiB; source={source})"
        )
        logger.info(f"[PROVIDER] Recycling '{self.model_name}' ({reason}).")
        self.cleanup()

        # Best-effort host heap release after provider references have been dropped.
        import gc
        gc.collect()
        try:
            import ctypes
            trim = getattr(ctypes.CDLL("libc.so.6"), "malloc_trim", None)
            if trim is not None:
                trim(0)
        except (OSError, AttributeError):
            pass
        log_memory(f"provider recycled: {self.model_name}")
        return False

    def cleanup(self) -> None:
        provider, self._provider = self._provider, None
        if provider is not None:
            try:
                provider.cleanup()
            except Exception as err:
                logger.debug(f"Provider cleanup skipped: {err}")

    def __enter__(self) -> "LazyProvider":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.cleanup()


# ============================================================================
# Stage 1: SCoRE refinement
# ============================================================================
@dataclass(frozen=True)
class RefineTask:
    raw_context_path: Path
    refined_path: Path
    raw_cache_path: Path
    mode: str
    iterations: int
    temperature: float
    model_s: str
    context_name: str
    chunk_completions: int = 512


def _refinement_worker(
    model: str,
    tasks: List[RefineTask],
    provider_factory: ProviderFactory,
    nested_k: bool,
    restart_provider_each_pool: bool = False,
    provider_restart_rss_gib: float = 0.0,
) -> List[str]:
    """Refine pools while reusing the provider unless a configured restart condition is met.

    ``restart_provider_each_pool`` forces cleanup after every pool. Otherwise, when
    ``provider_restart_rss_gib > 0``, cleanup is triggered after a pool if the observed
    memory usage reaches the threshold. The threshold uses cgroup usage (the memory limit
    enforced on the job/container) when available, otherwise this process tree's RSS.
    """
    done: List[str] = []
    with LazyProvider(
        provider_factory, model, restart_each_pool=restart_provider_each_pool,
        restart_rss_gib=provider_restart_rss_gib,
    ) as provider:
        for t in tasks:
            log_memory(f"before pool: {t.refined_path.name}")
            refiner = SCoRERefiner(provider=provider, mode=t.mode, iterations=t.iterations, nested_k=nested_k,
                                   chunk_completions=t.chunk_completions)
            path = refiner.prepare_context_pool(
                raw_context_path=t.raw_context_path, output_path=t.refined_path, temperature=t.temperature,
                model_name=t.model_s, dataset_name=t.context_name, raw_cache_path=t.raw_cache_path,
            )
            done.append(str(path))
            del refiner

            log_memory(f"pool done: {t.refined_path.name}")
            provider.reuse()
    return done


def refine_stage(
    jobs: List[Job], models: List[str], splitter: TaskSplitter, provider_factory: ProviderFactory, nested_k: bool = False,
    chunk_completions: int = 512, build_missing: bool = True,
    restart_provider_each_pool: bool = False, provider_restart_rss_gib: float = 0.0,
) -> List[Job]:
    """Refines (or finds in cache) the context pool of every refinable job and points the job at it.

    ``build_missing=False`` (evaluation runs): a missing refined pool is an error, never regenerated here, so that
    parallel evaluation runs never each load a model to rebuild the same pool."""
    logger.info("================ [STAGE 1: SCoRE REFINEMENT] ================")
    out: List[Job] = []
    for model in models:
        model_jobs = [j for j in jobs if j.model == model]
        pending: Dict[Path, RefineTask] = {}
        refined_of: Dict[str, Path] = {}

        for job in model_jobs:
            if not job.refinable:
                continue
            refined = splitter.get_refined_context_path(
                job.model_s, job.context_name, job.score_mode, job.score_iterations,
                align_query_context=job.align_query_context,
            )
            refined_of[job.exp_name] = refined
            if refined.exists():
                logger.info(f"[STAGE 1 CACHE HIT] {refined.name}")
            elif not build_missing:
                logger.error(f"[STAGE 1] Refined context missing: {refined.name}. Finish the refinement jobs first "
                             f"(--only-refine) or pass --build-missing. Job '{job.exp_name}' dropped.")
            elif refined not in pending:
                pending[refined] = RefineTask(
                    raw_context_path=job.context_path, refined_path=refined,
                    raw_cache_path=splitter.get_raw_k_cache_path(
                        job.model_s, job.context_name, job.score_iterations, job.align_query_context),
                    mode=job.score_mode, iterations=job.score_iterations, temperature=job.score_temperature,
                    model_s=job.model_s, context_name=job.context_name, chunk_completions=chunk_completions,
                )

        if pending:
            logger.info(f"[STAGE 1] '{model}': {len(pending)} context pool(s) to refine (model loads only if samples are missing).")
            ok, _ = run_isolated(
                _refinement_worker, model=model, tasks=list(pending.values()),
                provider_factory=provider_factory, nested_k=nested_k,
                restart_provider_each_pool=restart_provider_each_pool,
                provider_restart_rss_gib=provider_restart_rss_gib,
            )
            if not ok:
                logger.error(f"[STAGE 1 FAILURE] Refinement failed for '{model}': its SCoRE jobs are dropped.")

        for job in model_jobs:
            if not job.refinable:
                out.append(job)
            elif refined_of[job.exp_name].exists():
                out.append(job.with_context(refined_of[job.exp_name]))
    return out


# ============================================================================
# Stage 2: combined contexts (CPU only)
# ============================================================================
def combine_stage(jobs: List[Job], splitter: TaskSplitter) -> List[Job]:
    out: List[Job] = []
    for job in jobs:
        if not job.is_combined:
            out.append(job)
            continue
        try:
            out.append(job.with_context(get_or_create_combined_context(job, splitter)))
        except FileNotFoundError as err:
            logger.error(f"[COMBINED CTX] {err} -> job '{job.exp_name}' dropped.")
    return out


# ============================================================================
# Stage 3: evaluation
# ============================================================================
def _eval_worker(
    model: str, label: str, jobs: List[Job], provider_factory: ProviderFactory, n_workers: int,
    eval_temperature: float, seed: int, embedding_cfg: Optional[EmbeddingConfig] = None,
    restart_provider_each_pool: bool = False, provider_restart_rss_gib: float = 0.0,
) -> int:
    """Runs jobs sequentially on one lazily-loaded model; returns the number of completed jobs.

    Like the refinement, each job (experiment) ends with ``provider.reuse()``: depending on the policy the engine is kept,
    or recycled so that host memory does not accumulate over the experiments of a model.
    """
    shutdown = HPCGracefulShutdown()
    completed = 0
    with LazyProvider(provider_factory, model, temperature=eval_temperature,
                      restart_each_pool=restart_provider_each_pool, restart_rss_gib=provider_restart_rss_gib) as provider:
        for idx, job in enumerate(jobs, 1):
            if shutdown.shutdown_requested:
                logger.warning("Shutdown requested: remaining jobs are left for the next (resumed) run.")
                break
            logger.info(f"[{label}] job {idx}/{len(jobs)}: {job.exp_name}")
            summary = run_experiment(
                eval_tasks_path=job.eval_path, context_pool_path=job.context_path, provider=provider,
                num_rag_examples=job.num_rag_examples, exp_name=job.exp_name,
                output_results_path=job.output_path, summary_path=job.summary_path,
                max_workers=n_workers, include_cot=job.include_cot, image_in_context=job.image_in_context,
                score_mode=job.score_mode, score_iterations=job.score_iterations,
                eval_name=job.eval_name, ctx_name=job.context_name, retrieval=job.retrieval, embedding_cfg=embedding_cfg,
                reasoning=job.reasoning,
                seed=seed, eval_temperature=eval_temperature, extra_summary=job.summary_meta(), shutdown=shutdown,
            )
            completed += bool(summary.get("is_complete", True))
            log_memory(f"job done: {job.exp_name}")
            if idx < len(jobs):  # after the last job the ``with`` block releases the engine anyway
                provider.reuse()
    return completed


def evaluate_stage(
    jobs: List[Job], models: List[str], label: str, provider_factory: ProviderFactory, n_workers: int,
    eval_temperature: float = 0.0, seed: int = 0, embedding_cfg: Optional[EmbeddingConfig] = None,
    restart_provider_each_pool: bool = False, provider_restart_rss_gib: float = 0.0,
) -> bool:
    """Evaluates all jobs; returns False if any model process failed (used for the exit code)."""
    logger.info("================ [STAGE 3: EVALUATION] ================")
    all_ok = True
    for model in models:
        model_jobs = [j for j in jobs if j.model == model and not j.refine_only]
        if not model_jobs:
            continue
        ok, completed = run_isolated(
            _eval_worker, model=model, label=label, jobs=model_jobs, provider_factory=provider_factory,
            n_workers=n_workers, eval_temperature=eval_temperature, seed=seed, embedding_cfg=embedding_cfg,
            restart_provider_each_pool=restart_provider_each_pool, provider_restart_rss_gib=provider_restart_rss_gib,
        )
        if ok:
            logger.info(f"[SUCCESS] '{model}': {completed}/{len(model_jobs)} job(s) complete.")
        else:
            all_ok = False
            logger.error(f"[FAILURE] Evaluation failed for '{model}'.")
    return all_ok
