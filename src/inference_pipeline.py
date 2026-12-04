"""
SCoRE VLM inference pipeline (entry point).

Run modes:

    --only-setup   tagging + physical split + query/context alignment + embeddings + the two baselines
    --only-refine  Stage 1 (SCoRE refinement) + Stage 2 (combined contexts), no evaluation
    (default)      Stages 1-3 for ONE SCoRE configuration

Stages:

    Stage 1  SCoRE refinement of the context pools (per generative model, GPU)
    Stage 2  merge of atomic context pools into combined pools (CPU)
    Stage 3  RAG evaluation of the target models

The shared, expensive artifacts (tagging, split, alignment, embeddings, baselines) are produced ONLY by
``--only-setup``. Every other run just verifies that they exist and fails fast if they are missing, so that many
runs with different configurations can be launched in parallel without racing on the same files
(``--build-missing`` lets a single run build them anyway).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv(), override=True)
# Models must be downloaded beforehand (src/download_models.py): inference never touches the network.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

from vlmsa.inference.debug_tools import run_test_image_pipeline  # noqa: E402
from vlmsa.inference.experiment_builder import build_experiment_matrix  # noqa: E402
from vlmsa.inference.factories import cross_modal_provider_factory, generative_provider_factory  # noqa: E402
from vlmsa.inference.image_config import ENV_VAR as IMAGE_CONFIG_ENV, ImageConfig  # noqa: E402
from vlmsa.inference.setup_stage import (  # noqa: E402
    SetupArtifactMissing, alignment_pairs, ensure_alignment, ensure_embedding_cache, ensure_split_tasks, ensure_tagged,
)
from vlmsa.inference.stages import combine_stage, evaluate_stage, refine_stage  # noqa: E402
from vlmsa.log import logger  # noqa: E402
from vlmsa.retrieval.embeddings import EmbeddingConfig  # noqa: E402
from vlmsa.retrieval.index import EMBEDDING_MODES, RETRIEVAL_MODES  # noqa: E402
from vlmsa.splitter.physical_split import val_style_source  # noqa: E402
from vlmsa.splitter.splitter import TaskSplitter  # noqa: E402

N_WORKERS = int(os.environ.get("N_WORKERS", 4))


# ============================================================================
# Configuration: inference_config.json defaults, overridden by the CLI
# ============================================================================
@dataclass(frozen=True)
class RunConfig:
    num_rag_examples: int
    score_mode: Optional[str]
    score_iterations: int
    score_temperature: float
    image_in_context: bool
    images: ImageConfig            # pixel budgets of the target / context images (see image_config.py)
    retrieval: str                 # random | tags | text | image
    reasoning: bool                # target asked to reason (False: option letter only); False needs score_mode None
    embedding_cfg: EmbeddingConfig
    align_query_context: bool
    eval_temperature: float
    seed: int
    nested_k: bool
    refine_chunk: int
    parallel_sampling: bool
    restart_provider_each_pool: bool
    provider_restart_rss_gib: float


def _pick(cli_value: Any, config_value: Any) -> Any:
    """The CLI value wins when it was given."""
    return config_value if cli_value is None else cli_value


def _resolve_images(args: argparse.Namespace, config: Dict[str, Any]) -> ImageConfig:
    """inference_config.json ``images`` + --image-max-pixels / --context-image-max-pixels (0 = same budget as the target)."""
    cfg = ImageConfig.from_dict(config.get("images"))
    over: Dict[str, Any] = {}
    if args.image_max_pixels is not None:
        over["max_pixels"] = args.image_max_pixels
    if args.context_image_max_pixels is not None:
        over["context_max_pixels"] = args.context_image_max_pixels or None
    return replace(cfg, **over) if over else cfg


def _resolve_score_mode(args: argparse.Namespace, config: Dict[str, Any]) -> Optional[str]:
    """``--score-mode none`` = plain solved-question examples (no SCoRE refinement), whatever the config file says."""
    mode = _pick(args.score_mode, config.get("SCORE_MODE"))
    return None if mode is None or str(mode).strip().lower() in ("none", "null", "") else mode


def build_run_config(config: Dict[str, Any], args: argparse.Namespace) -> RunConfig:
    score_mode = _resolve_score_mode(args, config)
    return RunConfig(
        num_rag_examples=_pick(args.num_rag_examples, config.get("NUM_RAG_EXAMPLES", 1)),
        score_mode=score_mode,
        score_iterations=0 if score_mode is None else _pick(args.score_iterations, config.get("SCORE_ITERATIONS", 0)),
        score_temperature=config.get("SCORE_TEMPERATURE", 0.7),
        image_in_context=_pick(args.image_in_context, config.get("IMAGE_IN_CONTEXT", False)),
        images=_resolve_images(args, config),
        retrieval=_pick(args.retrieval, config.get("RETRIEVAL", "tags")),
        reasoning=bool(_pick(args.reasoning, config.get("REASONING", True))),
        embedding_cfg=EmbeddingConfig.from_dict(config.get("embeddings")),
        align_query_context=bool(_pick(args.align_query_context, config.get("ALIGN_QUERY_CONTEXT", False))),
        eval_temperature=_pick(args.eval_temperature, config.get("EVAL_TEMPERATURE", 0.0)),
        seed=config.get("RANDOM_SEED", 42),
        nested_k=_pick(args.nested_k, config.get("NESTED_K", False)),
        refine_chunk=_pick(args.refine_chunk, config.get("REFINE_CHUNK_COMPLETIONS", 512)),
        parallel_sampling=_pick(args.parallel_sampling, config.get("PARALLEL_SAMPLING", True)),
        restart_provider_each_pool=bool(_pick(
            args.restart_provider_each_pool, config.get("RESTART_PROVIDER_EACH_POOL", False)
        )),
        provider_restart_rss_gib=float(_pick(
            args.provider_restart_rss_gib, config.get("PROVIDER_RESTART_RSS_GIB", 0.0)
        )),
    )


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SCoRE VLM inference pipeline")
    b = argparse.BooleanOptionalAction
    p.add_argument("--config", type=str, default=None, help="Configuration file (default: src/inference_config.json)")
    p.add_argument("--only-setup", action="store_true", help="Tagging, split, alignment, embeddings and the two baselines, then exit")
    p.add_argument("--only-refine", action="store_true", help="SCoRE refinement only (no evaluation)")
    p.add_argument("--test-image", action="store_true", help="Check that the models can see the images")
    p.add_argument("--debug", action="store_true", help="Debug logging")
    p.add_argument("--build-missing", action="store_true",
                   help="Allow this run to build tagging/split/alignment/embeddings if missing (default: only --only-setup builds them)")
    p.add_argument("--include-baselines", action="store_true", help="Also run the baselines in a non-setup run")
    # SCoRE configuration
    p.add_argument("--score-mode", type=str, default=None,
                   help="SCoRE mode: GT-Guided | No-GT | none (examples = plain solved questions, no rationale)")
    p.add_argument("--score-iterations", type=int, default=None, help="K: reasoning samples per context item")
    p.add_argument("--num-rag-examples", type=int, default=None, help="Number of in-context examples per prompt")
    p.add_argument("--reasoning", action=b, default=None,
                   help="Ask the target to reason step by step (default) or, with --no-reasoning, to answer with the option "
                        "letter only. --no-reasoning requires --score-mode none (SCoRE examples carry a rationale)")
    p.add_argument("--image-in-context", action=b, default=None, help="Show the images of the in-context examples too")
    p.add_argument("--image-max-pixels", type=int, default=None,
                   help="Pixel budget of the TARGET image (aspect ratio kept, never up-scaled). E.g. 200704 = 448x448")
    p.add_argument("--context-image-max-pixels", type=int, default=None,
                   help="Pixel budget of the images shown in the examples (0 = same as the target)")
    p.add_argument("--retrieval", choices=RETRIEVAL_MODES, default=None,
                   help="How in-context examples are picked: random | tags (Jaccard of LLM tags) | "
                        "text (question embeddings) | image (image embeddings)")
    p.add_argument("--align-query-context", action=b, default=None, help="Use contexts re-styled to the eval dataset")
    p.add_argument("--nested-k", action=b, default=None,
                   help="Derive K samples from an existing larger-K cache (K>1 only) instead of regenerating")
    p.add_argument("--refine-chunk", type=int, default=None,
                   help="Max completions in flight per engine call during refinement (items per call = chunk // K); lower it to cut memory")
    p.add_argument("--parallel-sampling", action=b, default=None,
                   help="vLLM n=K parallel sampling (default on); --no-parallel-sampling sends K independent copies")
    p.add_argument("--eval-temperature", type=float, default=None, help="Sampling temperature of Stage 3 (default 0.0)")
    p.add_argument(
        "--restart-provider-each-pool", action=b, default=None,
        help="Restart the inference provider after every pool/experiment. Overrides RESTART_PROVIDER_EACH_POOL in the config file.",
    )
    p.add_argument(
        "--provider-restart-rss-gib", type=float, default=None,
        help=("Restart the inference provider after a pool/experiment when the measured host memory reaches this "
              "threshold in GiB; 0 disables it. Overrides PROVIDER_RESTART_RSS_GIB in the config file."),
    )
    return p.parse_args(argv)


def load_config(path: Optional[str] = None) -> Dict[str, Any]:
    config_path = Path(path) if path else Path(__file__).parent.resolve() / "inference_config.json"
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


# ============================================================================
# Pipeline
# ============================================================================
def run_category(
    label: str, models: List[str], provider_factory, dataset_eval: List[str], dataset_ctx: list,
    run: RunConfig, output_dir: Path, splitter: TaskSplitter,
    only_setup: bool, only_refine: bool, include_baselines: bool, build_pools: bool,
) -> bool:
    """Builds the job matrix for one model category and runs the stages. Returns False on any failure."""
    if not models:
        logger.info(f"No models configured under '{label}'. Skipping.")
        return True

    jobs = build_experiment_matrix(
        models=models, dataset_eval=dataset_eval, dataset_ctx=[] if only_setup else dataset_ctx,
        num_rag_examples=run.num_rag_examples, output_dir=output_dir, splitter=splitter,
        score_mode=run.score_mode, score_iterations=run.score_iterations, score_temperature=run.score_temperature,
        image_in_context=run.image_in_context, retrieval=run.retrieval, reasoning=run.reasoning,
        image_tag=run.images.tag(), image_config=run.images.canonical(),
        align_query_context=run.align_query_context,
        include_baselines=only_setup or include_baselines, include_contexts=not only_setup,
    )
    n_expected = len(jobs)

    jobs = refine_stage(
        jobs, models, splitter, provider_factory, nested_k=run.nested_k,
        chunk_completions=run.refine_chunk, build_missing=build_pools,
        restart_provider_each_pool=run.restart_provider_each_pool,
        provider_restart_rss_gib=run.provider_restart_rss_gib,
    )
    jobs = combine_stage(jobs, splitter)
    ok = len(jobs) == n_expected  # a dropped job means that one of its stages failed

    if only_refine:
        logger.info("[PIPELINE] --only-refine: stopping before evaluation.")
        return ok
    return evaluate_stage(
        jobs, models, label, provider_factory, N_WORKERS, run.eval_temperature, run.seed, run.embedding_cfg,
        restart_provider_each_pool=run.restart_provider_each_pool, provider_restart_rss_gib=run.provider_restart_rss_gib,
    ) and ok


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if args.debug:
        logger.setLevel(logging.DEBUG)
        for handler in logger.handlers:
            handler.setLevel(logging.DEBUG)

    config = load_config(args.config)
    run = build_run_config(config, args)
    if run.score_mode and not run.reasoning:
        logger.error("--no-reasoning is incompatible with SCoRE (its examples carry a rationale). "
                     "For direct in-context learning pass `--no-reasoning --score-mode none`.")
        return 2
    output_dir = Path(config.get("output_dir", "data/output"))
    output_dir.mkdir(parents=True, exist_ok=True)

    models_cfg = config.get("models", {})
    if isinstance(models_cfg, dict):
        generative, cross_modal = models_cfg.get("generative", []), models_cfg.get("cross_modal", [])
        support_model = (models_cfg.get("support") or [None])[0]
    else:
        generative, cross_modal, support_model = models_cfg, [], None

    # Both settings are read from the environment by the provider factories in the spawned worker processes.
    os.environ["VLMSA_PARALLEL_SAMPLING"] = "1" if run.parallel_sampling else "0"
    os.environ[IMAGE_CONFIG_ENV] = run.images.to_env()
    logger.info(f"[PIPELINE] Images: {run.images.canonical()} | tag: {run.images.tag()}")
    splitter = TaskSplitter(seed=run.seed)
    # Refined pools and raw-K caches depend on the image resolution (SCoRE rationales are generated looking at the images).
    splitter.image_tag = run.images.tag()

    if args.test_image:
        run_test_image_pipeline(generative, generative_provider_factory, splitter.tasks_path, "Generative", n_images=8)
        run_test_image_pipeline(cross_modal, cross_modal_provider_factory, splitter.tasks_path, "Cross-Modal")
        return 0

    # ---- shared artifacts: built by --only-setup (or --build-missing), only verified by every other run
    allow_build = args.only_setup or args.build_missing
    try:
        ensure_tagged(splitter, support_model, allow_build)
        # X -> X_train / X_val / X_test for the datasets listed in config["splits"] (eval = *_test, context = *_train)
        ensure_split_tasks(splitter, config.get("splits", {}), run.seed, allow_build)
        all_sources = splitter.get_all_sources()
        dataset_eval = config.get("dataset_eval", []) or sorted(all_sources)
        dataset_ctx = config.get("dataset_ctx", []) or sorted(all_sources)
        logger.info(f"[SETUP] Sources: {sorted(all_sources)} | eval: {dataset_eval} | ctx: {dataset_ctx}")

        # The setup aligns by default (unless --no-align-query-context), so that later runs only have to find the files.
        align = run.align_query_context or (args.only_setup and args.align_query_context is not False)
        if align and support_model:
            ensure_alignment(
                splitter, support_model, alignment_pairs(dataset_eval, dataset_ctx, splitter), allow_build,
                style_source=lambda e: val_style_source(e, all_sources),
            )

        # Question/image embeddings for the "text" / "image" retrieval modes. Built after the alignment, because the
        # aligned contexts restyle the questions and must be embedded too.
        if args.only_setup or run.retrieval in EMBEDDING_MODES:
            ensure_embedding_cache(splitter, run.embedding_cfg, alignment_pairs(dataset_eval, dataset_ctx, splitter), allow_build)
    except SetupArtifactMissing as err:
        logger.error(f"[SETUP] {err}")
        return 2

    common = dict(
        dataset_eval=dataset_eval, dataset_ctx=dataset_ctx, run=run, output_dir=output_dir, splitter=splitter,
        only_setup=args.only_setup, only_refine=args.only_refine, include_baselines=args.include_baselines,
        build_pools=args.only_refine or args.build_missing,  # evaluation runs only consume the refined pools
    )
    ok = run_category("Generative", generative, generative_provider_factory, **common)
    ok = run_category("Cross-Modal", cross_modal, cross_modal_provider_factory, **common) and ok

    logger.info(f"Pipeline {'completed successfully' if ok else 'finished WITH FAILURES'}. Results in: {output_dir}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
