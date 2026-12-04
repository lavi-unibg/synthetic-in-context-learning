"""
Support-model passes run once by the setup stage (text-only LLM, no images):

    TaskTagger           attaches ``task_tags`` (taxonomy below) to every task; used by the "tags" retrieval
    QueryContextAligner  rewrites context questions/options in the style of an evaluation dataset

Both run in a spawned subprocess that loads the support model once, so its GPU memory is released on exit.
"""

import json
import multiprocessing as mp
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Type, Union

from vlmsa.inference.providers import BaseVLMProvider
from vlmsa.log import logger

# ============================================================================
# CATEGORIZED TAG TAXONOMY (Category -> Tag Name -> Description)
# ============================================================================
CATEGORIZED_TAGS: Dict[str, Dict[str, str]] = {
    "spatial_geometric": {
        "SPATIAL_2D": (
            "Implicit positional relationships strictly along the 2D X/Y plane without depth. "
            "Trigger words: 'left', 'right', 'above', 'below', 'top', 'bottom'."
        ),
        "SPATIAL_3D": (
            "Implicit positional relationships involving the Z-axis depth, distance, or occlusion. "
            "Trigger words: 'behind', 'in front of', 'closer', 'further', 'occluded', 'depth'."
        ),
        "TOPOLOGICAL_CONTACT": (
            "Spatial contact, adjacency, containment, or overlap. "
            "Trigger words: 'touching', 'inside', 'overlapping', 'connected', 'adjacent'."
        ),
        "ABS_LOCATION": (
            "Absolute coordinates, canonical grid/canvas placement, or fixed camera perspective. "
            "Trigger words: 'located', 'position', 'where is... located'."
        ),
        "INTRINSIC_PERSPECTIVE": (
            "Viewpoint-dependent spatial orientation relative to an observer or oriented object. "
            "Trigger words: 'from X's perspective', 'perspective', 'viewed from', 'facing'."
        ),
        "RELATIVE_POSITION": (
            "Object-centric spatial relations between two or more entities independent of canvas frame. "
            "Trigger words: 'next to', 'between', 'opposite', 'aligned with', 'near', 'surrounded by', 'relative to'."
        ),
        "TRANSLATIONAL_FRAME": (
            "Camera-centric spatial translation onto target object maintaining fixed view axes. "
            "Trigger words: 'translational', 'camera perspective', 'from viewer's view'."
        ),
        "REFLECTIONAL_FRAME": (
            "Mirrored facing perspective where front/back axes invert relative to camera. "
            "Trigger words: 'reflectional', 'facing the camera', 'head-on'."
        ),
    },
    "attributes_comparisons": {
        "NO_ATTRIBUTE_REQUIRED": (
            "Select ONLY when the question does NOT query, filter, or evaluate ANY visual attribute, "
            "color, shape, size, or material composition."
        ),
        "COLOR_LOOKUP": "Direct lookup or identification of object color.",
        "MATERIALS": "Query or identification of object material composition.",
        "OBJECT_IDENTIFICATION": "Verifying presence, detecting existence, or classifying object category.",
        "PROPERTY_LOOKUP": "Identification of generic visual attributes, shape, texture, or pattern.",
        "ATTRIBUTE_MATCHING": "Comparison verifying if objects share identical visual attributes.",
        "METRIC_COMPARISON": "Relative physical dimension or size comparison.",
        "SIMILARITY_LOOKUP": "Assessing visual likeness or structural similarity.",
        "SAME_RELATE": "Identifying objects sharing identical visual/spatial attributes.",
        "COMPARISON": "Comparing attributes or positions across multiple entities.",
    },
    "reasoning_complexity": {
        "ZERO_HOP": "Direct single-object visual lookup without spatial or relational chain traversal.",
        "MULTI_HOP": "Multi-step relational reasoning traversing a chain across multiple objects (e.g., A -> B -> C).",
    },
    "logic_search": {
        "DIRECT_EVALUATION": (
            "Direct visual or spatial evaluation without complex logical operators "
            "or multi-condition checks."
        ),
        "COUNTING": "Object enumeration, quantity verification, or numerical aggregation.",
        "FIND_LOGIC": (
            "Searching for or locating an object/relation that satisfies specific conditional, "
            "spatial, or positional criteria (e.g., 'where is...', 'find the...')."
        ),
        "TRASFORMATIVE_REASONING": (
            "Reasoning involving perspective shifts, frame of reference transformations, "
            "viewpoint exchange, or coordinate rotations (e.g., 'from X's perspective', 'reflectional')."
        ),
        "NEGATION_LOGIC": "Reasoning involving absence, exclusion, or explicit negation ('not', 'except', 'missing').",
        "BOOLEAN_LOGIC": "Logical combinations of conditions using operators ('and', 'or', 'both').",
        "QUANTIFIER_LOGIC": "Reasoning over visual sets using quantifiers ('all', 'every', 'some', 'most').",
        "EXISTENCE_CHECK": "Binary verification of whether an object exists ('is there', 'are there any').",
        "TRANSITIVE_REASONING": "Chain deductions deriving new spatial or visual relationships.",
        "COUNTERFACTUAL_LOGIC": "Hypothetical visual reasoning ('if X were moved', 'what happens if').",
        "PATH_NAVIGATION": "Reasoning about visual paths, trajectory, connectivity, or reachability.",
    },
    "question_format": {
        "YES_NO_VERIFICATION": "Validating the direct binary truth of a spatial hypothesis.",
        "OBJECT_SELECTION_CHOICE": "Choosing between two or more competing entities based on specific criteria.",
        "RELATION_SELECTION_CHOICE": "Choosing between two or more relations between entities.",
        "ATTRIBUTE_SELECTION_CHOICE": "Choosing between two or more attributes for a given entity.",
    },
}

# Derived flattened lookup dict for fast validation
ALL_ALLOWED_TAGS: Dict[str, str] = {
    tag: desc
    for category in CATEGORIZED_TAGS.values()
    for tag, desc in category.items()
}


def build_tagger_system_prompt() -> str:
    """Dynamically builds system prompt using the CATEGORIZED_TAGS taxonomy."""
    formatted_sections = []
    for cat_name, tags_dict in CATEGORIZED_TAGS.items():
        tag_lines = "\n".join([f"  - {tag}: {desc}" for tag, desc in tags_dict.items()])
        formatted_sections.append(f"SECTION [{cat_name.upper()}]:\n{tag_lines}")

    taxonomy_str = "\n\n".join(formatted_sections)

    return f"""You are an expert visual and spatial task classifier.
Analyze the input question and options, then select the most accurate tag(s) for EACH of the 5 categories defined below based strictly on their semantic descriptions.

TAXONOMY:
{taxonomy_str}

INSTRUCTIONS:
1. Select at least one tag for every single category.
2. Base your choice strictly on the semantic descriptions in the taxonomy.
3. Respond EXCLUSIVELY with a valid JSON object mapping category names to lists of tag strings.

JSON Output Example:
{{
"spatial_geometric": ["SPATIAL_2D", "RELATIVE_POSITION"],
"attributes_comparisons": ["NO_ATTRIBUTE_REQUIRED"],
"reasoning_complexity": ["ZERO_HOP"],
"logic_search": ["DIRECT_EVALUATION"],
"question_format": ["RELATION_SELECTION_CHOICE"]
}}"""


class BaseRefinerHelper:
    """Shared helper methods for provider execution, path resolution, and JSON parsing."""

    def __init__(self, provider: BaseVLMProvider, batch_size: int = 16):
        self.provider = provider
        self.batch_size = batch_size

    @staticmethod
    def get_derived_path(input_path: Union[str, Path], suffix: str) -> Path:
        in_path = Path(input_path)
        return in_path.parent / f"{in_path.stem}{suffix}{in_path.suffix}"

    def _extract_json(self, text: str) -> Optional[Dict[str, Any]]:
        """Extracts a JSON object from a model response (tolerates code fences, extra text and raw newlines)."""
        if not text or not text.strip():
            return None

        clean_text = re.sub(r"```json\s*", "", text, flags=re.IGNORECASE)
        clean_text = re.sub(r"```\s*", "", clean_text).strip()

        try:
            return json.loads(clean_text)
        except json.JSONDecodeError:
            pass

        match = re.search(r"\{.*\}", clean_text, re.DOTALL)
        if match:
            candidate = match.group(0)
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                try:
                    fixed = re.sub(r'(?<!\\)\n', r'\\n', candidate)
                    return json.loads(fixed)
                except json.JSONDecodeError:
                    pass

        return None

    def _run_with_temperature(self, target_temp: float, payloads: List[Dict[str, Any]]) -> List[str]:
        orig_temp = self.provider.get_temperature()
        try:
            self.provider.set_temperature(target_temp)
            return self.provider.predict_batch(payloads)
        finally:
            self.provider.set_temperature(orig_temp)


# ============================================================================
# 1. TASK TAGGER
# ============================================================================

class TaskTagger(BaseRefinerHelper):
    """Executes a single-pass tagging run on raw datasets to attach task_tags."""

    DEFAULT_SUFFIX = "_tagged"

    @classmethod
    def get_target_path(cls, input_path: Union[str, Path]) -> Path:
        return cls.get_derived_path(input_path, cls.DEFAULT_SUFFIX)

    def tag_questions_batch(self, items: List[Dict[str, Any]]) -> List[List[str]]:
        sys_prompt = build_tagger_system_prompt()

        payloads = []
        for item in items:
            q_text = item.get("question", "")
            options = item.get("options", {})

            # Options as "A: left\nB: behind\n..."
            opts_str = ""
            if isinstance(options, dict) and options:
                opts_str = "\nOptions:\n" + "\n".join([f"{k}: {v}" for k, v in options.items()])
            elif isinstance(options, list) and options:
                opts_str = "\nOptions:\n" + "\n".join([f"- {opt}" for opt in options])

            prompt = (
                f"Classify the following question and options across all 5 required sections.\n\n"
                f"Question: \"{q_text}\"{opts_str}\n\n"
                f"JSON Output:"
            )

            payloads.append({
                "prompt": prompt,
                "system_prompt": sys_prompt,
                "image_paths": [],
            })

        responses = self._run_with_temperature(0, payloads)

        results = []
        for resp in responses:
            parsed = self._extract_json(resp)
            valid_tags: List[str] = []

            if parsed and isinstance(parsed, dict):
                # Expected output: {category: [tags]}
                for cat_key in CATEGORIZED_TAGS.keys():
                    tags = parsed.get(cat_key, [])
                    if isinstance(tags, list):
                        for t in tags:
                            if t in ALL_ALLOWED_TAGS and t not in valid_tags:
                                valid_tags.append(t)
                    elif isinstance(tags, str) and tags in ALL_ALLOWED_TAGS and tags not in valid_tags:
                        valid_tags.append(tags)

                # Fallback: a flat {'task_tags': [...]} list
                if not valid_tags and "task_tags" in parsed and isinstance(parsed["task_tags"], list):
                    for t in parsed["task_tags"]:
                        if t in ALL_ALLOWED_TAGS and t not in valid_tags:
                            valid_tags.append(t)

            results.append(valid_tags if valid_tags else ["OBJECT_IDENTIFICATION"])

        return results

    def process_items(self, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        tagged_items = []

        for i in range(0, len(items), self.batch_size):
            chunk = items[i : i + self.batch_size]
            logger.info(f"[TaskTagger] Processing batch [{i + 1}-{i + len(chunk)}/{len(items)}]")

            batch_tags = self.tag_questions_batch(chunk)

            for idx, item in enumerate(chunk):
                tagged_item = dict(item)
                tagged_item["task_tags"] = batch_tags[idx]
                tagged_items.append(tagged_item)

        return tagged_items


# ============================================================================
# 2. QUERY / CONTEXT STYLE ALIGNER
# ============================================================================

ALIGNMENT_SYSTEM_PROMPT = """You are an expert VQA Dataset Style Converter.
Your task is to rewrite a source context question and its options to strictly match the format, phrasing style, and question structure of a target evaluation dataset.

CRITICAL INSTRUCTIONS:
1. Preserve the EXACT visual/spatial ground truth and semantic meaning of the source task.
2. Adapt the question phrasing and options format (e.g. convert open perspective questions to Yes/No or specific selection styles if the target style requires it).
3. Ensure 'answer_letter' and 'answer_text' match the new 'options' dictionary correctly.
4. Respond EXCLUSIVELY with a valid raw JSON object.

JSON Output Example:
{
  "question": "Is the basketball located behind the laptop from the laptop's perspective?",
  "options": {
    "A": "Yes",
    "B": "No"
  },
  "answer_letter": "A",
  "answer_text": "Yes"
}"""


class QueryContextAligner(BaseRefinerHelper):
    """Rewrites context tasks in a unified dataset to align with the style of target evaluation examples."""

    def align_batch(
        self,
        ctx_items: List[Dict[str, Any]],
        eval_exemplars_by_type: Dict[str, List[Dict[str, Any]]],
        default_exemplars: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        payloads = []

        for item in ctx_items:
            # One style exemplar per question type of the evaluation dataset
            exemplars_sample = []
            for ex_list in eval_exemplars_by_type.values():
                if ex_list:
                    exemplars_sample.append(ex_list[0])

            if not exemplars_sample:
                exemplars_sample = default_exemplars[:1]

            exemplars_str = ""
            for idx, ex in enumerate(exemplars_sample, 1):
                exemplars_str += (
                    f"--- TARGET EVAL STYLE EXAMPLE {idx} ---\n"
                    f"Question: \"{ex.get('question')}\"\n"
                    f"Options: {json.dumps(ex.get('options', {}), ensure_ascii=False)}\n"
                    f"Answer: {ex.get('answer_letter')} ({ex.get('answer_text')})\n\n"
                )

            source_str = (
                f"--- SOURCE CONTEXT TASK TO REWRITE ---\n"
                f"Question: \"{item.get('question')}\"\n"
                f"Options: {json.dumps(item.get('options', {}), ensure_ascii=False)}\n"
                f"Answer: {item.get('answer_letter') or item.get('answer')} ({item.get('answer_text')})\n"
            )

            prompt = (
                f"{exemplars_str}"
                f"{source_str}\n"
                f"Rewrite the SOURCE CONTEXT TASK to strictly match the phrasing/structural style of the TARGET EVAL STYLE EXAMPLES.\n"
                f"JSON Output:"
            )

            payloads.append({
                "prompt": prompt,
                "system_prompt": ALIGNMENT_SYSTEM_PROMPT,
                "image_paths": [],
            })

        responses = self._run_with_temperature(0, payloads)

        aligned_results = []
        for idx, resp in enumerate(responses):
            parsed = self._extract_json(resp)
            orig_item = dict(ctx_items[idx])

            if parsed and isinstance(parsed, dict) and "question" in parsed and "options" in parsed:
                orig_item["question"] = parsed.get("question", orig_item.get("question"))
                orig_item["options"] = parsed.get("options", orig_item.get("options"))
                orig_item["answer_letter"] = parsed.get("answer_letter", orig_item.get("answer_letter"))
                orig_item["answer_text"] = parsed.get("answer_text", orig_item.get("answer_text"))
            else:
                logger.warning(
                    f"[QueryContextAligner] Parsing failed for item '{orig_item.get('task_id')}'. Keeping original question/options."
                )

            aligned_results.append(orig_item)

        return aligned_results

    def process_items(
        self,
        items: List[Dict[str, Any]],
        dataset_eval_sources: Optional[List[str]] = None,
        dataset_ctx_sources: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        # 1. Split the unified task list into style exemplars (eval) and items to rewrite (context)
        eval_items = []
        ctx_indices = []
        ctx_items = []

        for idx, item in enumerate(items):
            src = item.get("source")
            if dataset_eval_sources is None or src in dataset_eval_sources:
                eval_items.append(item)

            if dataset_ctx_sources is None or src in dataset_ctx_sources:
                ctx_indices.append(idx)
                ctx_items.append(item)

        if not ctx_items or not eval_items:
            logger.warning("[QueryContextAligner] No context tasks or eval exemplars found for alignment. Skipping.")
            return items

        # Exemplars grouped by question type
        eval_by_type: Dict[str, List[Dict[str, Any]]] = {}
        for ev in eval_items:
            q_type = ev.get("question_type", "default")
            eval_by_type.setdefault(q_type, []).append(ev)

        # 2. Rewrite the context items in batches
        aligned_ctx_items = []
        for i in range(0, len(ctx_items), self.batch_size):
            chunk = ctx_items[i : i + self.batch_size]
            logger.info(f"[QueryContextAligner] Aligning batch [{i + 1}-{i + len(chunk)}/{len(ctx_items)}]")

            batch_aligned = self.align_batch(
                ctx_items=chunk,
                eval_exemplars_by_type=eval_by_type,
                default_exemplars=eval_items,
            )
            aligned_ctx_items.extend(batch_aligned)

        # 3. Put the rewritten items back in their original positions
        output_items = [dict(item) for item in items]
        for orig_idx, aligned_item in zip(ctx_indices, aligned_ctx_items):
            output_items[orig_idx] = aligned_item

        return output_items


# ============================================================================
# SUBPROCESS EXECUTION (one model load per subprocess, many files per load)
# ============================================================================

AlignJob = Tuple[str, str, str]  # (eval_source, ctx_source, output_path)


def _load_items(path: Union[str, Path]) -> Tuple[List[Dict[str, Any]], bool]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    is_list = isinstance(data, list)
    return (data if is_list else [data]), is_list


def _save_items_atomic(items: List[Dict[str, Any]], is_list: bool, path: Union[str, Path]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(f"{out.suffix}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(items if is_list else items[0], f, indent=2, ensure_ascii=False)
    os.replace(tmp, out)


def _cleanup_provider(provider: Any) -> None:
    if provider is not None:
        try:
            provider.cleanup()
        except Exception as err:
            logger.debug(f"Provider cleanup skipped: {err}")


def _run_spawned(target, args: tuple, label: str) -> None:
    """Runs ``target`` in a fresh (spawn) process so that GPU memory is fully released on exit."""
    process = mp.get_context("spawn").Process(target=target, args=args)
    process.start()
    process.join()
    if process.exitcode != 0:
        raise RuntimeError(f"{label} subprocess failed with exit code {process.exitcode}")


def _file_pairs_worker(
    refiner_cls: Type[TaskTagger],
    provider_cls: Type[BaseVLMProvider],
    model_name: str,
    file_pairs: List[Tuple[str, str]],
    batch_size: int,
    provider_kwargs: Optional[Dict[str, Any]] = None,
) -> None:
    """Tagger: loads the support model ONCE and processes every (input, output) pair."""
    import faulthandler
    faulthandler.enable()  # dumps a traceback if the engine crashes natively
    provider = None
    try:
        logger.info(f"[{refiner_cls.__name__}] Loading '{model_name}' for {len(file_pairs)} file(s)...")
        provider = provider_cls(model_name=model_name, **(provider_kwargs or {}))
        refiner = refiner_cls(provider=provider, batch_size=batch_size)
        for in_str, out_str in file_pairs:
            items, is_list = _load_items(in_str)
            logger.info(f"[{refiner_cls.__name__}] {Path(in_str).name} -> {Path(out_str).name}")
            _save_items_atomic(refiner.process_items(items), is_list, out_str)
    except Exception as err:
        logger.error(f"[{refiner_cls.__name__}] Execution failed: {err}", exc_info=True)
        raise
    finally:
        _cleanup_provider(provider)


def _alignment_worker(
    provider_cls: Type[BaseVLMProvider],
    model_name: str,
    input_path: str,
    jobs: List[AlignJob],
    batch_size: int,
    provider_kwargs: Optional[Dict[str, Any]] = None,
) -> None:
    """Aligns several (eval, ctx) pairs with ONE support-model load and ONE read of the task file."""
    import faulthandler
    faulthandler.enable()  # dumps a traceback if the engine crashes natively
    provider = None
    try:
        logger.info(f"[Aligner] Loading '{model_name}' for {len(jobs)} alignment job(s)...")
        provider = provider_cls(model_name=model_name, **(provider_kwargs or {}))
        aligner = QueryContextAligner(provider=provider, batch_size=batch_size)
        items, is_list = _load_items(input_path)
        for eval_src, ctx_src, out_path in jobs:
            logger.info(f"[Aligner] ctx '{ctx_src}' -> style of eval '{eval_src}'")
            aligned = aligner.process_items(
                items=items, dataset_eval_sources=[eval_src], dataset_ctx_sources=[ctx_src]
            )
            # process_items returns the WHOLE unified file (only context items restyled). This file is used as the
            # context pool: keep only the aligned context items, or eval items would end up in the pool.
            aligned = [it for it in aligned if it.get("source") == ctx_src]
            _save_items_atomic(aligned, is_list, out_path)
    except Exception as err:
        logger.error(f"[Aligner] Alignment failed: {err}", exc_info=True)
        raise
    finally:
        _cleanup_provider(provider)


def run_batch_alignment_in_subprocess(
    provider_cls: Type[BaseVLMProvider],
    model_name: str,
    input_path: Union[str, Path],
    jobs: List[AlignJob],
    batch_size: int = 512,
    provider_kwargs: Optional[Dict[str, Any]] = None,
) -> None:
    """Public entry point: aligns every (eval, ctx, output) job whose output is still missing."""
    pending = [(e, c, str(o)) for e, c, o in jobs if not Path(o).exists()]
    if not pending:
        logger.info("[Aligner CACHE HIT] All aligned context files already exist.")
        return
    _run_spawned(
        _alignment_worker,
        (provider_cls, model_name, str(input_path), pending, batch_size, provider_kwargs),
        "Alignment",
    )


def run_tagging_in_subprocess(
    provider_cls: Type[BaseVLMProvider],
    model_name: str,
    input_path: Union[str, Path],
    output_path: Optional[Union[str, Path]] = None,
    batch_size: int = 16,
    force_overwrite: bool = False,
    provider_kwargs: Optional[Dict[str, Any]] = None,
) -> Path:
    """Public entry point: tags ``input_path`` into ``<name>_tagged.json`` (skipped if it already exists)."""
    in_path = Path(input_path)
    out_path = Path(output_path) if output_path else TaskTagger.get_target_path(in_path)
    if out_path.exists() and not force_overwrite:
        logger.info(f"[TaskTagger] '{out_path}' already exists. Skipping tagging.")
        return out_path
    _run_spawned(
        _file_pairs_worker,
        (TaskTagger, provider_cls, model_name, [(str(in_path), str(out_path))], batch_size, provider_kwargs),
        "TaskTagger",
    )
    return out_path
