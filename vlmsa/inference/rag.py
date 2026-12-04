"""
RAG utilities and prompt construction.

- Multiple-choice answer extraction from generated texts.
- Loading of a context pool into memory.
- Retrieval of in-context examples (tags / embeddings / random) with diversity constraints and metadata.
- Model-agnostic prompts supporting Chain-of-Thought (CoT) and multi-image in-context learning.
"""

import random
import re
from pathlib import Path
from typing import Sequence, Any, Dict, List, Optional, Set, Tuple, Union

from vlmsa.json_streamer import JSONStreamWriter
from vlmsa.log import logger


def extract_answer_letter(
    response_text: str,
    options: Optional[Union[Dict[str, str], List[str]]] = None,
    valid_options: Optional[List[str]] = None,
) -> str:
    """
    Extracts the option letter (e.g., A, B, C, D) from generated response text.

    Handles:
    1. Standard letter formats: 'Answer: B', 'Answer: B) No', 'Choice is C'
    2. Option text conclusions: 'Answer: No', 'Answer: top-right', 'Answer: in front of'
    3. Standalone trailing answers on the last line.
    """
    if not response_text or not response_text.strip():
        logger.warning("Received empty response text. Returning 'UNKNOWN' fallback.")
        return "UNKNOWN"

    clean_text = response_text.strip()
    lines = [line.strip() for line in clean_text.split("\n") if line.strip()]

    # Normalize options and build text-to-letter map
    valid_set: Optional[set] = None
    text_to_letter: Dict[str, str] = {}

    opts_input = options if options is not None else valid_options

    if isinstance(opts_input, dict):
        valid_set = set(k.upper() for k in opts_input.keys())
        for letter, val in opts_input.items():
            let_upper = letter.upper()
            val_str = str(val).strip()
            if not val_str:
                continue

            text_to_letter[val_str.lower()] = let_upper

            # Remove prefixes if present inside option text (e.g. "A) Yes" -> "yes")
            clean_val = re.sub(r"^[a-zA-Z][\)\.\:\-]\s*", "", val_str).strip().lower()
            if clean_val:
                text_to_letter[clean_val] = let_upper

    elif isinstance(opts_input, (list, set, tuple)):
        valid_set = set(str(opt).upper() for opt in opts_input)

    def _normalize_text(t: str) -> str:
        """Strips punctuation, quotes, markdown formatting, and letter prefixes."""
        t_clean = re.sub(r"^[\*_\(\[\"'\s]+|[\*_\)\]\"'\.:\s]+$", "", t.strip()).lower()
        return re.sub(r"^[a-zA-Z][\)\.\:\-]\s*", "", t_clean).strip()

    # -------------------------------------------------------------------------
    # TIER 1: Search for explicit tag + option LETTER (e.g., "Answer: B", "Choice: C)")
    # Uses negative lookahead (?![a-z0-9]) so 'Answer: No' won't wrongly match 'N'
    # -------------------------------------------------------------------------
    explicit_letter_pattern = (
        r"(?:the\s+correct\s+)?(?:answer|option|choice|conclusion)\s*"
        r"(?:is\s*:?|:|=|->|-)?\s*[\*_\(\[\"'\s]*([A-Z])(?![a-z0-9])"
    )

    letter_matches = list(re.finditer(explicit_letter_pattern, clean_text, re.IGNORECASE))
    if letter_matches:
        for match in reversed(letter_matches):
            letter = match.group(1).upper()
            if valid_set is None or letter in valid_set:
                return letter

    # -------------------------------------------------------------------------
    # TIER 2: Search for explicit tag + option TEXT (e.g., "Answer: No", "Answer: right")
    # -------------------------------------------------------------------------
    if text_to_letter:
        explicit_text_pattern = (
            r"(?:the\s+correct\s+)?(?:answer|option|choice|conclusion)\s*"
            r"(?:is\s*:?|:|=|->|-)?\s*[\*_\(\[\"'\s]*(.+)$"
        )
        for line in reversed(lines):
            match = re.search(explicit_text_pattern, line, re.IGNORECASE)
            if match:
                raw_extracted = match.group(1)
                norm_extracted = _normalize_text(raw_extracted)
                if norm_extracted in text_to_letter:
                    return text_to_letter[norm_extracted]

    # -------------------------------------------------------------------------
    # TIER 3: the last line is ONLY an option letter, optionally decorated (e.g., "B", "B)", "(C)", "**D**").
    # The whole line must match: a bare trailing-letter search also matches the last character of any word
    # ("...on the pad" -> D), which turns a truncated reasoning into a spurious answer.
    # -------------------------------------------------------------------------
    if lines:
        last_line = lines[-1]
        last_letter_match = re.fullmatch(
            r"[\*_\(\[\"'\s]*([A-Z])[\*_\)\]\"'\.:\s]*", last_line, re.IGNORECASE
        )
        if last_letter_match:
            letter = last_letter_match.group(1).upper()
            if valid_set is None or letter in valid_set:
                return letter

        # -------------------------------------------------------------------------
        # TIER 4: Scan last line for exact option text match or substring match
        # -------------------------------------------------------------------------
        if text_to_letter:
            norm_last_line = _normalize_text(last_line)
            if norm_last_line in text_to_letter:
                return text_to_letter[norm_last_line]

            for opt_text, opt_letter in text_to_letter.items():
                if len(opt_text) >= 2 and opt_text in norm_last_line:
                    return opt_letter

    return "UNKNOWN"


def _format_options(options_dict: Dict[str, str]) -> str:
    """Formats MCQ options into a clean, key-sorted text block.

    Args:
        options_dict: Dictionary mapping option letters to text descriptions.

    Returns:
        A multiline string formatted as "A) Description".
    """
    if not options_dict:
        return ""
    formatted = [
        f"{letter}) {options_dict[letter]}"
        for letter in sorted(options_dict.keys())
    ]
    return "\n".join(formatted)


def load_context_pool(
    context_pool_path: Union[str, Path],
) -> List[Dict[str, Any]]:
    """Loads the context pool into memory, pre-computing the normalised tag set of every item
    (so that the tag intersections of the retrieval do not re-parse them for every target).
    """
    path = Path(context_pool_path)
    context_pool: List[Dict[str, Any]] = []

    logger.info(f"Pre-loading context pool into memory from: {path.resolve()}")
    for row, item in enumerate(JSONStreamWriter.iter_json_items(path)):
        item["_parsed_tags"] = _extract_tags(item)
        item["_row"] = row  # position in the pool: indexes a precomputed similarity vector (embedding retrieval)
        context_pool.append(item)

    logger.info(f"Loaded {len(context_pool)} context item(s) into memory with pre-parsed tags.")
    return context_pool


def _check_high_consensus(
    item: Dict[str, Any],
    status_key: str = "status",
    target_status: str = "PASS",
) -> bool:
    """Helper to check if an item meets high-consensus criteria.

    Searches at top-level dictionary or inside nested 'metadata' dictionary
    for maximum flexibility across different dataset schemas.
    """
    # Check top-level dictionary
    status = item.get(status_key)

    # Fallback to nested metadata if present
    if status is None and isinstance(item.get("self_consistency_metadata"), dict):
        status = item["self_consistency_metadata"].get(status_key)

    if status is not None:
        return str(status).strip().upper() == target_status.strip().upper()

    return False


def _extract_tags(item: Dict[str, Any]) -> Set[str]:
    """Normalised tag set of an item (uses the ``_parsed_tags`` cache when available)."""
    if "_parsed_tags" in item and isinstance(item["_parsed_tags"], set):
        return item["_parsed_tags"]

    raw_tags = item.get("tags") or item.get("tag_list") or item.get("task_tags") or []
    if isinstance(raw_tags, dict):
        raw_tags = list(raw_tags.keys()) + list(raw_tags.values())
    elif isinstance(raw_tags, str):
        raw_tags = [raw_tags]

    if isinstance(raw_tags, (list, tuple, set)):
        return {str(t).strip().lower() for t in raw_tags if t}
    return set()


def extract_answer_text(entry: Dict[str, Any]) -> str:
    """Extracts normalized option text from task metadata or ground truth."""
    item = entry.get("item", entry)
    sc_meta = item.get("self_consistency_metadata", {})

    # Answer letter: SCoRE majority vote -> SCoRE ground truth -> task ground truth
    letter = sc_meta.get("majority_letter") or sc_meta.get("gt_letter") or item.get("ground_truth")

    options = item.get("options", {})
    if letter and isinstance(options, dict) and letter in options:
        return str(options[letter]).strip().lower()

    if letter:
        return str(letter).strip().lower()

    return "unknown"


def compute_tag_similarity(target_tags: Set[str], candidate_tags: Set[str]) -> float:
    """Jaccard similarity between two sets of tags.

    Jaccard = |Target ∩ Candidate| / |Target ∪ Candidate|
    Returns a float in [0.0, 1.0].
    """
    if not target_tags or not candidate_tags:
        return 0.0
    intersection = target_tags.intersection(candidate_tags)
    union = target_tags.union(candidate_tags)
    return len(intersection) / len(union) if union else 0.0


def retrieve_context_examples(
    context_pool: Optional[
        Union[
            str,
            Path,
            List[Dict[str, Any]],
            Dict[str, List[Dict[str, Any]]],
        ]
    ],
    target_task: Dict[str, Any],
    num_examples: int = 1,
    consensus_key: str = "status",
    target_status: str = "PASS",
    seed: Optional[int] = None,
    min_similarity_threshold: float = 0.0,
    random_selection: bool = False,
    similarity: Optional[Sequence[float]] = None,
    similarity_kind: str = "tags",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Retrieves in-context examples ranked by consensus tier, similarity and CoT score, preferring
    diversity in both answers and images (no question-type matching is enforced).

    The similarity is the Jaccard index of the tag sets by default. ``similarity`` replaces it with a vector precomputed
    for the pool (one value per pool row, i.e. ``item["_row"]``; e.g. cosine of question-text or image embeddings,
    ``similarity_kind`` names it). Everything else (consensus tiers, answer/image diversity) is unchanged, so the
    retrieval variants differ ONLY in the similarity signal.
    """
    # Local RNG, deterministic per (seed, target): reproducible tie-breaks and random-context sampling,
    # independent of the global `random` state and of the order in which targets are processed.
    rng = random.Random(f"{0 if seed is None else seed}:{target_task.get('task_id')}")

    target_id = target_task.get("task_id")
    target_img = target_task.get("image_path")
    target_tags = _extract_tags(target_task)

    metadata: Dict[str, Any] = {
        "num_requested": num_examples,
        "num_retrieved": 0,
        "target_task_id": target_id,
        "target_tags_count": len(target_tags),
        "retrieval_mode": "random" if random_selection else similarity_kind,
        "retrieved_similarities": [],
        "mean_similarity": 0.0,
        "retrieved_tag_similarities": [],
        "mean_tag_similarity": 0.0,
        "high_consensus_count": 0,
        "fallback_used": False,
    }

    if num_examples <= 0 or context_pool is None:
        return [], metadata

    # Flatten the pool into a list of candidates
    raw_candidates: List[Dict[str, Any]] = []

    if isinstance(context_pool, dict):
        for items in context_pool.values():
            raw_candidates.extend(items)
    elif isinstance(context_pool, (str, Path)):
        raw_candidates = list(JSONStreamWriter.iter_json_items(Path(context_pool)))
    elif isinstance(context_pool, list):
        raw_candidates = context_pool

    candidate_scored_list = []

    # -------------------------------------------------------------------------
    # 1. Scoring of the candidates (the target itself is never a candidate)
    # -------------------------------------------------------------------------
    for item in raw_candidates:
        cand_id = item.get("task_id")
        cand_img = item.get("image_path")

        # Exclude the target itself (same id or same image)
        if target_id and cand_id == target_id:
            continue
        if target_img and cand_img and Path(cand_img).name == Path(target_img).name:
            continue

        cand_tags = _extract_tags(item)
        if similarity is not None:
            sim_score = float(similarity[item["_row"]])  # cosine: can be < 0, the tag-based threshold does not apply
        else:
            sim_score = compute_tag_similarity(target_tags, cand_tags)
            if sim_score < min_similarity_threshold:
                continue

        is_consensus_passed = _check_high_consensus(
            item, status_key=consensus_key, target_status=target_status
        )

        # CoT_Score is set by the SCoRE refinement (0 for unrefined pools)
        sc_meta = item.get("self_consistency_metadata", {})
        cot_score = sc_meta.get("CoT_Score", 0.0) if isinstance(sc_meta, dict) else 0.0

        candidate_scored_list.append({
            "item": item,
            "sim_score": sim_score,
            "cot_score": cot_score,
            "is_consensus": is_consensus_passed,
            "shared_tags_count": len(target_tags.intersection(cand_tags)),
        })

    if not candidate_scored_list:
        logger.warning(f"[RAG RETRIEVAL] No valid candidate context found for target ID: {target_id}")
        return [], metadata

    # -------------------------------------------------------------------------
    # 2a. Random selection
    # -------------------------------------------------------------------------
    if random_selection:
        num_to_sample = min(num_examples, len(candidate_scored_list))
        sampled = rng.sample(candidate_scored_list, num_to_sample)
        # candidate_scored_list holds wrappers {"item", "sim_score", ...}: return the items themselves
        selected_examples = [e["item"] for e in sampled]
        sim_scores = [e["sim_score"] for e in sampled]
        high_consensus_cnt = sum(1 for e in sampled if e["is_consensus"])

        metadata["num_retrieved"] = len(selected_examples)
        metadata["retrieved_similarities"] = sim_scores
        metadata["mean_similarity"] = sum(sim_scores) / len(sim_scores) if sim_scores else 0.0
        if similarity is None:  # tag-specific keys, filled only for the tag Jaccard
            metadata["retrieved_tag_similarities"] = sim_scores
            metadata["mean_tag_similarity"] = metadata["mean_similarity"]
        metadata["high_consensus_count"] = high_consensus_cnt

        return selected_examples, metadata

    # -------------------------------------------------------------------------
    # 2b. Ranked selection in two tiers
    # -------------------------------------------------------------------------
    # Tier 1: SCoRE status PASS (high consensus)
    # Tier 2: everything else (used only if tier 1 does not provide enough examples)
    buckets: Dict[int, List[Dict[str, Any]]] = {1: [], 2: []}

    for entry in candidate_scored_list:
        if entry["is_consensus"]:
            buckets[1].append(entry)
        else:
            buckets[2].append(entry)

    # Inside each tier: similarity (desc), then CoT score (desc), then a seeded random tie-breaker
    for tier in buckets:
        buckets[tier].sort(
            key=lambda x: (x["sim_score"], x["cot_score"], rng.random()),
            reverse=True
        )

    selected_entries: List[Dict[str, Any]] = []
    seen_answer_texts: set = set()
    seen_image_names: set = set()

    # The target image counts as already seen: no example may show the same picture
    if target_img:
        seen_image_names.add(Path(target_img).name)

    for tier_num in range(1, 3):
        needed = num_examples - len(selected_entries)
        if needed <= 0:
            break

        available = buckets[tier_num]
        if not available:
            continue

        tier_selected: List[Dict[str, Any]] = []
        remaining_in_tier: List[Dict[str, Any]] = []

        # Pass 1: new answer AND new image
        for entry in available:
            if len(tier_selected) == needed:
                break

            ans_text = extract_answer_text(entry)
            cand_img_path = entry["item"].get("image_path")
            img_name = Path(cand_img_path).name if cand_img_path else None

            is_new_answer = ans_text not in seen_answer_texts and ans_text != "unknown"
            is_new_image = img_name not in seen_image_names if img_name else True

            if is_new_answer and is_new_image:
                tier_selected.append(entry)
                seen_answer_texts.add(ans_text)
                if img_name:
                    seen_image_names.add(img_name)
            else:
                remaining_in_tier.append(entry)

        # Pass 2: relax the answer constraint (new image only)
        still_needed = needed - len(tier_selected)
        if still_needed > 0:
            still_remaining = []
            for entry in remaining_in_tier:
                if len(tier_selected) == needed:
                    break

                ans_text = extract_answer_text(entry)
                cand_img_path = entry["item"].get("image_path")
                img_name = Path(cand_img_path).name if cand_img_path else None

                if img_name and img_name not in seen_image_names:
                    tier_selected.append(entry)
                    seen_answer_texts.add(ans_text)
                    seen_image_names.add(img_name)
                else:
                    still_remaining.append(entry)

            # Pass 3: fill the remaining slots in ranking order
            still_needed = needed - len(tier_selected)
            if still_needed > 0:
                for entry in still_remaining:
                    if len(tier_selected) == needed:
                        break
                    tier_selected.append(entry)
                    ans_text = extract_answer_text(entry)
                    seen_answer_texts.add(ans_text)
                    cand_img_path = entry["item"].get("image_path")
                    if cand_img_path:
                        seen_image_names.add(Path(cand_img_path).name)

        selected_entries.extend(tier_selected)

    # -------------------------------------------------------------------------
    # 3. Results and retrieval metadata
    # -------------------------------------------------------------------------
    selected_examples = [e["item"] for e in selected_entries]
    sim_scores = [e["sim_score"] for e in selected_entries]
    high_consensus_cnt = sum(1 for e in selected_entries if e["is_consensus"])

    metadata["num_retrieved"] = len(selected_examples)
    metadata["retrieved_similarities"] = sim_scores
    metadata["mean_similarity"] = sum(sim_scores) / len(sim_scores) if sim_scores else 0.0
    if similarity is None:  # tag-specific keys, filled only for the tag Jaccard
        metadata["retrieved_tag_similarities"] = sim_scores
        metadata["mean_tag_similarity"] = metadata["mean_similarity"]
    metadata["high_consensus_count"] = high_consensus_cnt
    metadata["fallback_used"] = any(not e["is_consensus"] for e in selected_entries)

    return selected_examples, metadata


def build_prompt(
    target_task: Dict[str, Any],
    context_examples: Optional[List[Dict[str, Any]]] = None,
    include_cot: bool = True,
    image_placeholder: str = "[IMAGE_PLACEHOLDER]",
    image_in_context: bool = False,
    reasoning: Optional[bool] = None,
) -> Tuple[str, List[str]]:
    """Constructs a model-agnostic prompt supporting visual references, CoT, and dynamic MCQ options.

    Args:
        target_task: Dictionary containing the target task query.
        context_examples: Optional list of in-context demonstration items.
        include_cot: If True, the examples show their Chain-of-Thought / rationale (SCoRE) when they have one.
        reasoning: Whether the TARGET is asked to reason step by step (True) or to answer with the option letter
            only (False). None = reasoning whenever there are examples or ``include_cot``.
            Independent of ``include_cot``: examples without a rationale are shown as solved questions
            (question, options, answer) in both modes, so "reasoning on/off" differs only in the instruction.
        image_placeholder: Placeholder tag string for image positioning.

    Returns:
        A tuple containing:
            - The complete prompt string formatted for model consumption.
            - Ordered list of image file paths corresponding to image placeholders.
    """
    image_paths: List[str] = []
    prompt_parts: List[str] = []
    image_counter = 1
    target_options = target_task.get("options", {})

    # Letters listed in the direct-answer instruction
    options_keys = sorted(target_options.keys())
    if len(options_keys) > 1:
        letters_str = ", ".join(options_keys[:-1]) + ", or " + options_keys[-1]
    elif len(options_keys) == 1:
        letters_str = options_keys[0]
    else:
        letters_str = "the correct letter"

    has_examples = bool(context_examples)
    if reasoning is None:
        reasoning = has_examples or include_cot

    if reasoning:
        prompt_parts.append(
            "TASK:\n"
            "Find the correct answer for the --- TARGET QUESTION --- by reasoning step-by-step through the visual evidence. "
            "Use the --- EXAMPLE --- as a guide ONLY for your reasoning.\n\n"
            f"INSTRUCTIONS:\n"
            f"1. Step 1 (Spatial Grounding): Locate key target objects mentioned in the question using estimated numerical bounding boxes in 0-1000 scale formatted as [ymin, xmin, ymax, xmax] (Origin [0, 0] = TOP-LEFT, [1000, 1000] = BOTTOM-RIGHT). If precise coordinates are unavailable, describe relative spatial positions.\n"
            f"2. Step 2 (Spatial Projection): Analyze spatial relations: depth Z (foreground/background), overlap, occlusion, relative orientation, and reference frame transformations.\n"
            f"3. Step 3 (Deduction): Deduce the correct option step-by-step based strictly on the spatial evidence identified above.\n"
            f"4. Final line format ONLY: 'Answer: [LETTER]) [TEXT]'\n\n"
        )
    else:
        if has_examples:
            prompt_parts.append("The --- EXAMPLE --- blocks are solved questions of the same kind as the --- TARGET QUESTION ---.")
        prompt_parts.append(
            f"\nPlease answer with ONLY the correct option letter ({letters_str})."
        )

    # 1. Format In-Context Demonstration Examples
    if context_examples:
        for idx, ctx in enumerate(context_examples, 1):
            prompt_parts.append(f"--- EXAMPLE {idx} ---")

            if ctx.get("image_path") and image_in_context:
                image_paths.append(ctx["image_path"])
                prompt_parts.append(f"Image #{image_counter}:\n{image_placeholder}")
                image_counter += 1

            prompt_parts.append(f"Question: {ctx['question']}")

            # Optional Chain-of-Thought / Rationale inclusion (SCoRE support)
            cot_text = ctx.get("cot") or ctx.get("rationale")
            ex_options = ctx.get("options")
            ex_letter = ctx.get("answer_letter") or ctx.get("ground_truth")
            if include_cot and cot_text:
                prompt_parts.append(f"Rationale: {cot_text}")
            elif not include_cot and isinstance(ex_options, dict) and ex_letter in ex_options:
                # Answer-only example (no SCoRE): same layout as the target, so the model sees the exact format to produce.
                prompt_parts.append("Options:\n" + _format_options(ex_options))
                if reasoning:
                    prompt_parts.append(f"Answer: {ex_letter}) {ex_options[ex_letter]}\n")
                else:
                    prompt_parts.append(f"Answer: {ex_letter}\n")
            else:  # SCoRE example without a rationale (fallback item): answer text only
                ans_text = ctx.get("answer_text") or ctx.get("answer") or "UNKNOWN"
                prompt_parts.append(f"Correct Answer: {ans_text}\n")

    # 2. Format Target Query Task
    prompt_parts.append("--- TARGET QUESTION ---")
    if target_task.get("image_path"):
        image_paths.append(target_task["image_path"])
        prompt_parts.append(f"Image #{image_counter}:\n{image_placeholder}")
        image_counter += 1

    prompt_parts.append(f"Question: {target_task['question']}")

    if target_options:
        prompt_parts.append("Options:\n" + _format_options(target_options))

    if reasoning:
        prompt_parts.append("\nRationale:")
    else:
        prompt_parts.append("\nAnswer:")

    return "\n".join(prompt_parts), image_paths