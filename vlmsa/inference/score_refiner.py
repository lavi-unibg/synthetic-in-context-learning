"""
SCoRE (Spatial Consensus-based Rationale Extraction) refinement engine.

Turns a raw context pool into a pool of in-context examples with a Chain-of-Thought (CoT) rationale:

    1. K reasoning samples per context item (one model call per chunk, cached on disk);
    2. filtering: GT-Guided keeps the samples that match the ground truth, No-GT keeps the majority-vote answer;
    3. among the kept samples, the rationale with the best spatial-grounding score becomes the item's ``cot``,
       and its ``self_consistency_metadata`` (status, CoT_Score, votes, ...) drives the retrieval ranking.
"""

import json
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from vlmsa.inference.providers import BaseVLMProvider
from vlmsa.inference.rag import _format_options, extract_answer_letter
from vlmsa.inference.memlog import log_memory
from vlmsa.json_streamer import JSONStreamWriter
from vlmsa.log import logger

# --- System Prompts & Instruction Templates ---

NO_GT_SYSTEM_PROMPT = (
    "You are an expert Visual Question Answering assistant specializing in spatial reasoning.\n"
    "You will be provided with an image, a question, and multiple-choice options.\n"
    "CRITICAL REQUIREMENT: You MUST reason step-by-step first. NEVER provide the final answer at the beginning of your response."
)


def _parse_cot_and_answer(
    response_text: str, options: Optional[Union[Dict[str, str], List[str]]] = None
) -> Tuple[str, str]:
    """(answer letter, full response text): the rationale is kept whole, answer line included."""
    letter = extract_answer_letter(response_text, options=options)
    return letter, response_text.strip()


class SCoRERefiner:
    """
    Offline engine for K-sample CoT generation, raw response caching, GT filtering, and Majority Voting.

    Separates heavy VLM inference from evaluation and formats CoT rationales as:
    `reasoning_text` + "\n" + `Answer: {option_text}`.
    """

    def __init__(
        self,
        provider: BaseVLMProvider,
        mode: str = "GT-Guided",
        iterations: int = 5,  # K reasoning samples per task item
        temperature: float = 0.2,
        max_workers: int = 4,
        image_placeholder: str = "[IMAGE_PLACEHOLDER]",
        selection_strategy: str = "concise",  # 'concise' or 'first'
        nested_k: bool = False,
        chunk_completions: int = 512,
    ):
        self.provider = provider
        self.mode = mode.strip()
        self.iterations = max(1, iterations)  # K samples
        self.temperature = temperature
        self.max_workers = max_workers
        self.image_placeholder = image_placeholder
        self.selection_strategy = selection_strategy
        # nested_k: derive the K samples from an existing cache with a larger K (first K responses) instead of
        # generating them again. Valid for K > 1 (i.i.d. samples at temperature > 0): K=4 and K=8 become
        # prefixes of K=16, which also makes pass@K monotone in K. K=1 (greedy) is never derived.
        self.nested_k = nested_k
        # completions in flight per engine call (items per call = chunk_completions // K): bounds engine and host memory
        self.chunk_completions = chunk_completions

    def _extract_image_paths(self, item: Dict[str, Any]) -> List[str]:
        """Helper to extract image paths handling both singular and plural keys."""
        paths = item.get("image_paths") or []
        if not paths and item.get("image_path"):
            paths = [item["image_path"]]
        return paths

    def _build_single_item_payload(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """Constructs the prompt payload for zero-shot spatial CoT generation."""
        question = item.get("question") or item.get("prompt") or ""
        options = item.get("options", {})
        options_str = _format_options(options) if isinstance(options, dict) else str(options)
        image_paths = self._extract_image_paths(item)

        prompt_text = (
            f"TASK:\n"
            f"Find the correct answer by reasoning step-by-step through the visual evidence.\n\n"
            f"CRITICAL FORMAT RULES:\n"
            f"- START YOUR RESPONSE IMMEDIATELY with 'Step 1 (Spatial Grounding):'.\n"
            f"- DO NOT output 'Answer:' or any choice letter at the beginning.\n"
            f"- Strict line format: You MUST use the exact headers 'Step 1 (Spatial Grounding):', 'Step 2 (Spatial Projection):', 'Step 3 (Deduction):', and 'Answer:'.\n"
            f"- Provide the final answer ONLY on the very last line of your output.\n\n"
            f"INSTRUCTIONS:\n"
            f"1. Step 1 (Spatial Grounding): Locate key target objects mentioned in the question using estimated numerical bounding boxes in 0-1000 scale formatted as [ymin, xmin, ymax, xmax] (Origin [0, 0] = TOP-LEFT, [1000, 1000] = BOTTOM-RIGHT). If precise coordinates are unavailable, describe relative spatial positions.\n"
            f"2. Step 2 (Spatial Projection): Analyze spatial relations: depth Z (foreground/background), overlap, occlusion, relative orientation, and reference frame transformations.\n"
            f"3. Step 3 (Deduction): Deduce the correct option step-by-step based strictly on the spatial evidence identified above.\n"
            f"4. Final line format ONLY: 'Answer: [LETTER]) [TEXT]'\n\n"
            f"[IMAGE_PLACEHOLDER]\n"
            f"Question: {question}\n\n"
            f"Options:\n{options_str}\n\n"
            f"Reasoning:\n"
        )

        return {
            "task": item,
            "prompt": prompt_text,
            "image_paths": image_paths,
            "system_prompt": NO_GT_SYSTEM_PROMPT,
        }

    @staticmethod
    def _calculate_spatial_score(
        cot_text: str,
        w1: float = 0.8,        # bonus per valid bounding box (at most 4 counted)
        w2: float = 7.0,        # weight of the spatial-vocabulary density
        w3: float = 1.2,        # weight of the Gaussian length penalty
        w_struct: float = 0.8,  # bonus for the three reasoning steps having real content
        n_opt: float = 85.0,    # ideal length in words
        sigma: float = 35.0,    # width of the length penalty
    ) -> float:
        """Spatial-grounding score used to pick the rationale shown as an in-context example.

        score = bbox bonus + spatial density + step structure - length penalty - repetition penalty, where
        - bounding boxes count only if geometrically valid (0 <= ymin < ymax <= 1000 and 0 <= xmin < xmax <= 1000);
        - the three steps count only if they contain content, not just their headers;
        - degenerate loops are penalised through the ratio of unique word 3-grams;
        - spatial phrases are matched before single keywords, so no word is counted twice.
        """
        if not cot_text or not cot_text.strip():
            return 0.0

        cot_lower = cot_text.lower()
        words = re.findall(r"\b\w+\b", cot_lower)
        n_total_words = len(words)

        if n_total_words < 5:
            return 0.0

        # 1. Valid bounding boxes ([ymin, xmin, ymax, xmax] on a 0-1000 scale) and <loc_N> tokens
        raw_bboxes = re.findall(
            r"\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]",
            cot_text
        )
        valid_bboxes = 0
        for ymin, xmin, ymax, xmax in raw_bboxes:
            y1, x1, y2, x2 = float(ymin), float(xmin), float(ymax), float(xmax)
            if 0 <= y1 < y2 <= 1000 and 0 <= x1 < x2 <= 1000:
                valid_bboxes += 1

        loc_tokens = len(re.findall(r"<loc_\d+>", cot_text))
        term_bbox = w1 * min(valid_bboxes + loc_tokens, 4)

        # 2. Step structure: each section must contain real content (>= 3 words)
        step1_has_content = False
        step2_has_content = False
        step3_has_content = False

        sections = re.split(r"step\s*[1-3]|answer:", cot_lower)
        if len(sections) > 1:
            for sec in sections[1:]:
                sec_words = len(re.findall(r"\b\w+\b", sec))
                if sec_words >= 3:
                    if not step1_has_content:
                        step1_has_content = True
                    elif not step2_has_content:
                        step2_has_content = True
                    elif not step3_has_content:
                        step3_has_content = True

        struct_score = sum([step1_has_content, step2_has_content, step3_has_content]) / 3.0
        term_structure = w_struct * struct_score

        # 3. Repetition penalty (unique 3-gram ratio)
        rep_penalty = 0.0
        if n_total_words >= 15:
            trigrams = [tuple(words[i:i+3]) for i in range(len(words)-2)]
            if trigrams:
                unique_trigram_ratio = len(set(trigrams)) / len(trigrams)
                # Below 60% unique 3-grams the text is considered a degenerate loop
                if unique_trigram_ratio < 0.60:
                    rep_penalty = 3.0 * (0.60 - unique_trigram_ratio)

        # 4. Spatial-vocabulary density (phrases are removed once matched, so no double counting)
        SPATIAL_PHRASES = [
            "to the left of", "to the right of", "left side", "right side",
            "in front of", "in the foreground", "in the background", "on top of",
            "adjacent to", "next to", "overlapping with", "no overlap",
            "no occlusion", "between them", "top left", "top right",
            "bottom left", "bottom right", "upper left", "upper right",
            "lower left", "lower right", "frame of reference"
        ]
        GROUNDING_KEYWORDS = {
            "behind", "front", "foreground", "background", "left", "right",
            "above", "below", "top", "bottom", "touching", "overlapping",
            "overlap", "occlusion", "occluded", "adjacent", "near", "far",
            "depth", "center", "grid", "coordinate", "middle", "side",
            "upper", "lower", "row", "column", "quadrant", "position",
            "located", "location", "between", "spatial", "grounding",
            "projection", "deduction", "count", "counting", "total",
            "shape", "smaller", "smallest", "bigger", "size", "larger",
            "largest", "small", "big", "same", "scale"
        }

        temp_text = cot_lower
        matched_phrase_count = 0
        for phrase in SPATIAL_PHRASES:
            matches = len(re.findall(r"\b" + re.escape(phrase) + r"\b", temp_text))
            if matches > 0:
                matched_phrase_count += matches
                temp_text = re.sub(r"\b" + re.escape(phrase) + r"\b", "", temp_text)

        remaining_words = re.findall(r"\b\w+\b", temp_text)
        matched_word_count = sum(1 for w in remaining_words if w in GROUNDING_KEYWORDS)
        term_density = w2 * ((matched_phrase_count + matched_word_count) / n_total_words)

        # 5. Gaussian length penalty around n_opt words
        term_penalty = w3 * (
            1.0 - math.exp(-((n_total_words - n_opt) ** 2) / (2 * (sigma**2)))
        )

        score = term_bbox + term_density + term_structure - term_penalty - rep_penalty
        return round(float(score), 4)

    def _select_representative_cot(
        self, candidate_cots: List[str]
    ) -> Tuple[str, float]:
        """Candidate rationale with the highest spatial-grounding score (score clipped at 0)."""
        if not candidate_cots:
            return "", 0.0

        scored_cots = [
            (cot, self._calculate_spatial_score(cot)) for cot in candidate_cots
        ]

        scored_cots.sort(key=lambda x: x[1], reverse=True)
        best_cot, best_score = scored_cots[0]
        return best_cot.strip(), max(0.0, best_score)

    # =========================================================================
    # Phase 1: Raw K-Response Generation & Storage
    # =========================================================================

    # ------------------------------------------------------------------ chunk-level checkpoint of the raw samples
    @staticmethod
    def _load_partial(path: Path, raw_items: List[Dict[str, Any]], header: Dict[str, Any]) -> List[List[str]]:
        """Samples already generated by an interrupted run of the SAME pool (same K, temperature, items)."""
        if not path.exists():
            return []
        done: List[List[str]] = []
        try:
            with open(path, "r", encoding="utf-8") as f:
                if json.loads(f.readline()) != header:
                    raise ValueError("header mismatch")
                for line in f:
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        break  # last line truncated by a kill
                    i = len(done)
                    if i >= len(raw_items) or rec.get("task_id") != raw_items[i].get("task_id"):
                        raise ValueError("items do not match")
                    done.append(rec["k_responses"])
        except (ValueError, OSError) as err:
            logger.warning(f"[RESUME] Discarding stale partial samples ({err}): {path.name}")
            path.unlink(missing_ok=True)
            return []
        if done:
            logger.info(f"[RESUME] {len(done)}/{len(raw_items)} items already generated in {path.name}")
        return done

    @staticmethod
    def _append_partial(path: Path, header: Dict[str, Any], items: List[Dict[str, Any]], samples: List[List[str]]) -> None:
        new_file = not path.exists()
        with open(path, "a", encoding="utf-8") as f:
            if new_file:
                f.write(json.dumps(header) + "\n")
            for item, responses in zip(items, samples):
                f.write(json.dumps({"task_id": item.get("task_id"), "k_responses": responses}, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def _sample(self, payloads: List[Dict[str, Any]], n: int, temperature: float) -> List[List[str]]:
        """``n`` samples per payload at ``temperature``; the provider temperature is always restored."""
        previous = self.provider.get_temperature()
        self.provider.set_temperature(temperature)
        try:
            samples = self.provider.predict_batch_n(payloads, n=n, max_workers=self.max_workers)
        finally:
            self.provider.set_temperature(previous)
        # A rationale cut by max_tokens must never become an in-context example (and the raw cache is plain JSON,
        # so the ``truncated`` flag would be lost): replace it with "" -> UNKNOWN -> ignored by GT filter and vote.
        n_cut = 0
        cleaned: List[List[str]] = []
        for item_samples in samples:
            row = []
            for text in item_samples:
                if getattr(text, "truncated", False):
                    n_cut += 1
                    text = ""
                row.append(text)
            cleaned.append(row)
        if n_cut:
            total = sum(len(r) for r in cleaned)
            logger.warning(f"[SCoRE] {n_cut}/{total} samples hit max_tokens and were discarded. "
                           f"Raise max_tokens (and check max_model_len).")
        return cleaned

    def generate_raw_k_responses(
        self, raw_items: List[Dict[str, Any]], chunk_size: Optional[int] = None, partial_path: Optional[Path] = None,
    ) -> List[Dict[str, Any]]:
        """K samples per item (K=1 is greedy).

        With vLLM the K samples of an item come from ONE request (parallel sampling) and share its prefill and
        its decoded images; other providers get K copies of the payload. Each call carries about ``chunk_size``
        completions (``chunk_size // K`` items), which bounds the engine and host memory for any K.

        With ``partial_path`` every finished chunk is appended to disk, so a kill (OOM, time limit) loses at most
        one chunk instead of the whole pool; the next run resumes from the last complete chunk.
        """
        if not raw_items:
            return []
        chunk_size = chunk_size or self.chunk_completions
        k = self.iterations
        temperature = 0.0 if k == 1 else self.temperature
        items_per_call = max(1, chunk_size // k)
        header = {"k": k, "temperature": temperature, "n_items": len(raw_items)}

        samples = self._load_partial(partial_path, raw_items, header) if partial_path else []
        logger.info(f"[INFERENCE] K-sample generation: {k} samples/item for {len(raw_items)} items "
                    f"(temperature {temperature}, {items_per_call} items per call, {len(samples)} already done)...")
        payloads = [self._build_single_item_payload(item) for item in raw_items[len(samples):]]
        offset = len(samples)
        for start in range(0, len(payloads), items_per_call):
            end = min(start + items_per_call, len(payloads))
            logger.info(f"Processing items {offset + start}-{offset + end} / {len(raw_items)}...")
            chunk = self._sample(payloads[start:end], k, temperature)
            samples.extend(chunk)
            if partial_path:
                self._append_partial(partial_path, header, raw_items[offset + start:offset + end], chunk)
            log_memory(f"after items {offset + end}/{len(raw_items)}")

        return [{"item": item, "k_responses": responses} for item, responses in zip(raw_items, samples)]

    # =========================================================================
    # Phase 2: Filtering & CoT Assembly (GT-Guided vs No-GT Logic)
    # =========================================================================

    def _process_k_responses(
        self, item: Dict[str, Any], k_responses: List[str]
    ) -> Tuple[str, Dict[str, Any]]:
        """Evaluates the K responses of one item: returns the selected rationale and its metadata."""
        parsed_results = []
        options = item.get("options", {})

        for resp in k_responses:
            letter, raw_cot = _parse_cot_and_answer(resp, options=options)
            parsed_results.append({
                "letter": letter,
                "raw_text": raw_cot,
            })

        metadata: Dict[str, Any] = {
            "k_samples": len(k_responses),
            "mode": self.mode,
            "parsed_results": parsed_results,
        }

        # Minimum spatial-grounding score for a PASS status
        grounded_flag = 0.3

        # ---------------------------------------------------------------------
        # MODE 1: GT-Guided Filtering
        # ---------------------------------------------------------------------
        if self.mode == "GT-Guided":
            gt_letter = (item.get("answer_letter") or item.get("answer") or "").strip().upper()
            matching_results = [r for r in parsed_results if r["letter"] == gt_letter]

            match_count = len(matching_results)
            accuracy_ratio = match_count / len(k_responses) if k_responses else 0.0

            metadata["gt_letter"] = gt_letter
            metadata["gt_match_count"] = match_count
            metadata["gt_match_ratio"] = round(accuracy_ratio, 2)

            if matching_results:
                candidate_cots = [r["raw_text"] for r in matching_results]
                selected_reasoning, grounded = self._select_representative_cot(candidate_cots)
                metadata["status"] = "PASS" if accuracy_ratio >= 0.5 else "LOW_ACCURACY"
                metadata["status"] = metadata["status"] if grounded>=grounded_flag else "LOW_SPATIAL_GROUNDING"
                metadata["CoT_Score"] = grounded
            else:
                logger.warning(f"Item ID {item.get('task_id', 'N/A')}: 0/{len(k_responses)} samples matched GT '{gt_letter}'.")
                fallback = parsed_results[0] if parsed_results else {"raw_text": "", "letter": gt_letter}
                selected_reasoning = fallback["raw_text"]
                metadata["status"] = "GT_MISMATCH_FALLBACK"

            return selected_reasoning, metadata

        # ---------------------------------------------------------------------
        # MODE 2: No-GT Majority Voting
        # ---------------------------------------------------------------------
        else:
            extracted_letters = [r["letter"] for r in parsed_results if r["letter"] != "UNKNOWN"]
            letter_counts = Counter(extracted_letters)

            if not letter_counts:
                metadata["status"] = "NO_VALID_EXTRACTED_ANSWERS"
                metadata["consensus_confidence"] = 0.0
                fallback = parsed_results[0] if parsed_results else {"raw_text": "", "letter": ""}
                selected_reasoning = fallback['raw_text']
                return selected_reasoning, metadata

            winning_letter, winning_count = letter_counts.most_common(1)[0]
            consensus_confidence = winning_count / len(k_responses)

            matching_results = [r for r in parsed_results if r["letter"] == winning_letter]
            candidate_cots = [r["raw_text"] for r in matching_results]
            selected_reasoning, grounded = self._select_representative_cot(candidate_cots)

            metadata["vote_distribution"] = dict(letter_counts)
            metadata["majority_letter"] = winning_letter
            metadata["majority_votes"] = winning_count
            metadata["consensus_confidence"] = round(consensus_confidence, 2)
            metadata["status"] = "PASS" if consensus_confidence >= 0.5 else "LOW_CONSENSUS"
            metadata["status"] = metadata["status"] if grounded>=grounded_flag else "LOW_SPATIAL_GROUNDING"
            metadata["CoT_Score"] = grounded

            return selected_reasoning, metadata

    def apply_mode_filtering(
        self, raw_containers: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Applies GT or No-GT evaluation over raw K-responses."""
        processed_items = []
        for container in raw_containers:
            item = container["item"]
            k_resps = container["k_responses"]

            selected_cot, metadata = self._process_k_responses(item, k_resps)

            processed_item = dict(item)
            processed_item["cot"] = selected_cot
            processed_item["self_consistency_metadata"] = metadata
            processed_items.append(processed_item)

        return processed_items

    # ------------------------------------------------------------------ raw K-response cache
    @staticmethod
    def _write_json_atomic(data: Any, path: Path) -> None:
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(tmp, path)

    def _derive_from_larger_k(self, raw_cache_file: Path) -> Optional[List[Dict[str, Any]]]:
        """Slices the first K responses out of the smallest cache with K' > K (see ``nested_k``)."""
        m = re.match(r"^(?P<prefix>.+)_(?P<k>\d+)_raw_k_responses\.json$", raw_cache_file.name)
        if not (self.nested_k and self.iterations > 1 and m):
            return None
        sibling = re.compile(rf"^{re.escape(m['prefix'])}_(\d+)_raw_k_responses\.json$")
        larger = sorted(
            (int(sm.group(1)), p)
            for p in raw_cache_file.parent.iterdir()
            if (sm := sibling.match(p.name)) and int(sm.group(1)) > self.iterations and p.stat().st_size > 0
        )
        for k_big, path in larger:  # smallest larger K first: cheapest to load
            with open(path, "r", encoding="utf-8") as f:
                containers = json.load(f)
            sliced = [{**c, "k_responses": c["k_responses"][: self.iterations]} for c in containers]
            if all(len(c["k_responses"]) == self.iterations for c in sliced):
                logger.info(f"[NESTED-K] Derived K={self.iterations} from the K={k_big} cache: {path.name}")
                return sliced
        return None

    def _load_or_generate_raw(self, raw_context_path: Union[str, Path], raw_cache_file: Path) -> List[Dict[str, Any]]:
        """Raw K responses: cache hit -> nested-K derivation -> generation (the only path that needs the model)."""
        if raw_cache_file.exists() and raw_cache_file.stat().st_size > 0:
            logger.info(f"[CACHE HIT] Loading raw K-responses from: {raw_cache_file}")
            with open(raw_cache_file, "r", encoding="utf-8") as f:
                return json.load(f)

        containers = self._derive_from_larger_k(raw_cache_file)
        if containers is None:
            logger.info(f"Generating raw K-responses from: {raw_context_path}")
            raw_items = list(JSONStreamWriter.iter_json_items(Path(raw_context_path)))
            partial = raw_cache_file.with_name(raw_cache_file.name + ".partial")
            containers = self.generate_raw_k_responses(raw_items, partial_path=partial)
        self._write_json_atomic(containers, raw_cache_file)
        raw_cache_file.with_name(raw_cache_file.name + ".partial").unlink(missing_ok=True)
        logger.info(f"Raw K-responses cached to: {raw_cache_file}")
        return containers

    def prepare_context_pool(
        self,
        raw_context_path: Union[str, Path],
        output_path: Union[str, Path],
        temperature: Optional[float] = None,
        model_name: Optional[str] = "None",
        dataset_name: Optional[str] = "None",
        raw_cache_path: Optional[Union[str, Path]] = None,
    ) -> Path:
        """Builds the refined context pool (selected CoT + status per item) and returns its path.

        GT-Guided and No-GT share the same raw cache, so the second mode never needs the model.
        """
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        if temperature is not None:
            self.temperature = temperature

        if out_file.exists() and out_file.stat().st_size > 0:
            logger.info(f"Refined context pool already cached at: {out_file}")
            return out_file

        raw_cache_file = (
            Path(raw_cache_path)
            if raw_cache_path
            else out_file.parent / f"{model_name}_{dataset_name}_{self.iterations}_raw_k_responses.json"
        )
        raw_containers = self._load_or_generate_raw(raw_context_path, raw_cache_file)
        items_with_cot = self.apply_mode_filtering(raw_containers)

        self._write_json_atomic(items_with_cot, out_file)
        logger.info(f"Saved refined context pool ({len(items_with_cot)} items, mode='{self.mode}') to: {out_file}")
        return out_file
