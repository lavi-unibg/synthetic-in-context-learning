"""
Payload construction: model-agnostic prompt text + ordered image paths for one evaluation task.
"""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from vlmsa.inference.rag import build_prompt

DEFAULT_SYSTEM_PROMPT = (
    "You are an expert Visual Question Answering (VQA) assistant specializing in spatial awareness and scene understanding.\n\n"
    "INSTRUCTIONS:\n"
    "1. You will receive multiple-choice questions regarding attached images.\n"
    "2. If example questions ('--- EXAMPLE X ---') are provided, use them as guidance for the task pattern.\n"
    "3. Focus your final decision strictly on the '--- TARGET QUESTION ---'.\n"
    "4. Images are referenced sequentially as Image #1, Image #2, etc., matching the provided image attachments in order.\n\n"
)


def prepare_task_payload(
    task: Dict[str, Any],
    context_pool_indexed: Optional[List[Dict[str, Any]]] = None,  # examples already selected by the retrieval
    num_rag_examples: int = 0,
    system_prompt: Optional[str] = None,
    include_cot: bool = True,
    image_in_context: bool = False,
    retrieval_metadata: Optional[Dict[str, Any]] = None,
    reasoning: Optional[bool] = None,
) -> Dict[str, Any]:
    """Builds the payload consumed by the providers (``prompt``, ``image_paths``, ``system_prompt``, ...)."""
    ctx_examples = (context_pool_indexed or [])[:num_rag_examples] if num_rag_examples > 0 else []

    prompt_text, image_paths = build_prompt(
        target_task=task,
        context_examples=ctx_examples,
        include_cot=include_cot,
        image_in_context=image_in_context,
        reasoning=reasoning,
    )

    image_paths = [str(Path(p)) for p in image_paths]

    # Fail early on missing images instead of in the middle of a batch.
    missing_paths = [p for p in image_paths if not os.path.exists(p)]
    if missing_paths:
        raise FileNotFoundError(f"[Payload Error] images not found: {missing_paths}")

    return {
        "task": task,
        "prompt": prompt_text,
        "image_paths": image_paths,
        "system_prompt": system_prompt or DEFAULT_SYSTEM_PROMPT,
        "context_used_ids": [c.get("task_id") for c in ctx_examples if "task_id" in c],
        "retrieval_metadata": retrieval_metadata or {},
    }