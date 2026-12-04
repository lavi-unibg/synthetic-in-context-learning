"""Provider factories and per-model vLLM engine settings.

Kept out of the pipeline entry point so that the spawned worker processes can import them cleanly.

Environment variables:
    USE_VLLM                 "true" -> local vLLM engine (GPU); otherwise an OpenAI-compatible HTTP server
    VLM_INFERENCE_ENDPOINT   base URL of that server (default http://127.0.0.1:11434/v1, i.e. Ollama)
    VLMSA_VLLM_KWARGS        JSON dict of extra vLLM ``LLM(...)`` arguments, merged over MODEL_ENGINE_CONFIGS
"""

import json
import os

from vlmsa.inference.image_config import ImageConfig
from vlmsa.inference.providers import APIVLMProvider, CrossModalEmbeddingProvider, VLLMOfflineProvider
from vlmsa.log import logger

VLM_API_ENDPOINT = os.environ.get("VLM_INFERENCE_ENDPOINT", "http://127.0.0.1:11434/v1")
USE_VLLM_NATIVE = os.environ.get("USE_VLLM", "false").lower() == "true"

_IMG10 = {"image": 10}
MODEL_ENGINE_CONFIGS = {
    "microsoft/Phi-3.5-vision-instruct": {"max_model_len": 18432, "limit_mm_per_prompt": _IMG10},
    "Qwen/Qwen2-VL-7B-Instruct": {"max_model_len": 8192, "limit_mm_per_prompt": _IMG10},
    "Qwen/Qwen2.5-VL-7B-Instruct": {"max_model_len": 8192, "limit_mm_per_prompt": _IMG10},
    "llava-hf/llava-onevision-qwen2-7b-ov-hf": {
        "max_model_len": 8192,
        "mm_processor_kwargs": {
            "image_aspect_ratio": "square",
        },
        "limit_mm_per_prompt": _IMG10,
    },
    "llava-hf/llava-1.5-7b-hf": {"max_model_len": 8192, "limit_mm_per_prompt": _IMG10},
    "llava-hf/llava-v1.6-mistral-7b-hf": {
        "max_model_len": 18432,
        "limit_mm_per_prompt": _IMG10,
    },
    "OpenGVLab/InternVL2_5-8B": {
        # InternVL2.5 needs the slow InternLM tokenizer; download it with the other models if you use this entry.
        "tokenizer": "internlm/internlm2_5-7b-chat",
        "tokenizer_mode": "slow",
        "max_model_len": 8192,
        "limit_mm_per_prompt": _IMG10,
    },
    "allenai/Molmo-7B-D-0924": {"max_model_len": 8192, "limit_mm_per_prompt": _IMG10},
    "mistralai/Pixtral-12B-2409": {"limit_mm_per_prompt": _IMG10, "max_model_len": 8192, "tokenizer_mode": "slow"},
    "meta-llama/Llama-3.2-11B-Vision-Instruct": {"limit_mm_per_prompt": _IMG10, "max_model_len": 8192},
}


def _is_qwen_vl(model_name: str) -> bool:
    name = model_name.lower()
    return "qwen2" in name and "vl" in name


def max_images_per_prompt(model_name: str) -> int:
    """``limit_mm_per_prompt["image"]`` of the engine (vLLM's default when unset is 1)."""
    return int(engine_kwargs(model_name).get("limit_mm_per_prompt", {}).get("image", 1))


def image_provider_kwargs(model_name: str) -> dict:
    """Pixel budgets of the images (``ImageConfig`` from ``VLMSA_IMAGE_CONFIG``, set by the pipeline)."""
    target, ctx = ImageConfig.from_env().for_model(model_name)
    return {"max_image_pixels": target, "context_max_pixels": ctx}


def engine_kwargs(model_name: str) -> dict:
    """Per-model engine settings, optionally overridden for experiments without touching the code:
    ``export VLMSA_VLLM_KWARGS='{"max_num_seqs": 64, "disable_mm_preprocessor_cache": true}'``"""
    base = dict(MODEL_ENGINE_CONFIGS.get(model_name, {}))
    if _is_qwen_vl(model_name):
        # The images are already down-scaled to the budget; telling the Qwen processor too lowers vLLM's worst-case
        # accounting per image from 16384 tokens (its default max_pixels) to what is really possible here.
        target, ctx = ImageConfig.from_env().for_model(model_name)
        base["mm_processor_kwargs"] = {**base.get("mm_processor_kwargs", {}), "max_pixels": max(target, ctx or 0)}
    extra = json.loads(os.environ.get("VLMSA_VLLM_KWARGS", "{}") or "{}")
    return {**base, **extra}


def generative_provider_factory(model_name: str):
    """vLLM when ``USE_VLLM=true``, the OpenAI-compatible HTTP API otherwise. A vLLM start-up error is re-raised."""
    if USE_VLLM_NATIVE:
        try:
            return VLLMOfflineProvider(model_name=model_name, vllm_kwargs=engine_kwargs(model_name), **image_provider_kwargs(model_name))
        except Exception as err:
            logger.error(f"vLLM failed to start for '{model_name}': {err}")
            raise
    return APIVLMProvider(base_url=VLM_API_ENDPOINT, model_name=model_name)


def cross_modal_provider_factory(model_name: str):
    return CrossModalEmbeddingProvider(model_name=model_name)
