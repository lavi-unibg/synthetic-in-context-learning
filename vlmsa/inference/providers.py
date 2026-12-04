"""
Inference providers.

    VLLMOfflineProvider          vLLM offline engine (generative VLMs on GPU): the production path
    APIVLMProvider               OpenAI-compatible HTTP servers (Ollama, LM Studio, llama-server)
    CrossModalEmbeddingProvider  CLIP / SigLIP scoring of the answer options

Common interface (see :class:`BaseVLMProvider`): ``predict_batch`` for one answer per payload and
``predict_batch_n`` for ``n`` independent samples per payload. vLLM implements the latter with parallel
sampling (``SamplingParams(n=K)``): the item is built, its images decoded and pre-processed ONCE and the K samples
come from one call. Whether they also share the prompt prefill depends on the engine: yes on vLLM V1 and for
text-only models with prefix caching; NO on V0 with multimodal models (e.g. vLLM 0.7.x, where ``n>1`` is K
independent requests and prefix caching is disabled for multimodal models). Every other provider falls back to
K copies of the payload.

Memory: the vLLM engine runs the model in its own EngineCore process; ``cleanup()`` shuts that process down
explicitly. The pipeline additionally runs every model in a fresh ``spawn`` process, so the GPU is fully
released when the process exits even if a stray reference survives.
"""

from __future__ import annotations

import concurrent.futures
import gc
import hashlib
import os
import re
import random
import time
from abc import ABC, abstractmethod
from glob import glob
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

# Offline defaults (models are pre-downloaded with src/download_models.py); values already set in the environment win.
# The cache location follows the standard Hugging Face variables (HF_HOME / HF_HUB_CACHE).
for _key, _val in {
    "VLLM_ALLOW_LONG_MAX_MODEL_LEN": "1",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
}.items():
    os.environ.setdefault(_key, _val)

from vlmsa.inference.image_cache import ImageCache  # noqa: E402
from vlmsa.inference.memlog import log_memory  # noqa: E402
from vlmsa.inference.prompt_engine import VLMPromptEngine  # noqa: E402
from vlmsa.log import logger  # noqa: E402

DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."
GREEDY_EPS = 1e-5  # vLLM treats temperature < 1e-5 as greedy
# vLLM (V0) pre-processes EVERY request of a ``generate`` call when it is queued, and keeps the resulting pixel tensors in
# host RAM until the request finishes: ~3-7 MB per image for LLaVA-1.6 / Phi-3.5 (up to 5 float32 tiles). 512 prompts of ONE
# image take ~3.5 GB, 512 prompts with 10 images (in-context examples + target) ~35 GB.
# Each engine call is therefore bounded by prompts AND by images.
DEFAULT_MAX_IMAGES_PER_CHUNK = 512  # override: VLMSA_MAX_IMAGES_PER_CHUNK
DEFAULT_MAX_TOKENS = 2048  # reasoning (CoT + answer) must finish well inside this: truncation is flagged, never silent


class GeneratedText(str):
    """A completion plus what the engine measured about it.

    Behaves exactly like ``str`` everywhere (so no consumer changes); ``inference`` reads the attributes:
        truncated        the engine cut it (``finish_reason == "length"``)
        prompt_tokens    length of the prompt as tokenised by the engine, image tokens included (None if unknown)
        prompt_too_long  the engine REJECTED the prompt and it was NOT run (the text is empty); ``reject_reason`` says why:
                         "context" (longer than ``max_model_len``) or "images" (more images than ``limit_mm_per_prompt``)
    """

    truncated: bool = False
    prompt_tokens: Optional[int] = None
    prompt_too_long: bool = False
    reject_reason: Optional[str] = None

    def __new__(cls, text: str, truncated: bool = False, prompt_tokens: Optional[int] = None, prompt_too_long: bool = False,
                reject_reason: Optional[str] = None):
        obj = super().__new__(cls, text)
        obj.truncated = bool(truncated)
        obj.prompt_tokens = prompt_tokens
        obj.prompt_too_long = bool(prompt_too_long)
        obj.reject_reason = reject_reason
        return obj


class _TooLong:
    """Marker returned in place of a RequestOutput for a prompt the engine rejected (see ``GeneratedText.reject_reason``)."""

    def __init__(self, tokens: Optional[int], reason: str = "context"):
        self.tokens = tokens
        self.reason = reason


def _hf_hub_cache() -> str:
    """Hub cache directory, resolved like huggingface_hub does (HF_HUB_CACHE > HF_HOME/hub > ~/.cache/huggingface/hub)."""
    if os.environ.get("HF_HUB_CACHE"):
        return os.environ["HF_HUB_CACHE"]
    home = os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
    return home if home.rstrip("/\\").endswith("hub") else os.path.join(home, "hub")


def get_local_snapshot(model_id: str) -> str:
    """Path of the cached HF snapshot, so that inference never touches the network."""
    if os.path.exists(model_id):
        return model_id
    hub = _hf_hub_cache()
    pattern = os.path.join(hub, "models--" + model_id.replace("/", "--"), "snapshots", "*")
    snapshots = glob(pattern)
    if snapshots and os.path.isdir(snapshots[0]):
        logger.info(f"Resolved local snapshot path: {snapshots[0]}")
        return snapshots[0]
    logger.warning(f"Snapshot not found in {pattern}. Falling back to the model id: {model_id}")
    return model_id


def _unpack_payload(item: Dict[str, Any]) -> Tuple[Optional[str], str, List[str]]:
    """(system prompt, prompt text, image paths) of a payload; the nested ``task`` dict has precedence."""
    task = item.get("task", item)
    return (
        task.get("system_prompt") or item.get("system_prompt"),
        task.get("prompt") or item.get("prompt", ""),
        task.get("image_paths") or item.get("image_paths", []),
    )


# ===================================================================
# Interface
# ===================================================================
class BaseVLMProvider(ABC):
    """Abstract provider. Subclasses must set ``model_name``."""

    model_name: str

    @abstractmethod
    def predict_task(self, payload: Dict[str, Any]) -> str:
        """One answer for one payload."""

    @abstractmethod
    def predict_batch(self, payloads: List[Dict[str, Any]], max_workers: int = 1) -> List[str]:
        """One answer per payload."""

    @abstractmethod
    def set_temperature(self, new_temp: float) -> None: ...

    @abstractmethod
    def get_temperature(self) -> float: ...

    def predict_batch_n(self, payloads: List[Dict[str, Any]], n: int, max_workers: int = 1) -> List[List[str]]:
        """``n`` independent samples per payload (``result[i]`` belongs to ``payloads[i]``).

        Generic implementation: ``n`` copies of every payload through ``predict_batch``.
        Providers with native parallel sampling override it.
        """
        flat = [p for p in payloads for _ in range(n)]
        answers = self.predict_batch(flat, max_workers=max_workers)
        return [answers[i * n:(i + 1) * n] for i in range(len(payloads))]

    def predict(self, prompt: str, image_paths: List[str | Path], system_prompt: Optional[str] = None) -> str:
        """Convenience wrapper for a single call."""
        return self.predict_task({"prompt": prompt, "image_paths": image_paths, "system_prompt": system_prompt})

    def cleanup(self) -> None:
        """Releases GPU / host memory. Idempotent; a no-op for providers that hold no model."""

    def __enter__(self) -> "BaseVLMProvider":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.cleanup()


# ===================================================================
# PROVIDER 1: vLLM offline engine
# ===================================================================
class VLLMOfflineProvider(BaseVLMProvider):
    """Offline vLLM engine with multi-image prompts, shared image decoding and parallel sampling."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        max_model_len: int = 8192,
        gpu_memory_utilization: float = 0.90,
        temperature: float = 0.0,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        limit_mm_per_prompt: int = 10,
        enable_prefix_caching: bool = True,
        parallel_sampling: Optional[bool] = None,
        max_image_pixels: int = 224 * 224,
        context_max_pixels: Optional[int] = None,
        batch_size: int = 512,
        max_images_per_chunk: Optional[int] = None,
        image_cache_entries: int = 256,
        vllm_kwargs: Optional[Dict[str, Any]] = None,
    ):
        """
        Args:
            model_name: HF identifier or local snapshot path.
            temperature / max_tokens: default sampling settings (``set_temperature`` changes the former).
            limit_mm_per_prompt: maximum images per prompt (overridable through ``vllm_kwargs``).
            enable_prefix_caching: reuse the KV cache of shared prompt prefixes. It is what lets the K samples of a
                prompt share one prefill in vLLM V1 (default there). vLLM V0 force-disables it for multimodal models
                (it logs a warning at start-up; harmless).
            parallel_sampling: use ``SamplingParams(n=K)`` in ``predict_batch_n``. ``False`` sends K independent copies
                of every prompt instead, which makes a host-memory or speed comparison possible.
                Default: environment variable ``VLMSA_PARALLEL_SAMPLING`` (``0`` disables), otherwise on.
            max_image_pixels: the TARGET image is down-scaled to at most this many pixels (aspect ratio kept, never up-scaled).
            context_max_pixels: same for the images of the in-context examples (None = same as the target).
            batch_size: prompts handed to the engine per call; bounds the decoded images held in host memory.
            image_cache_entries: size of the LRU cache of decoded images.
            vllm_kwargs: extra ``LLM(...)`` engine arguments (take precedence over the above).
        """
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.batch_size = batch_size
        self.max_images_per_chunk = int(max_images_per_chunk or os.environ.get("VLMSA_MAX_IMAGES_PER_CHUNK", DEFAULT_MAX_IMAGES_PER_CHUNK))
        self.parallel_sampling = (os.environ.get("VLMSA_PARALLEL_SAMPLING", "1") != "0") if parallel_sampling is None else parallel_sampling
        self.llm: Any = None
        self.tokenizer: Any = None
        self._closed = False
        self._logged_first_prompt = False
        self._warned_greedy_n = False
        self.images = ImageCache(max_pixels=max_image_pixels, max_entries=image_cache_entries)
        self.context_max_pixels = context_max_pixels

        from vllm import LLM, SamplingParams

        self._sampling_params_cls = SamplingParams
        logger.info(f"Initializing vLLM engine for model: {model_name}")

        args: Dict[str, Any] = {
            "model": get_local_snapshot(model_name),
            "trust_remote_code": True,
            "max_model_len": max_model_len,
            "gpu_memory_utilization": gpu_memory_utilization,
            "enable_prefix_caching": enable_prefix_caching,
        }
        if limit_mm_per_prompt > 0:
            args["limit_mm_per_prompt"] = {"image": limit_mm_per_prompt}
        if vllm_kwargs:
            logger.info(f"Applying custom vLLM engine kwargs: {vllm_kwargs}")
            args.update(vllm_kwargs)

        self.llm = self._init_engine(LLM, args)
        log_memory(f"engine ready: {model_name}")
        try:
            self.tokenizer = self.llm.get_tokenizer()
        except Exception as err:
            logger.debug(f"Could not retrieve the tokenizer from the vLLM engine: {err}")

    @staticmethod
    def _init_engine(llm_cls: Any, args: Dict[str, Any]) -> Any:
        """Engine start-up with the fallbacks needed by architectures that do not support every option."""
        try:
            return llm_cls(**args)
        except ValueError as err:
            msg = str(err)
            if "limit_mm_per_prompt" in msg:
                logger.warning("limit_mm_per_prompt is unsupported by this model: retrying without it.")
                args.pop("limit_mm_per_prompt", None)
            elif "prefix" in msg.lower() and "enable_prefix_caching" in args:
                logger.warning("Prefix caching is unsupported by this model/engine: retrying without it.")
                args.pop("enable_prefix_caching")
            else:
                raise
            return llm_cls(**args)
        except Exception as err:
            logger.warning(f"Engine start-up failed ({err}). Retrying with tokenizer_mode='slow' and no multimodal limit...")
            args.pop("limit_mm_per_prompt", None)
            args["tokenizer_mode"] = "slow"
            return llm_cls(**args)

    # ------------------------------------------------------------------ sampling configuration
    def set_temperature(self, new_temp: float) -> None:
        self.temperature = new_temp

    def get_temperature(self) -> float:
        return self.temperature

    # ------------------------------------------------------------------ generation
    def _build_input(self, item: Dict[str, Any]) -> Dict[str, Any]:
        system, prompt, image_paths = _unpack_payload(item)
        budgets = None
        if self.context_max_pixels and len(image_paths) > 1:  # the target image is always the last one (rag.build_prompt)
            budgets = [self.context_max_pixels] * (len(image_paths) - 1) + [None]
        images = self.images.load_many(image_paths, budgets)
        text = VLMPromptEngine.format_single_prompt(
            sys_prompt=system or DEFAULT_SYSTEM_PROMPT, prompt_text=prompt, images=images,
            processor=None, tokenizer=self.tokenizer, model_name=self.model_name,
        )
        vllm_input: Dict[str, Any] = {"prompt": text}
        if images:
            vllm_input["multi_modal_data"] = {"image": images if len(images) > 1 else images[0]}
        return vllm_input

    @staticmethod
    def _exchangeable(samples: List[str], key: str) -> List[str]:
        """Deterministically shuffles the ``n`` samples of one prompt.

        vLLM may return parallel samples ordered (by likelihood in some versions/paths); consumers rely on
        them being exchangeable (``samples[:k]`` as a valid k-sample set, "first sample" selection).
        """
        if len(samples) < 2:
            return samples
        shuffled = list(samples)
        random.Random(hashlib.blake2b(key.encode(), digest_size=8).hexdigest()).shuffle(shuffled)
        return shuffled

    def generate(self, payloads: List[Dict[str, Any]], n: int = 1) -> List[List[str]]:
        """``n`` completions per payload from one call: each item is built and pre-processed once; the ``n`` samples
        share the prompt prefill where the engine supports it (vLLM V1 / prefix caching), see the module docstring."""
        if not payloads:
            return []
        n = max(1, int(n))
        greedy = self.temperature < GREEDY_EPS
        if greedy and n > 1 and not self._warned_greedy_n:
            logger.warning("n > 1 with temperature 0 (greedy): vLLM forbids it and the samples would be identical. "
                           "Generating once and repeating.")
            self._warned_greedy_n = True
        n_engine = 1 if greedy else n
        params = self._sampling_params_cls(temperature=self.temperature, max_tokens=self.max_tokens, n=n_engine)

        results: List[List[str]] = []
        for chunk in self._chunks(payloads):
            inputs = [self._build_input(p) for p in chunk]
            if not self._logged_first_prompt:
                logger.info(f"First prompt sent to the engine:\n{inputs[0]['prompt']}")
                self._logged_first_prompt = True
            for vllm_input, out in zip(inputs, self._run_engine(inputs, params)):
                if isinstance(out, _TooLong):
                    texts = [GeneratedText("", prompt_too_long=True, prompt_tokens=out.tokens, reject_reason=out.reason)] * n_engine
                else:
                    ptok = len(out.prompt_token_ids) if getattr(out, "prompt_token_ids", None) is not None else None
                    texts = [GeneratedText(c.text.strip(), truncated=(c.finish_reason == "length"), prompt_tokens=ptok)
                             for c in out.outputs[:n_engine]]
                results.append(texts * n if greedy else self._exchangeable(texts, vllm_input["prompt"]))
        return results

    def _chunks(self, payloads: List[Dict[str, Any]]) -> Iterator[List[Dict[str, Any]]]:
        """Consecutive chunks of at most ``batch_size`` prompts AND ``max_images_per_chunk`` images (a prompt with more images
        than the cap still goes alone). Order is preserved, so the results line up with ``payloads``."""
        cap = getattr(self, "max_images_per_chunk", DEFAULT_MAX_IMAGES_PER_CHUNK)
        chunk: List[Dict[str, Any]] = []
        images = 0
        for p in payloads:
            k = max(1, len(_unpack_payload(p)[2]))
            if chunk and (len(chunk) >= self.batch_size or images + k > cap):
                yield chunk
                chunk, images = [], 0
            chunk.append(p)
            images += k
        if chunk:
            yield chunk

    def _run_engine(self, inputs: List[Dict[str, Any]], params: Any) -> List[Any]:
        """``llm.generate`` that survives prompts the engine refuses to queue.

        vLLM 0.7.3 raises a ``ValueError`` while queuing the batch for either
          * "The prompt (total length N) is too long to fit into the model ..."   -> reason "context"
          * "You set image=K ... in `--limit-mm-per-prompt`, but passed M image items" -> reason "images"
        The whole call fails and the requests queued so far stay in the engine. Here the engine is drained, the batch
        is bisected, and only the offending prompt(s) come back as ``_TooLong`` (counted and reported by ``inference``),
        so one rejected prompt does not abort the experiment. Any other error is re-raised untouched.
        """
        try:
            return list(self.llm.generate(inputs, sampling_params=params))
        except ValueError as err:
            msg = str(err)
            if "too long to fit into the model" in msg:
                reason = "context"
            elif "limit-mm-per-prompt" in msg:
                reason = "images"
            else:
                raise
            self._drain_engine()
            if len(inputs) == 1:
                m = re.search(r"total length (\d+)", msg)
                return [_TooLong(int(m.group(1)) if m else None, reason)]
            mid = len(inputs) // 2
            return self._run_engine(inputs[:mid], params) + self._run_engine(inputs[mid:], params)

    def _drain_engine(self) -> None:
        engine = getattr(self.llm, "llm_engine", None)
        try:
            while engine is not None and engine.has_unfinished_requests():
                engine.step()  # outputs of the stale requests are discarded
        except Exception as err:  # pragma: no cover - defensive
            logger.warning(f"Could not drain the engine after an over-long prompt: {err}")

    def predict_task(self, payload: Dict[str, Any]) -> str:
        return self.generate([payload], n=1)[0][0]

    def predict_batch(self, payloads: List[Dict[str, Any]], max_workers: int = 1) -> List[str]:
        return [samples[0] for samples in self.generate(payloads, n=1)]

    def predict_batch_n(self, payloads: List[Dict[str, Any]], n: int, max_workers: int = 1) -> List[List[str]]:
        if not self.parallel_sampling:
            return super().predict_batch_n(payloads, n, max_workers)
        return self.generate(payloads, n=n)

    # ------------------------------------------------------------------ memory
    def cleanup(self) -> None:
        """Frees the VRAM deterministically. Idempotent.

        V1: the EngineCore client is shut down explicitly. V0: the executor reference is dropped. Then host-side state,
        distributed groups and the (already initialised) CUDA cache are released.
        """
        if self._closed:
            return
        self._closed = True
        llm, self.llm, self.tokenizer = self.llm, None, None
        logger.info(f"Image cache: {self.images.misses} decodes, {self.images.hits} reuses.")
        self.images.clear()

        engine = getattr(llm, "llm_engine", None)
        # V1: the model lives in a separate EngineCore process, closing its client frees the VRAM.
        core = getattr(engine, "engine_core", None)
        if core is not None and hasattr(core, "shutdown"):
            try:
                core.shutdown()
            except Exception as err:
                logger.debug(f"EngineCore shutdown skipped: {err}")
        # V0 (e.g. vLLM 0.7.x): the model lives in THIS process, owned by the executor. Its ``shutdown`` is a no-op
        # there, so the executor reference itself must be dropped for the weights to become collectable.
        executor = getattr(engine, "model_executor", None)
        if executor is not None:
            try:
                executor.shutdown()
            except Exception as err:
                logger.debug(f"Executor shutdown skipped: {err}")
            try:
                del engine.model_executor
            except Exception:
                pass
        del llm, engine, core, executor

        self._destroy_distributed_state()
        gc.collect()
        self._release_cuda_cache()
        log_memory(f"after cleanup of {self.model_name}")

    @staticmethod
    def _destroy_distributed_state() -> None:
        try:
            from vllm.distributed.parallel_state import destroy_distributed_environment, destroy_model_parallel

            destroy_model_parallel()
            destroy_distributed_environment()
        except Exception:
            pass
        try:
            import torch.distributed as dist

            if dist.is_available() and dist.is_initialized():
                dist.destroy_process_group()
        except Exception:
            pass

    @staticmethod
    def _release_cuda_cache() -> None:
        """Only touches CUDA if this process already has a context: calling ``synchronize`` in a process that
        never used the GPU (the vLLM V1 parent) would itself allocate a context and hold VRAM."""
        try:
            import torch

            if torch.cuda.is_available() and torch.cuda.is_initialized():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        except Exception:
            pass

    def __del__(self):
        try:
            self.cleanup()
        except Exception:
            pass


# ===================================================================
# PROVIDER 2: OpenAI-compatible HTTP API (Ollama, LM Studio, llama-server)
# ===================================================================
class APIVLMProvider(BaseVLMProvider):
    STOP_SEQUENCES = ["<|end|>", "<|user|>", "<|assistant|>", "<|endoftext|>", "\n---", "\nQuestion:", "\n\n--- EXAMPLE"]

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434/v1",
        model_name: str = "none",
        api_key: str = "EMPTY",
        temperature: float = 0.0,
        max_tokens: int = DEFAULT_MAX_TOKENS,           # enough for CoT + answer
        request_timeout: float = 300.0,
        max_retries: int = 3,
        backoff_factor: float = 2.0,      # retry delays: 2s, 4s, 8s...
        max_image_dim: int = 1024,
    ):
        from openai import APIConnectionError, APITimeoutError, InternalServerError, OpenAI

        self.model_name = model_name
        self.base_url = base_url
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.request_timeout = request_timeout
        self.max_retries = max_retries
        self.backoff_factor = backoff_factor
        self.max_image_dim = max_image_dim
        self._transient_errors = (APITimeoutError, APIConnectionError, InternalServerError)
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=request_timeout)

    def set_temperature(self, new_temp: float) -> None:
        self.temperature = new_temp

    def get_temperature(self) -> float:
        return self.temperature

    def _encode_image(self, path: str | Path) -> str:
        """Local image -> sanitised base64 JPEG data URL (EXIF-rotated, RGB, bounded size)."""
        import base64
        from io import BytesIO

        from PIL import Image, ImageOps

        resolved = Path(path).resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"Image not found at path: {resolved}")
        with Image.open(resolved) as img:
            img = ImageOps.exif_transpose(img)
            if img.mode != "RGB":
                img = img.convert("RGB")
            if max(img.size) > self.max_image_dim:
                img.thumbnail((self.max_image_dim, self.max_image_dim), Image.Resampling.LANCZOS)
            buffer = BytesIO()
            img.save(buffer, format="JPEG", quality=85)
        return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("utf-8")

    def _clear_kv_cache(self) -> bool:
        """Clears the KV cache of every llama-server / LM Studio slot (falls back to slot 0)."""
        import requests

        root = self.base_url.rstrip("/")
        root = root[:-3] if root.endswith("/v1") else root

        def clear(slot: Any) -> bool:
            return requests.post(f"{root}/slots/{slot}?action=clear", timeout=5).status_code == 200

        try:
            res = requests.get(f"{root}/slots", timeout=5)
            if res.status_code != 200:
                logger.warning(f"Could not fetch the slots list. Server status code: {res.status_code}")
                return False
            data = res.json()
            slots = data.get("slots", list(data.values())) if isinstance(data, dict) else data if isinstance(data, list) else []
            ids = [s.get("id", s.get("slot_id")) if isinstance(s, dict) else s for s in slots if isinstance(s, (dict, int, str))]
            ids = [i for i in ids if i is not None]
            if ids:
                for slot in ids:
                    clear(slot)
                logger.info(f"Cleared the KV cache of {len(ids)} active slot(s).")
                return True
            return clear(0)
        except Exception as err:
            try:
                clear(0)
                logger.info("Fallback: cleared the KV cache of slot 0.")
                return True
            except Exception:
                logger.warning(f"Failed to clear slots via endpoint: {err}")
        return False

    def predict_task(self, payload: Dict[str, Any]) -> str:
        """One request, retried with exponential backoff on transient errors."""
        system, prompt, image_paths = _unpack_payload(payload)
        max_tokens = payload.get("max_tokens", self.max_tokens)
        clean_prompt = prompt.replace("\n[IMAGE_PLACEHOLDER]", "").replace("[IMAGE_PLACEHOLDER]", "").strip()

        content = [{"type": "text", "text": clean_prompt}]
        content += [{"type": "image_url", "image_url": {"url": self._encode_image(p)}} for p in image_paths]
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": content}]

        for attempt in range(1, self.max_retries + 1):
            try:
                res = self.client.chat.completions.create(
                    model=self.model_name, messages=messages, temperature=self.temperature,
                    timeout=self.request_timeout, max_tokens=max_tokens, stop=self.STOP_SEQUENCES,
                )
                choice = res.choices[0]
                return GeneratedText((choice.message.content or "").strip(), truncated=(choice.finish_reason == "length"))
            except self._transient_errors as err:
                if attempt == self.max_retries:
                    logger.error(f"Persistent failure after {self.max_retries} attempts: {err}")
                    raise
                delay = self.backoff_factor ** attempt
                logger.warning(f"Attempt {attempt}/{self.max_retries} failed ({type(err).__name__}). Retrying in {delay:.1f}s...")
                time.sleep(delay)
            except Exception as err:
                logger.error(f"Non-retriable API exception: {err}")
                raise
        return "ERROR"

    def predict_batch(self, payloads: List[Dict[str, Any]], max_workers: int = 1) -> List[str]:
        self._clear_kv_cache()
        if max_workers <= 1:
            return [self.predict_task(p) for p in payloads]
        results = ["ERROR"] * len(payloads)
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(self.predict_task, p): i for i, p in enumerate(payloads)}
            for future in concurrent.futures.as_completed(futures):
                try:
                    results[futures[future]] = future.result()
                except Exception as err:
                    logger.error(f"API request permanently failed for index {futures[future]}: {err}")
        return results


# ===================================================================
# PROVIDER 3: cross-modal embedding scorer (CLIP, SigLIP)
# ===================================================================
class CrossModalEmbeddingProvider(BaseVLMProvider):
    """Picks the option whose "question + answer" text is closest to the image. Deterministic: the
    temperature is accepted for interface compatibility and ignored."""

    def __init__(self, model_name: str = "google/siglip-base-patch16-224", device: str = "cuda"):
        import torch
        from transformers import AutoModel, AutoProcessor

        self._torch = torch
        self.model_name = model_name
        self.device = device if torch.cuda.is_available() else "cpu"
        self._temperature = 0.0
        logger.info(f"Initializing CrossModalEmbeddingProvider for '{model_name}' on {self.device}")

        self.processor = AutoProcessor.from_pretrained(model_name)
        try:  # safetensors first (no torch.load), default weights otherwise
            model = AutoModel.from_pretrained(model_name, use_safetensors=True)
        except Exception as err:
            logger.warning(f"Loading '{model_name}' with use_safetensors=True failed ({err}); using default weights.")
            model = AutoModel.from_pretrained(model_name)
        self.model = model.to(self.device).eval()

    def set_temperature(self, new_temp: float) -> None:
        self._temperature = new_temp

    def get_temperature(self) -> float:
        return self._temperature

    def predict_task(self, payload: Dict[str, Any]) -> str:
        from PIL import Image

        torch = self._torch
        task = payload.get("task", payload)
        image_paths = task.get("image_paths") or payload.get("image_paths", [])
        image_path = task.get("image_path") or (image_paths[-1] if image_paths else None)
        options = task.get("options", {})
        if not options:
            return "UNKNOWN"
        letters = sorted(options)
        if not image_path or not Path(image_path).is_file():
            return letters[0]

        question = task.get("question", "")
        texts = [f"Question: {question} Answer: {options[letter]}" for letter in letters]
        with Image.open(Path(image_path).resolve()) as raw:
            inputs = self.processor(text=texts, images=raw.convert("RGB"), return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)
            if hasattr(outputs, "logits_per_image"):
                logits = outputs.logits_per_image[0]
            else:
                img = getattr(outputs, "image_embeds", None)
                txt = getattr(outputs, "text_embeds", None)
                if img is None or txt is None:
                    img = outputs.vision_model_output[1] if hasattr(outputs, "vision_model_output") else outputs[0]
                    txt = outputs.text_model_output[1] if hasattr(outputs, "text_model_output") else outputs[1]
                img = img / img.norm(dim=-1, keepdim=True)
                txt = txt / txt.norm(dim=-1, keepdim=True)
                logits = (img @ txt.T)[0]
        return letters[logits.argmax().item()]

    def predict_batch(self, payloads: List[Dict[str, Any]], max_workers: int = 1) -> List[str]:
        return [self.predict_task(p) for p in payloads]

    def cleanup(self) -> None:
        model, self.model, self.processor = getattr(self, "model", None), None, None
        del model
        gc.collect()
        VLLMOfflineProvider._release_cuda_cache()
