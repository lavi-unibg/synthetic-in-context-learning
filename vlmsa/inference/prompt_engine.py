"""Model-agnostic prompt formatting for Vision-Language Models.

``format_single_prompt`` renders (system prompt, text with image placeholders, images) with the tokenizer's
chat template, trying four message layouts in order and remembering, per model, the first one that works
(so the failing layouts are not retried for every prompt). A hand-written template is the last resort.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, List

from PIL import Image

from vlmsa.log import logger


class VLMPromptEngine:
    PLACEHOLDER_RE = re.compile(
        r"\[\s*IMAGE_PLACEHOLDER\s*\]|<\|image_\d+\|>|<\|image\|>|<image>|<\|image_pad\|>|\[IMG\]", re.IGNORECASE
    )
    # model name -> index of the chat-template layout that worked last time
    _layout_memo: Dict[str, int] = {}
    _warned_null_tokenizer = False

    # ------------------------------------------------------------------ model families / vision token
    @staticmethod
    def _is_phi_family(model_name: str) -> bool:
        mn = model_name.lower()
        return any(k in mn for k in ("phi-4", "phi4", "phi-3.5", "phi3.5"))

    @classmethod
    def get_vision_token(cls, processor: Any, tokenizer: Any, model_name: str) -> str:
        """Official image token of the model (inferred from its name, then from processor attributes)."""
        mn = model_name.lower()
        if cls._is_phi_family(model_name):
            return "<|image_1|>"
        if any(k in mn for k in ("llava", "gemma", "internv", "qwen")):
            return "<image>"
        if "llama" in mn and "vision" in mn:
            return "<|image|>"
        if "pixtral" in mn or "mistral" in mn:
            return "[IMG]"
        for obj in (processor, tokenizer):
            for attr in ("image_token", "image_tag"):
                val = getattr(obj, attr, None) if obj is not None else None
                if isinstance(val, str) and val:
                    return val
        return "<image>"

    @classmethod
    def _format_phi_tokens(cls, prompt: str, total_images: int) -> str:
        """Placeholders -> sequential ``<|image_k|>`` tags (Phi-3.5 / Phi-4); missing tags are prepended."""
        counter = 0

        def _replace(_: re.Match) -> str:
            nonlocal counter
            counter += 1
            return f"<|image_{counter}|>" if counter <= total_images else ""

        text = cls.PLACEHOLDER_RE.sub(_replace, prompt)
        if counter < total_images:
            text = "".join(f"<|image_{i}|>\n" for i in range(counter + 1, total_images + 1)) + text
        return text

    # ------------------------------------------------------------------ chat-template layouts
    @classmethod
    def _content_blocks(cls, prompt_text: str, num_images: int) -> Any:
        """Prompt split at the placeholders into ``text`` / ``image`` blocks (extra images appended)."""
        content: List[Dict[str, str]] = []
        inserted = 0
        segments = cls.PLACEHOLDER_RE.split(prompt_text)
        for i, segment in enumerate(segments):
            if segment:
                content.append({"type": "text", "text": segment})
            if i < len(segments) - 1 and inserted < num_images:
                content.append({"type": "image"})
                inserted += 1
        content += [{"type": "image"}] * (num_images - inserted)
        return content if content else prompt_text

    @classmethod
    def _layouts(
        cls, sys_prompt: str, prompt_text: str, num_images: int, is_phi: bool, vision_token: str
    ) -> List[Callable[[], List[Dict[str, Any]]]]:
        """The four message layouts, in the order they are tried:
        1. block content + system role (e.g. Qwen)       2. block content, system merged into the user turn
        3. plain string + system role (e.g. Phi-3.5)     4. plain string, system merged (needed by LLaVA 1.6)
        """
        blocks = cls._content_blocks(prompt_text, num_images)

        def plain() -> str:
            if is_phi:
                return cls._format_phi_tokens(prompt_text, num_images)
            return cls.PLACEHOLDER_RE.sub(vision_token, prompt_text)

        def with_system(content: Any) -> List[Dict[str, Any]]:
            msgs = [{"role": "system", "content": sys_prompt}] if sys_prompt else []
            return msgs + [{"role": "user", "content": content}]

        def merged(content: Any) -> List[Dict[str, Any]]:
            if sys_prompt:
                if isinstance(content, list):
                    content = [{"type": "text", "text": f"{sys_prompt}\n\n"}] + content
                else:
                    content = f"{sys_prompt}\n\n{content}"
            return [{"role": "user", "content": content}]

        return [
            lambda: with_system(blocks),
            lambda: merged(blocks),
            lambda: with_system(plain()),
            lambda: merged(plain()),
        ]

    # ------------------------------------------------------------------ public API
    @classmethod
    def format_single_prompt(
        cls,
        sys_prompt: str,
        prompt_text: str,
        images: List[Image.Image],
        processor: Any,
        tokenizer: Any,
        model_name: str,
    ) -> str:
        num_images = len(images) if images else 0
        is_phi = cls._is_phi_family(model_name)
        vision_token = cls.get_vision_token(processor, tokenizer, model_name)

        if not tokenizer:
            if not cls._warned_null_tokenizer:
                logger.warning("No tokenizer available: using the manual prompt template.")
                cls._warned_null_tokenizer = True
            tokenizer = getattr(processor, "tokenizer", processor)
        if tokenizer is not None and not hasattr(tokenizer, "apply_chat_template") \
                and processor is not None and hasattr(processor, "apply_chat_template"):
            tokenizer = processor

        if tokenizer:
            template_kwargs = {"add_generation_prompt": True, "tokenize": False}
            if "qwen" in model_name.lower():
                template_kwargs["add_vision_id"] = True

            layouts = cls._layouts(sys_prompt, prompt_text, num_images, is_phi, vision_token)
            first = cls._layout_memo.get(model_name)
            order = ([first] if first is not None else []) + [i for i in range(len(layouts)) if i != first]
            for idx in order:
                try:
                    rendered = tokenizer.apply_chat_template(layouts[idx](), **template_kwargs)
                    cls._layout_memo[model_name] = idx
                    return rendered
                except Exception as err:
                    logger.debug(f"Chat-template layout {idx + 1} failed for '{model_name}': {err}")
            logger.debug("All chat-template layouts failed, using the manual template.")

        return cls._manual_template(sys_prompt, prompt_text, num_images, model_name, is_phi, vision_token)

    @classmethod
    def _manual_template(
        cls, sys_prompt: str, prompt_text: str, num_images: int, model_name: str, is_phi: bool, vision_token: str
    ) -> str:
        if is_phi:
            text = cls._format_phi_tokens(prompt_text, num_images)
        else:
            text = cls.PLACEHOLDER_RE.sub(vision_token, prompt_text)
            missing = num_images - text.count(vision_token)
            if missing > 0:
                text = (vision_token + "\n") * missing + text

        mn = model_name.lower()
        if is_phi:
            return f"<|system|>\n{sys_prompt}<|end|>\n<|user|>\n{text}<|end|>\n<|assistant|>\n"
        if "qwen" in mn:
            return f"<|im_start|>system\n{sys_prompt}<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"
        if "llama" in mn:
            return (
                f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{sys_prompt}<|eot_id|>"
                f"<|start_header_id|>user<|end_header_id|>\n\n{text}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
            )
        return f"System: {sys_prompt}\nUser: {text}\nAssistant:"
