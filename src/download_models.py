"""Downloads every model listed in src/inference_config.json into the local Hugging Face cache.

The inference pipeline runs fully offline (``HF_HUB_OFFLINE=1``), so this script must be run once, on a machine with
internet access, before the pipeline. It downloads the generative, cross-modal, support and embedding models and checks
that their config / processor can be instantiated (including ``trust_remote_code`` modules).

The cache location follows the standard Hugging Face variables (``HF_HOME``, default ``~/.cache/huggingface``):
set it to the same value used when running the pipeline.
"""

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv(), override=True)  # HF_HOME must be set before importing huggingface_hub / transformers

from huggingface_hub import snapshot_download  # noqa: E402
from transformers import AutoConfig, AutoProcessor  # noqa: E402


def resolve_config_path(user_config_path: str = None) -> Path:
    """``--config`` if given, otherwise ``inference_config.json`` next to this script."""
    if user_config_path:
        p = Path(user_config_path)
        if p.exists():
            return p
        raise FileNotFoundError(f"Config file not found: {p}")

    candidate = Path(__file__).parent.resolve() / "inference_config.json"
    if candidate.exists():
        return candidate
    raise FileNotFoundError("Unable to locate 'inference_config.json'. Ensure it exists inside 'src' or pass the path via --config.")


def collect_models(config: dict) -> list:
    models_config = config.get("models", {})
    if isinstance(models_config, dict):
        generative = models_config.get("generative", [])
        cross_modal = models_config.get("cross_modal", [])
        support = models_config.get("support", [])
    else:
        generative, cross_modal, support = models_config, [], []

    emb_cfg = config.get("embeddings", {})  # retrieval embedders (question text / image)
    embedding = [m for m in (emb_cfg.get("text_model"), emb_cfg.get("image_model")) if m]
    return sorted(set(generative + cross_modal + support + embedding))


def download_all_models(config_path: Path) -> None:
    """Downloads complete model snapshots and pre-instantiates config/processor for offline execution."""
    print(f"\n[ENV] HF_HOME: {os.environ.get('HF_HOME', '(default)')}", flush=True)
    print(f"=== Loading configuration from: {config_path} ===", flush=True)

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    all_models = collect_models(config)
    if not all_models:
        print("No models found in the config file.", flush=True)
        return
    print(f"Found {len(all_models)} model(s) to verify/download: {all_models}\n", flush=True)

    for idx, model_name in enumerate(all_models, 1):
        print(f"[{idx}/{len(all_models)}] Downloading snapshot for '{model_name}'...", flush=True)
        try:
            snapshot_download(repo_id=model_name, max_workers=4)
            print(f"[OK] Files downloaded for '{model_name}'.", flush=True)

            # Instantiating config and processor also downloads/validates any remote-code module they need.
            print(f"   └─ Validating dynamic code & processor for '{model_name}'...", flush=True)
            AutoConfig.from_pretrained(model_name, trust_remote_code=True)
            try:
                AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
                print("   └─ [OK] Processor pre-cached successfully.", flush=True)
            except Exception as proc_err:
                # Text-only models (e.g. the support LLM or the text embedder) have no AutoProcessor.
                if "Processor" in str(proc_err):
                    print("   └─ [INFO] No dedicated AutoProcessor required.", flush=True)
                else:
                    print(f"   └─ [WARNING] Processor check note: {proc_err}", flush=True)

        except ImportError as imp_err:
            print(f"[CRITICAL ERROR] Missing Python package for '{model_name}': {imp_err}", flush=True)
            print("Install the missing package and run this script again.\n", flush=True)
        except Exception as e:
            print(f"[ERROR] Failed during download/validation of '{model_name}': {e}", flush=True)

    print("\n" + "=" * 50, flush=True)
    print(" Download & validation complete: models are ready for offline execution.", flush=True)
    print("=" * 50, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pre-download Hugging Face model snapshots for offline execution.")
    parser.add_argument("--config", type=str, default=None, help="Optional path to the inference config file")
    args = parser.parse_args()

    try:
        download_all_models(resolve_config_path(args.config))
    except Exception as err:
        print(f"Fatal error: {err}", file=sys.stderr, flush=True)
        sys.exit(1)
