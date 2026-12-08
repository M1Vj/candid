"""Adaptive BF16 / matched-NF4 loader for Dream-7B and Qwen2.5-7B across H100/G4/A100/L4/T4.

- On >= 22 GB VRAM GPUs (H100 80GB, G4 96GB, A100 40/80GB, L4 24GB): loads native BF16.
- On < 22 GB VRAM GPUs (T4 16GB): loads matched 4-bit NF4 (bitsandbytes, fp16 compute)
  for BOTH Dream-v0-Instruct-7B and Qwen2.5-7B-Instruct so 7.62B parity is preserved.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import torch

from experiments.phase2.config import MODELS


def detect_gpu_precision_mode() -> Dict[str, Any]:
    if not torch.cuda.is_available():
        return {"vram_gb": 0.0, "use_4bit": False, "dtype": torch.float32, "precision_tag": "cpu_fp32"}
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)
    bf16_ok = bool(torch.cuda.is_bf16_supported())
    if vram_gb >= 22.0:
        dt = torch.bfloat16 if bf16_ok else torch.float16
        return {
            "vram_gb": round(vram_gb, 2),
            "use_4bit": False,
            "dtype": dt,
            "precision_tag": "bf16_native" if dt == torch.bfloat16 else "fp16_native",
        }
    return {
        "vram_gb": round(vram_gb, 2),
        "use_4bit": True,
        "dtype": torch.float16,
        "precision_tag": "nf4_4bit_fp16_compute",
    }


def _make_bnb_config():
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )


def load_dream_7b(for_training: bool = False) -> Tuple[Any, Any, Dict[str, Any]]:
    """Load Dream-v0-Instruct-7B (pinned SHA) in native BF16 (>=22GB) or NF4 (T4 16GB)."""
    from transformers import AutoModel, AutoTokenizer

    spec = MODELS["dream_7b"]
    mode = detect_gpu_precision_mode()
    tok = AutoTokenizer.from_pretrained(spec.repo_id, revision=spec.revision, trust_remote_code=True)
    if mode["use_4bit"]:
        mod = AutoModel.from_pretrained(
            spec.repo_id,
            revision=spec.revision,
            quantization_config=_make_bnb_config(),
            device_map={"": 0},
            trust_remote_code=True,
        )
        if for_training:
            from peft import prepare_model_for_kbit_training

            mod = prepare_model_for_kbit_training(mod, use_gradient_checkpointing=True)
    else:
        mod = AutoModel.from_pretrained(
            spec.repo_id,
            revision=spec.revision,
            torch_dtype=mode["dtype"],
            trust_remote_code=True,
        ).cuda()
    if not for_training:
        mod.eval()
    return mod, tok, mode


def load_qwen25_7b() -> Tuple[Any, Any, Dict[str, Any]]:
    """Load Qwen2.5-7B-Instruct (pinned SHA) in exact matched precision to Dream-7B."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    spec = MODELS["qwen25_7b"]
    mode = detect_gpu_precision_mode()
    tok = AutoTokenizer.from_pretrained(spec.repo_id, revision=spec.revision)
    if mode["use_4bit"]:
        mod = AutoModelForCausalLM.from_pretrained(
            spec.repo_id,
            revision=spec.revision,
            quantization_config=_make_bnb_config(),
            device_map={"": 0},
            attn_implementation="sdpa",
        )
    else:
        mod = AutoModelForCausalLM.from_pretrained(
            spec.repo_id,
            revision=spec.revision,
            torch_dtype=mode["dtype"],
            attn_implementation="sdpa",
        ).cuda()
    mod.eval()
    return mod, tok, mode
