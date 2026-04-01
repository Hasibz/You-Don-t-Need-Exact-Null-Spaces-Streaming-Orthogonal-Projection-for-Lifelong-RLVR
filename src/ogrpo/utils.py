"""
utils.py — Model loading and dtype utilities for O-GRPO.

Provides:
  - Hardware-aware 4-bit model loading with full float16 dtype enforcement
  - LoRA adapter attachment
  - Prompt formatting helpers for NuminaMath-style datasets
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model_and_tokenizer(
    model_id: str,
    load_in_4bit: bool = True,
    target_dtype: torch.dtype = torch.float16,
):
    """
    Load a causal LM with optional 4-bit quantization and strict dtype enforcement.

    On some GPU architectures (e.g. T4), bfloat16 RoPE buffers can survive
    quantized loading and cause dtype mismatch errors at the first forward pass.
    This function hunts down and casts every lingering bfloat16 parameter and
    buffer to `target_dtype`.

    Args:
        model_id:     HuggingFace model identifier (e.g. "Qwen/Qwen2.5-1.5B-Instruct").
        load_in_4bit: Whether to use bitsandbytes NF4 quantization.
        target_dtype: Desired compute dtype (default: torch.float16).

    Returns:
        (model, tokenizer)
    """
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    if load_in_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=target_dtype,
            bnb_4bit_quant_type="nf4",
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=target_dtype,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            device_map="auto",
            torch_dtype=target_dtype,
        )

    # Enforce dtype on all parameters and buffers (catches RoPE buffer issues)
    for param in model.parameters():
        if param.dtype == torch.bfloat16:
            param.data = param.data.to(target_dtype)

    for buffer in model.buffers():
        if buffer.dtype == torch.bfloat16:
            buffer.data = buffer.data.to(target_dtype)

    model.config.torch_dtype = target_dtype

    return model, tokenizer


# ---------------------------------------------------------------------------
# LoRA setup
# ---------------------------------------------------------------------------

def attach_lora(
    model,
    rank: int = 16,
    lora_alpha: int = 32,
    target_modules: list = None,
    lora_dropout: float = 0.05,
    trainable_dtype: torch.dtype = torch.float32,
):
    """
    Attach a LoRA adapter to `model` and cast trainable parameters to
    `trainable_dtype` for optimizer stability.

    Args:
        model:           Base model (already loaded, possibly quantized).
        rank:            LoRA rank r.
        lora_alpha:      LoRA scaling factor.
        target_modules:  Which module names to target. Defaults to ["down_proj"].
        lora_dropout:    Dropout probability on LoRA layers.
        trainable_dtype: Dtype for trainable LoRA parameters (default float32).

    Returns:
        PEFT-wrapped model with LoRA adapters.
    """
    if target_modules is None:
        target_modules = ["down_proj"]

    lora_config = LoraConfig(
        r=rank,
        lora_alpha=lora_alpha,
        target_modules=target_modules,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    # Cast trainable parameters to a stable dtype for the optimizer
    for param in model.parameters():
        if param.requires_grad:
            param.data = param.data.to(trainable_dtype)

    model.print_trainable_parameters()
    return model


# ---------------------------------------------------------------------------
# Dataset formatting
# ---------------------------------------------------------------------------

MATH_SYSTEM_PROMPT = (
    "Solve the following math problem step by step. "
    "First, enclose your reasoning in <think> </think> tags. "
    "Then, put your final answer inside \\boxed{}.\n\n"
)

MAX_PROMPT_CHARS = 800


def format_math_prompt(example: dict) -> dict:
    """
    Format a NuminaMath-CoT example into the chat format expected by GRPO.

    Args:
        example: Dataset row with keys "problem" and "solution".

    Returns:
        Dict with keys "prompt" (list of chat dicts) and "ground_truth" (str).
    """
    prompt_text = MATH_SYSTEM_PROMPT + f"Problem: {example['problem']}"
    if len(prompt_text) > MAX_PROMPT_CHARS:
        prompt_text = prompt_text[:MAX_PROMPT_CHARS] + "..."

    return {
        "prompt": [{"role": "user", "content": prompt_text}],
        "ground_truth": example["solution"],
    }


# ---------------------------------------------------------------------------
# VRAM diagnostics
# ---------------------------------------------------------------------------

def vram_summary() -> str:
    """Return a human-readable summary of current CUDA VRAM usage."""
    if not torch.cuda.is_available():
        return "CUDA not available."
    allocated = torch.cuda.memory_allocated() / 1024**3
    reserved = torch.cuda.memory_reserved() / 1024**3
    max_alloc = torch.cuda.max_memory_allocated() / 1024**3
    return (
        f"VRAM — Allocated: {allocated:.2f} GB | "
        f"Reserved: {reserved:.2f} GB | "
        f"Peak: {max_alloc:.2f} GB"
    )
