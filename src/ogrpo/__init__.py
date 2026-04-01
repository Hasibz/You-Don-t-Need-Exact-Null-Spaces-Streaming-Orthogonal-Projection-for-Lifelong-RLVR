"""
O-GRPO: Orthogonal Gradient GRPO for Lifelong RLVR.

Modules:
  optimizer  — OrthogonalOptimizer (Oja's rule + orthogonal gradient projection)
  trainer    — Full O-GRPO training pipeline
  rewards    — Verifiable reward functions (exact match, format, combined)
  utils      — Model loading, LoRA setup, dataset formatting helpers
"""

from .optimizer import OrthogonalOptimizer
from .rewards import exact_match_reward, format_reward, combined_reward
from .trainer import train_ogrpo, build_dataset
from .utils import load_model_and_tokenizer, attach_lora, vram_summary

__all__ = [
    "OrthogonalOptimizer",
    "exact_match_reward",
    "format_reward",
    "combined_reward",
    "train_ogrpo",
    "build_dataset",
    "load_model_and_tokenizer",
    "attach_lora",
    "vram_summary",
]
