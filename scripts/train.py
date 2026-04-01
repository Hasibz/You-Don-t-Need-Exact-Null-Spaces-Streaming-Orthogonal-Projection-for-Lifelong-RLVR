"""
scripts/train.py — Command-line entry point for O-GRPO training.

Usage:
    python scripts/train.py [OPTIONS]

Examples:
    # Minimal run on a T4 GPU
    python scripts/train.py --model_id Qwen/Qwen2.5-1.5B-Instruct --max_steps 100

    # Full custom run
    python scripts/train.py \
        --model_id Qwen/Qwen2.5-1.5B-Instruct \
        --dataset AI-MO/NuminaMath-CoT \
        --num_samples 500 \
        --lora_rank 16 \
        --oja_lr 1e-3 \
        --lr 2e-5 \
        --max_steps 200 \
        --output_dir ./outputs/run1
"""

import argparse
import sys
import os

# Allow running from repo root without installing the package
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.ogrpo import train_ogrpo


def parse_args():
    parser = argparse.ArgumentParser(
        description="O-GRPO: Streaming Orthogonal Projection for Lifelong RLVR"
    )

    # Model
    parser.add_argument(
        "--model_id", type=str, default="Qwen/Qwen2.5-1.5B-Instruct",
        help="HuggingFace model identifier"
    )
    parser.add_argument(
        "--hidden_dim", type=int, default=1536,
        help="Model hidden dimension (1536 for Qwen2.5-1.5B)"
    )

    # LoRA
    parser.add_argument("--lora_rank", type=int, default=16, help="LoRA rank r")
    parser.add_argument("--lora_alpha", type=int, default=32, help="LoRA alpha")
    parser.add_argument(
        "--target_modules", type=str, nargs="+", default=["down_proj"],
        help="LoRA target module names"
    )

    # Optimizer
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate")
    parser.add_argument(
        "--oja_lr", type=float, default=1e-3,
        help="Oja's rule subspace update learning rate"
    )
    parser.add_argument(
        "--proj_rank", type=int, default=16,
        help="Rank of the orthogonal projection subspace"
    )

    # Training
    parser.add_argument("--max_steps", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--num_generations", type=int, default=4)
    parser.add_argument("--logging_steps", type=int, default=1)

    # Dataset
    parser.add_argument(
        "--dataset", type=str, default="AI-MO/NuminaMath-CoT",
        help="HuggingFace dataset identifier"
    )
    parser.add_argument("--num_samples", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)

    # Output
    parser.add_argument("--output_dir", type=str, default="./ogrpo_outputs")

    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 60)
    print("  O-GRPO: Streaming Orthogonal Projection for Lifelong RLVR")
    print("=" * 60)
    print(f"  Model:       {args.model_id}")
    print(f"  Dataset:     {args.dataset} ({args.num_samples} samples)")
    print(f"  LoRA rank:   {args.lora_rank}")
    print(f"  Proj rank:   {args.proj_rank}")
    print(f"  Oja LR:      {args.oja_lr}")
    print(f"  LR:          {args.lr}")
    print(f"  Max steps:   {args.max_steps}")
    print(f"  Output dir:  {args.output_dir}")
    print("=" * 60)

    train_ogrpo(
        model_id=args.model_id,
        output_dir=args.output_dir,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        target_modules=args.target_modules,
        lr=args.lr,
        oja_lr=args.oja_lr,
        proj_rank=args.proj_rank,
        hidden_dim=args.hidden_dim,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_generations=args.num_generations,
        logging_steps=args.logging_steps,
        dataset_id=args.dataset,
        num_samples=args.num_samples,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
