"""
scripts/evaluate.py — Inference and zero-forgetting evaluation for O-GRPO.

Loads a trained O-GRPO checkpoint and runs generation on one or more
benchmark prompts, printing responses to stdout.

Usage:
    python scripts/evaluate.py --checkpoint ./ogrpo_outputs

    # Custom prompts
    python scripts/evaluate.py \
        --checkpoint ./ogrpo_outputs \
        --tasks math instruction
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from transformers import AutoTokenizer
from peft import PeftModel

from src.ogrpo.utils import load_model_and_tokenizer


# ---------------------------------------------------------------------------
# Built-in evaluation suites
# ---------------------------------------------------------------------------

TASKS = {
    "math": [
        "Solve this step by step and box your answer:\nIf 3x + 7 = 22, what is x?",
        "Solve step by step:\nWhat is the sum of the first 10 prime numbers?",
        "Solve step by step:\nSimplify: (2^5 × 2^3) / 2^4",
    ],
    "instruction": [
        "Write a short, polite email declining a job offer.",
        "Summarize the concept of supply and demand in two sentences.",
        "List three benefits of regular exercise.",
    ],
    "general": [
        "What is the capital of France?",
        "Explain the difference between supervised and unsupervised learning.",
        "Translate 'Good morning' into Spanish.",
    ],
}


# ---------------------------------------------------------------------------
# Generation helper
# ---------------------------------------------------------------------------

def generate(model, tokenizer, prompt: str, max_new_tokens: int = 200) -> str:
    """Run greedy-sampled generation for a single prompt."""
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    response = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    )
    return response


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="O-GRPO Evaluation")
    parser.add_argument(
        "--checkpoint", type=str, required=True,
        help="Path to saved LoRA checkpoint (output of train.py)"
    )
    parser.add_argument(
        "--model_id", type=str, default="Qwen/Qwen2.5-1.5B-Instruct",
        help="Base model identifier"
    )
    parser.add_argument(
        "--tasks", type=str, nargs="+",
        default=["math", "instruction"],
        choices=list(TASKS.keys()),
        help="Which evaluation task suites to run"
    )
    parser.add_argument(
        "--max_new_tokens", type=int, default=200,
        help="Maximum tokens to generate per prompt"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print(f"Loading base model: {args.model_id}")
    model, tokenizer = load_model_and_tokenizer(args.model_id)

    print(f"Loading LoRA adapters from: {args.checkpoint}")
    model = PeftModel.from_pretrained(model, args.checkpoint)
    model.eval()

    for task_name in args.tasks:
        prompts = TASKS[task_name]
        print("\n" + "=" * 60)
        print(f"  TASK: {task_name.upper()}")
        print("=" * 60)

        for i, prompt in enumerate(prompts, 1):
            print(f"\n[Prompt {i}]: {prompt}")
            response = generate(model, tokenizer, prompt, args.max_new_tokens)
            print(f"[Response]: {response}")
            print("-" * 40)


if __name__ == "__main__":
    main()
