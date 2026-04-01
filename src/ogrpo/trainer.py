"""
trainer.py — O-GRPO training wrapper.

Combines the OrthogonalOptimizer with TRL's GRPOTrainer to enable
lifelong RLVR training with streaming orthogonal projection.
"""

import torch
from datasets import load_dataset, Dataset
from trl import GRPOConfig, GRPOTrainer

from .optimizer import OrthogonalOptimizer
from .rewards import exact_match_reward
from .utils import (
    load_model_and_tokenizer,
    attach_lora,
    format_math_prompt,
    vram_summary,
)


def build_dataset(
    dataset_id: str = "AI-MO/NuminaMath-CoT",
    split: str = "train",
    num_samples: int = 500,
    seed: int = 42,
) -> Dataset:
    """
    Load and pre-process a math reasoning dataset.

    Args:
        dataset_id:  HuggingFace dataset identifier.
        split:       Which split to use.
        num_samples: Number of examples to select.
        seed:        Random seed for shuffling.

    Returns:
        Processed HuggingFace Dataset.
    """
    dataset = load_dataset(dataset_id, split=split)
    dataset = dataset.shuffle(seed=seed).select(range(num_samples))
    dataset = dataset.map(format_math_prompt)
    return dataset


def train_ogrpo(
    model_id: str = "Qwen/Qwen2.5-1.5B-Instruct",
    output_dir: str = "./ogrpo_outputs",
    # LoRA
    lora_rank: int = 16,
    lora_alpha: int = 32,
    target_modules: list = None,
    # Optimizer
    lr: float = 2e-5,
    oja_lr: float = 1e-3,
    proj_rank: int = 16,
    hidden_dim: int = 1536,
    # Training
    max_steps: int = 100,
    per_device_train_batch_size: int = 1,
    gradient_accumulation_steps: int = 4,
    num_generations: int = 4,
    logging_steps: int = 1,
    # Data
    dataset_id: str = "AI-MO/NuminaMath-CoT",
    num_samples: int = 500,
    seed: int = 42,
):
    """
    Full O-GRPO training pipeline.

    Loads the model, attaches LoRA, builds the dataset, and runs GRPO
    training with orthogonal gradient projection to prevent forgetting.

    Args:
        model_id:       HuggingFace model identifier.
        output_dir:     Directory to save checkpoints and final weights.
        lora_rank:      LoRA rank r.
        lora_alpha:     LoRA scaling factor.
        target_modules: LoRA target module names.
        lr:             Optimizer learning rate.
        oja_lr:         Oja subspace update learning rate.
        proj_rank:      Rank of the projection subspace.
        hidden_dim:     Hidden dimension of the model.
        max_steps:      Total training steps.
        per_device_train_batch_size: Batch size per GPU.
        gradient_accumulation_steps: Gradient accumulation steps.
        num_generations: GRPO rollout samples per prompt.
        logging_steps:  Log every N steps.
        dataset_id:     HuggingFace dataset identifier.
        num_samples:    Number of training examples.
        seed:           Random seed.

    Returns:
        Trained model.
    """
    # ------------------------------------------------------------------ #
    # 1. Model & tokenizer
    # ------------------------------------------------------------------ #
    print(f"Loading {model_id}...")
    model, tokenizer = load_model_and_tokenizer(model_id)
    model = attach_lora(model, rank=lora_rank, lora_alpha=lora_alpha,
                        target_modules=target_modules)
    print(vram_summary())

    # ------------------------------------------------------------------ #
    # 2. Optimizer
    # ------------------------------------------------------------------ #
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = OrthogonalOptimizer(
        trainable_params,
        lr=lr,
        rank=proj_rank,
        hidden_dim=hidden_dim,
        oja_lr=oja_lr,
    )

    # ------------------------------------------------------------------ #
    # 3. Dataset
    # ------------------------------------------------------------------ #
    print(f"Loading dataset: {dataset_id}")
    train_dataset = build_dataset(dataset_id, num_samples=num_samples, seed=seed)

    # ------------------------------------------------------------------ #
    # 4. GRPO training config
    # ------------------------------------------------------------------ #
    training_args = GRPOConfig(
        output_dir=output_dir,
        learning_rate=lr,
        per_device_train_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        num_generations=num_generations,
        max_steps=max_steps,
        logging_steps=logging_steps,
        # AMP disabled: we manage dtypes manually for stability
        bf16=False,
        fp16=False,
    )

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=exact_match_reward,
        args=training_args,
        train_dataset=train_dataset,
        optimizers=(optimizer, None),
    )

    # ------------------------------------------------------------------ #
    # 5. Train
    # ------------------------------------------------------------------ #
    print("Starting O-GRPO training...")
    print(vram_summary())
    trainer.train()

    # ------------------------------------------------------------------ #
    # 6. Save
    # ------------------------------------------------------------------ #
    trainer.model.save_pretrained(output_dir)
    print(f"Adapters saved to {output_dir}")
    return trainer.model
