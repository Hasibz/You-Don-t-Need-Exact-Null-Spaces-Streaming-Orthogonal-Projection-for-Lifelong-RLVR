"""
rewards.py — Reward functions for RLVR training.

Provides verifiable reward signals for GRPO training, including:
  - Exact match on boxed LaTeX answers (math tasks)
  - Format compliance (think/answer tag structure)
  - Combined reward (correctness + format)
"""

import re
from typing import List, Optional


# ---------------------------------------------------------------------------
# Answer extraction helpers
# ---------------------------------------------------------------------------

def extract_boxed_answer(text: str) -> Optional[str]:
    r"""
    Extract the content of the first \boxed{...} expression in `text`.

    Handles one level of nested braces, e.g. \boxed{\frac{1}{2}}.

    Args:
        text: Model output string.

    Returns:
        Stripped answer string, or None if no \boxed{} found.
    """
    match = re.search(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", text)
    return match.group(1).strip() if match else None


def extract_think_answer(text: str):
    """
    Extract content from <think>...</think> and the text that follows it.

    Returns:
        (reasoning: str | None, answer: str | None)
    """
    think_match = re.search(r"<think>(.*?)</think>", text, re.DOTALL)
    reasoning = think_match.group(1).strip() if think_match else None

    answer_after_think = None
    if think_match:
        answer_after_think = text[think_match.end():].strip()

    return reasoning, answer_after_think


# ---------------------------------------------------------------------------
# Reward functions (GRPO-compatible signatures)
# ---------------------------------------------------------------------------

def exact_match_reward(
    prompts: List,
    completions: List,
    ground_truth: List[str],
    **kwargs,
) -> List[float]:
    """
    Binary reward: 1.0 if the model's boxed answer exactly matches ground truth.

    Args:
        prompts:      List of prompt dicts (unused but required by GRPO API).
        completions:  List of completion dicts, each of the form
                      [{"role": "assistant", "content": "<text>"}].
        ground_truth: List of ground-truth solution strings (may contain \boxed{}).

    Returns:
        List of float rewards in {0.0, 1.0}.
    """
    rewards = []
    for completion, truth in zip(completions, ground_truth):
        true_ans = extract_boxed_answer(truth)
        try:
            model_text = completion[0]["content"]
            model_ans = extract_boxed_answer(model_text)
        except (IndexError, KeyError, TypeError):
            model_ans = None

        match = (
            true_ans is not None
            and model_ans is not None
            and true_ans == model_ans
        )
        rewards.append(1.0 if match else 0.0)
    return rewards


def format_reward(
    prompts: List,
    completions: List,
    ground_truth: List[str],
    **kwargs,
) -> List[float]:
    """
    Reward correct use of <think>...</think> tags followed by a \boxed{} answer.

    Partial credit:
      +0.5 for having <think>...</think>
      +0.5 for having a \boxed{} expression

    Args:
        Same as exact_match_reward.

    Returns:
        List of float rewards in [0.0, 1.0].
    """
    rewards = []
    for completion in completions:
        try:
            text = completion[0]["content"]
        except (IndexError, KeyError, TypeError):
            rewards.append(0.0)
            continue

        score = 0.0
        if re.search(r"<think>.*?</think>", text, re.DOTALL):
            score += 0.5
        if extract_boxed_answer(text) is not None:
            score += 0.5
        rewards.append(score)
    return rewards


def combined_reward(
    prompts: List,
    completions: List,
    ground_truth: List[str],
    correctness_weight: float = 0.8,
    format_weight: float = 0.2,
    **kwargs,
) -> List[float]:
    """
    Weighted combination of exact_match_reward and format_reward.

    Args:
        correctness_weight: Weight for the exact-match component (default 0.8).
        format_weight:      Weight for the format component (default 0.2).

    Returns:
        List of float rewards.
    """
    correct = exact_match_reward(prompts, completions, ground_truth)
    fmt = format_reward(prompts, completions, ground_truth)
    return [
        correctness_weight * c + format_weight * f
        for c, f in zip(correct, fmt)
    ]
