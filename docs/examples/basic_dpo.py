# docs/examples/basic_dpo.py
"""Minimal, self-contained DPO example.

Runs end-to-end with synthetic logits — no model download, no GPU required::

    python docs/examples/basic_dpo.py

It demonstrates the full path from raw logits to a DPO loss: convert logits to
sequence log-probabilities, score chosen vs. rejected, and interpret the reward
margin.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

# Allow ``python docs/examples/basic_dpo.py`` from the project root without an
# editable install: add the repository root (two levels up) to the import path.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dpo.config import DPOConfig  # noqa: E402  (after sys.path bootstrap)
from dpo.loss import DPOLoss  # noqa: E402
from dpo.utils import get_sequence_log_probs  # noqa: E402

# Reproducibility for the synthetic data below.
SEED = 0
# Shapes for the toy preference batch.
BATCH_SIZE = 4
SEQ_LEN = 16
VOCAB_SIZE = 32


def main() -> None:
    """Build synthetic data, compute the DPO loss, and print every output."""
    torch.manual_seed(SEED)

    # 1. Synthetic logits for the policy and reference over chosen/rejected.
    #    In a real run these come from forward passes of two language models.
    policy_chosen_logits = torch.randn(BATCH_SIZE, SEQ_LEN, VOCAB_SIZE)
    policy_rejected_logits = torch.randn(BATCH_SIZE, SEQ_LEN, VOCAB_SIZE)
    reference_chosen_logits = torch.randn(BATCH_SIZE, SEQ_LEN, VOCAB_SIZE)
    reference_rejected_logits = torch.randn(BATCH_SIZE, SEQ_LEN, VOCAB_SIZE)

    # Token ids for the two responses, and an all-real attention mask.
    chosen_labels = torch.randint(0, VOCAB_SIZE, (BATCH_SIZE, SEQ_LEN))
    rejected_labels = torch.randint(0, VOCAB_SIZE, (BATCH_SIZE, SEQ_LEN))
    attention_mask = torch.ones(BATCH_SIZE, SEQ_LEN, dtype=torch.long)

    # 2. Reduce logits to per-sequence log-probabilities (summed over tokens).
    policy_chosen_lp = get_sequence_log_probs(
        policy_chosen_logits, chosen_labels, attention_mask
    )
    policy_rejected_lp = get_sequence_log_probs(
        policy_rejected_logits, rejected_labels, attention_mask
    )
    reference_chosen_lp = get_sequence_log_probs(
        reference_chosen_logits, chosen_labels, attention_mask
    )
    reference_rejected_lp = get_sequence_log_probs(
        reference_rejected_logits, rejected_labels, attention_mask
    )

    # 3. Configure and run standard DPO.
    config = DPOConfig(beta=0.1, loss_type="dpo")
    loss_fn = DPOLoss(config)
    output = loss_fn.forward(
        policy_chosen_lp,
        policy_rejected_lp,
        reference_chosen_lp,
        reference_rejected_lp,
    )

    # 4. Report every field of the output.
    print("=== DPO output ===")
    print(f"loss            : {output.loss.item():.6f}")
    print(f"accuracy        : {output.accuracy.item():.3f}")
    print(f"reward_margin   : {output.reward_margin.item():+.6f}")
    print(f"chosen_rewards  : {output.chosen_rewards.tolist()}")
    print(f"rejected_rewards: {output.rejected_rewards.tolist()}")
    print(f"metrics         : {output.metrics}")

    # 5. Human-readable interpretation of the margin.
    margin = output.reward_margin.item()
    if margin > 0:
        verdict = "prefers the CHOSEN responses (margin > 0) — good."
    elif margin < 0:
        verdict = "prefers the REJECTED responses (margin < 0) — needs training."
    else:
        verdict = "is indifferent (margin == 0)."
    print(f"\nInterpretation: on average the policy {verdict}")


if __name__ == "__main__":
    main()
