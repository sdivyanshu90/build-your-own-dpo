# docs/examples/hf_integration.py
"""HuggingFace-compatible DPO training example.

This script shows how to drop the from-scratch DPO loss into a HuggingFace
``Trainer`` by subclassing it and overriding ``compute_loss``. The reference
model is a frozen copy of the policy. Requires the optional extras::

    pip install "build-your-own-dpo[hf]"

It is intentionally *not* exercised by the test suite (it would download a
model). Run it manually::

    python docs/examples/hf_integration.py

The key idea: HuggingFace causal-LM logits at position ``i`` predict token
``i + 1``, so we shift logits/labels by one before scoring — unlike the toy
``basic_dpo.py`` where logits and labels are already aligned.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any

import torch

# Allow running directly from the project root without an editable install.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dpo.config import DPOConfig  # noqa: E402  (after sys.path bootstrap)
from dpo.loss import DPOLossBase, create_dpo_loss  # noqa: E402
from dpo.utils import (  # noqa: E402
    get_sequence_log_probs,
    split_preference_outputs,
)

# A tiny public model keeps the example fast; swap for any causal LM.
MODEL_NAME = "sshleifer/tiny-gpt2"
# Ignore index used by HuggingFace tokenizers for prompt / padding tokens.
IGNORE_INDEX = -100


def shifted_sequence_log_probs(
    logits: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """Score autoregressive labels, shifting logits/labels by one position.

    Args:
        logits: ``(batch, seq_len, vocab)`` causal-LM logits.
        labels: ``(batch, seq_len)`` token ids; ``IGNORE_INDEX`` marks positions
            that should not contribute (prompt tokens, padding).

    Returns:
        ``(batch,)`` summed log-probabilities of the response tokens.
    """
    # Logit at position i predicts token i+1: drop the last logit and the first
    # label so the two line up.
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    # Turn the ignore index into a 0/1 attention-style mask and a safe label id.
    mask = (shift_labels != IGNORE_INDEX).long()
    safe_labels = shift_labels.masked_fill(shift_labels == IGNORE_INDEX, 0)
    return get_sequence_log_probs(shift_logits, safe_labels, mask)


class HFDPOTrainer:
    """Glue between a HuggingFace causal LM and the from-scratch DPO loss.

    Args:
        model_name: Pretrained causal-LM identifier.
        config: The DPO configuration.
    """

    def __init__(self, model_name: str = MODEL_NAME, config: DPOConfig | None = None):
        # Imported lazily so the base project has no hard HF dependency.
        from transformers import AutoModelForCausalLM  # type: ignore[import-untyped]

        self.config: DPOConfig = config or DPOConfig(beta=0.1, loss_type="dpo")
        self.policy = AutoModelForCausalLM.from_pretrained(model_name)
        self.reference = copy.deepcopy(self.policy)
        self.reference.eval()
        for param in self.reference.parameters():
            param.requires_grad_(False)
        self.loss_fn: DPOLossBase = create_dpo_loss(self.config)

    def compute_loss(self, batch: dict[str, Any]) -> torch.Tensor:
        """Compute the DPO loss for one concatenated preference batch.

        Args:
            batch: Dict with ``input_ids``, ``attention_mask``, ``labels`` (each
                ``(2*batch, seq_len)``) and a boolean ``chosen_mask``.

        Returns:
            The scalar DPO loss.
        """
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        labels = batch["labels"]
        chosen_mask = batch["chosen_mask"]

        policy_logits = self.policy(
            input_ids=input_ids, attention_mask=attention_mask
        ).logits
        policy_lp = shifted_sequence_log_probs(policy_logits, labels)
        policy_chosen_lp, policy_rejected_lp = split_preference_outputs(
            policy_lp, chosen_mask
        )

        with torch.no_grad():
            reference_logits = self.reference(
                input_ids=input_ids, attention_mask=attention_mask
            ).logits
            reference_lp = shifted_sequence_log_probs(reference_logits, labels)
        reference_chosen_lp, reference_rejected_lp = split_preference_outputs(
            reference_lp, chosen_mask
        )

        return self.loss_fn.forward(
            policy_chosen_lp,
            policy_rejected_lp,
            reference_chosen_lp,
            reference_rejected_lp,
        ).loss


def main() -> None:
    """Build a trainer and run a single synthetic optimisation step."""
    trainer = HFDPOTrainer()

    # A toy concatenated batch (2 chosen + 2 rejected). In practice this comes
    # from a tokenised preference dataset (e.g. Anthropic HH).
    torch.manual_seed(0)
    seq_len = 8
    input_ids = torch.randint(0, 1000, (4, seq_len))
    attention_mask = torch.ones(4, seq_len, dtype=torch.long)
    labels = input_ids.clone()
    chosen_mask = torch.tensor([True, True, False, False])
    batch = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "chosen_mask": chosen_mask,
    }

    optimizer = torch.optim.AdamW(trainer.policy.parameters(), lr=1e-5)
    loss = trainer.compute_loss(batch)
    loss.backward()
    optimizer.step()
    print(f"One DPO step complete. loss = {loss.item():.6f}")


if __name__ == "__main__":
    main()
