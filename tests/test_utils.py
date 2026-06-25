# tests/test_utils.py
"""Tests for the log-probability and batching utilities."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from dpo.utils import (
    build_preference_batch,
    compute_accuracy,
    get_sequence_log_probs,
    split_preference_outputs,
)

SEED = 42


def test_get_sequence_log_probs_ignores_padding() -> None:
    """Padded positions contribute exactly zero to the sequence log-prob.

    We prove this by perturbing the logits *at padded positions only* and
    asserting the result is unchanged.
    """
    torch.manual_seed(SEED)
    batch, seq_len, vocab = 2, 6, 10
    logits = torch.randn(batch, seq_len, vocab)
    labels = torch.randint(0, vocab, (batch, seq_len))
    attention_mask = torch.ones(batch, seq_len, dtype=torch.long)
    # Pad the tail of each sequence.
    attention_mask[0, 4:] = 0
    attention_mask[1, 3:] = 0

    baseline = get_sequence_log_probs(logits, labels, attention_mask)

    # Drastically change logits at the padded positions.
    perturbed = logits.clone()
    perturbed[0, 4:] += 1000.0
    perturbed[1, 3:] -= 1000.0
    perturbed_result = get_sequence_log_probs(perturbed, labels, attention_mask)

    assert torch.allclose(baseline, perturbed_result, atol=1e-6)


def test_get_sequence_log_probs_is_sum_of_token_probs() -> None:
    """For an unpadded length-4 sequence the result equals a manual gather+sum."""
    torch.manual_seed(SEED)
    batch, seq_len, vocab = 1, 4, 8
    logits = torch.randn(batch, seq_len, vocab)
    labels = torch.randint(0, vocab, (batch, seq_len))
    attention_mask = torch.ones(batch, seq_len, dtype=torch.long)

    result = get_sequence_log_probs(logits, labels, attention_mask)

    # Manual reference computation.
    log_probs = F.log_softmax(logits, dim=-1)
    per_token = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    manual = per_token.sum(dim=-1)

    assert torch.allclose(result, manual, atol=1e-6)


def test_get_sequence_log_probs_average_matches_sum_over_length() -> None:
    """average_log_prob divides the summed log-prob by the unpadded length."""
    torch.manual_seed(SEED)
    batch, seq_len, vocab = 3, 5, 7
    logits = torch.randn(batch, seq_len, vocab)
    labels = torch.randint(0, vocab, (batch, seq_len))
    attention_mask = torch.ones(batch, seq_len, dtype=torch.long)
    attention_mask[0, 3:] = 0  # length 3 for the first sequence

    summed = get_sequence_log_probs(
        logits, labels, attention_mask, average_log_prob=False
    )
    averaged = get_sequence_log_probs(
        logits, labels, attention_mask, average_log_prob=True
    )
    lengths = attention_mask.sum(dim=-1)

    assert torch.allclose(averaged, summed / lengths, atol=1e-6)


def test_build_preference_batch_concatenation_order() -> None:
    """chosen_mask flags the first batch_size rows; rows keep their identity."""
    torch.manual_seed(SEED)
    batch, seq_len = 3, 5
    chosen_input_ids = torch.randint(0, 50, (batch, seq_len))
    rejected_input_ids = torch.randint(0, 50, (batch, seq_len))
    mask = torch.ones(batch, seq_len, dtype=torch.long)

    out = build_preference_batch(
        chosen_input_ids,
        mask,
        chosen_input_ids,
        rejected_input_ids,
        mask,
        rejected_input_ids,
    )

    assert out["chosen_mask"][:batch].all()
    assert not out["chosen_mask"][batch:].any()
    assert torch.equal(out["input_ids"][:batch], chosen_input_ids)
    assert torch.equal(out["input_ids"][batch:], rejected_input_ids)


def test_split_preference_outputs_roundtrip() -> None:
    """split(concat(chosen, rejected)) recovers the original halves exactly."""
    torch.manual_seed(SEED)
    batch, seq_len, vocab = 4, 6, 9
    chosen_logits = torch.randn(batch, seq_len, vocab)
    rejected_logits = torch.randn(batch, seq_len, vocab)
    all_logits = torch.cat([chosen_logits, rejected_logits], dim=0)

    chosen_mask = torch.zeros(2 * batch, dtype=torch.bool)
    chosen_mask[:batch] = True

    recovered_chosen, recovered_rejected = split_preference_outputs(
        all_logits, chosen_mask
    )

    assert torch.equal(recovered_chosen, chosen_logits)
    assert torch.equal(recovered_rejected, rejected_logits)


def test_compute_accuracy_all_correct() -> None:
    """All chosen scores above rejected -> accuracy 1.0."""
    chosen = torch.tensor([1.0, 2.0, 3.0, 4.0])
    rejected = torch.tensor([0.0, 1.0, 2.0, 3.0])
    assert compute_accuracy(chosen, rejected).item() == 1.0


def test_compute_accuracy_all_wrong() -> None:
    """All chosen scores below rejected -> accuracy 0.0."""
    chosen = torch.tensor([0.0, 1.0, 2.0, 3.0])
    rejected = torch.tensor([1.0, 2.0, 3.0, 4.0])
    assert compute_accuracy(chosen, rejected).item() == 0.0
