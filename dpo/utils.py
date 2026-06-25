# dpo/utils.py
"""Log-probability and batching utilities for DPO.

These helpers turn raw model ``logits`` into the *sequence* log-probabilities
that the DPO loss consumes, and provide the plumbing needed to run the
chosen/rejected pair through a single forward pass (the "concatenated batch"
optimisation described in Appendix B of Rafailov et al., 2023).

Every function is fully typed and side-effect free.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

# When length-normalising we divide by the number of unpadded tokens. A fully
# padded sequence has zero tokens, so we clamp the divisor to avoid 0/0 = NaN.
# The clamped sequence contributes 0 to the loss anyway because all of its
# per-token log-probs were masked to 0.
LENGTH_CLAMP_MIN = 1.0  # smallest allowed sequence length when averaging

# Index used to replace token ids at padded positions before ``gather``. Any
# in-vocabulary index works because the gathered value is masked out
# afterwards; 0 is always a valid index for a non-empty vocabulary.
SAFE_PAD_INDEX = 0  # placeholder index for padded positions


def get_sequence_log_probs(
    logits: torch.Tensor,
    labels: torch.Tensor,
    attention_mask: torch.Tensor,
    average_log_prob: bool = False,
) -> torch.Tensor:
    """Compute the log-probability of each label sequence under ``logits``.

    For a sequence ``y = (t_1, ..., t_n)`` the sequence log-probability is

    .. math::

        \\log \\pi(y \\mid x) = \\sum_{i=1}^{n} \\log \\pi(t_i \\mid x, t_{<i})

    i.e. the **sum** of the per-token log-probabilities. We sum rather than
    average by default because the probability of a sequence is the *product* of
    its per-token probabilities, and the logarithm of a product is a sum.
    Averaging would silently turn the score into a per-token geometric mean,
    which artificially rewards longer sequences (each extra token can only lower
    the summed log-probability, but averaging removes that penalty). Length
    normalisation is therefore opt-in via ``average_log_prob``.

    The ``logits`` and ``labels`` tensors are assumed to be already aligned:
    ``logits[b, i]`` is the distribution from which ``labels[b, i]`` was (or
    should be) drawn. If you are scoring autoregressive LM outputs, shift the
    logits/labels by one position *before* calling this function.

    Args:
        logits: Unnormalised scores of shape ``(batch, seq_len, vocab_size)``.
        labels: Token ids of shape ``(batch, seq_len)``.
        attention_mask: Mask of shape ``(batch, seq_len)`` where ``1`` marks a
            real token and ``0`` marks padding.
        average_log_prob: If ``True``, divide the summed log-probability by the
            number of unpadded tokens (length normalisation / token-level KL).

    Returns:
        A tensor of shape ``(batch,)`` containing one (summed or averaged)
        log-probability per sequence.

    Raises:
        AssertionError: If ``labels`` and ``attention_mask`` have different
            shapes.
    """
    # Contract: labels and the mask must describe the same positions.
    assert labels.shape == attention_mask.shape, (
        "labels and attention_mask must have the same shape, got "
        f"{tuple(labels.shape)} and {tuple(attention_mask.shape)}."
    )

    # ``gather`` requires integer indices and every index to be in range. Padded
    # positions may carry arbitrary ids, so we temporarily replace them with a
    # known-valid index; their contribution is masked to 0 below regardless.
    labels = labels.long()
    safe_labels = labels.masked_fill(attention_mask == 0, SAFE_PAD_INDEX)

    # Convert logits to log-probabilities along the vocabulary axis. We use
    # ``log_softmax`` (a single numerically stable kernel) rather than
    # ``log(softmax(...))`` and rather than a cross-entropy call that would
    # internally reduce over the batch/sequence and hide the per-token values.
    log_probs = F.log_softmax(logits, dim=-1)  # (batch, seq_len, vocab_size)

    # Pick out the log-probability assigned to each *actual* label token.
    # ``gather`` indexes the vocabulary dimension with the label id.
    per_token_log_probs = torch.gather(
        log_probs, dim=-1, index=safe_labels.unsqueeze(-1)
    ).squeeze(-1)  # (batch, seq_len)

    # Zero out padded positions so they contribute nothing to the sum. We cast
    # the mask to the log-prob dtype first so the multiply stays in float.
    mask = attention_mask.to(per_token_log_probs.dtype)
    per_token_log_probs = per_token_log_probs * mask

    # Sum over the sequence dimension: log of a product of token probabilities.
    sequence_log_probs = per_token_log_probs.sum(dim=-1)  # (batch,)

    if average_log_prob:
        # Token-count per sequence, clamped so fully padded rows do not divide
        # by zero (they already sum to 0, so the result stays 0).
        token_counts = mask.sum(dim=-1).clamp(min=LENGTH_CLAMP_MIN)
        sequence_log_probs = sequence_log_probs / token_counts

    return sequence_log_probs


def build_preference_batch(
    chosen_input_ids: torch.Tensor,
    chosen_attention_mask: torch.Tensor,
    chosen_labels: torch.Tensor,
    rejected_input_ids: torch.Tensor,
    rejected_attention_mask: torch.Tensor,
    rejected_labels: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Concatenate chosen and rejected examples for a single forward pass.

    Running the policy (and reference) once over ``[chosen; rejected]`` is
    cheaper and numerically identical to two separate passes, and it keeps the
    two halves on exactly the same kernels/precision. The chosen examples occupy
    the first ``batch`` rows and the rejected examples the last ``batch`` rows.

    Args:
        chosen_input_ids: ``(batch, seq_len)`` token ids of the chosen response.
        chosen_attention_mask: ``(batch, seq_len)`` mask for the chosen response.
        chosen_labels: ``(batch, seq_len)`` label ids for the chosen response.
        rejected_input_ids: ``(batch, seq_len)`` token ids of the rejected
            response.
        rejected_attention_mask: ``(batch, seq_len)`` mask for the rejected
            response.
        rejected_labels: ``(batch, seq_len)`` label ids for the rejected
            response.

    Returns:
        A dict with keys ``input_ids``, ``attention_mask``, ``labels`` (each of
        shape ``(2 * batch, seq_len)``) and ``chosen_mask`` (a boolean tensor of
        shape ``(2 * batch,)`` that is ``True`` for the chosen rows).
    """
    # Concatenate along the batch dimension (dim=0). Chosen first, rejected last.
    input_ids = torch.cat([chosen_input_ids, rejected_input_ids], dim=0)
    attention_mask = torch.cat(
        [chosen_attention_mask, rejected_attention_mask], dim=0
    )
    labels = torch.cat([chosen_labels, rejected_labels], dim=0)

    batch_size = chosen_input_ids.shape[0]
    total = input_ids.shape[0]
    # Boolean selector marking the first ``batch_size`` rows as the chosen half.
    chosen_mask = torch.zeros(total, dtype=torch.bool, device=input_ids.device)
    chosen_mask[:batch_size] = True

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "chosen_mask": chosen_mask,
    }


def split_preference_outputs(
    logits: torch.Tensor,
    chosen_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split a concatenated-batch output back into chosen and rejected halves.

    Args:
        logits: Tensor of shape ``(2 * batch, ...)`` produced from a batch built
            by :func:`build_preference_batch`. Any trailing dimensions are
            preserved.
        chosen_mask: Boolean tensor of shape ``(2 * batch,)`` marking the chosen
            rows (the first half).

    Returns:
        A ``(chosen, rejected)`` tuple. ``chosen`` contains the rows where
        ``chosen_mask`` is ``True`` and ``rejected`` the remainder, each of
        shape ``(batch, ...)``.
    """
    chosen = logits[chosen_mask]
    rejected = logits[~chosen_mask]
    return chosen, rejected


def compute_accuracy(
    chosen_log_probs: torch.Tensor,
    rejected_log_probs: torch.Tensor,
) -> torch.Tensor:
    """Fraction of pairs where the policy scores the chosen response higher.

    This is the primary diagnostic for DPO training: it measures whether the
    (implicit) reward ordering agrees with the human preference labels. Unlike
    perplexity it is insensitive to the absolute scale of the log-probabilities
    and directly reflects the quantity the loss is optimising. The result is the
    mean of a ``0/1`` indicator, hence always lies in ``[0, 1]``.

    Args:
        chosen_log_probs: ``(batch,)`` score for the chosen response (a
            log-probability or an implicit reward).
        rejected_log_probs: ``(batch,)`` score for the rejected response.

    Returns:
        A scalar tensor in ``[0, 1]`` — the fraction of correctly ordered pairs.
    """
    # Strict ``>`` so exact ties count as incorrect (the model expressed no
    # preference). ``.float().mean()`` turns the boolean indicator into a rate.
    correct = (chosen_log_probs > rejected_log_probs).float()
    return correct.mean()
