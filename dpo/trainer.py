# dpo/trainer.py
"""A framework-agnostic training helper for DPO.

:class:`DPOTrainer` wires a policy model, an optional frozen reference model, a
:class:`~dpo.config.DPOConfig` and a :class:`~dpo.loss.DPOLossBase` together. It
is deliberately *not* coupled to HuggingFace's ``Trainer``: it works with any
``torch.nn.Module`` whose forward pass returns logits (either a raw tensor or an
object exposing a ``.logits`` attribute). A HuggingFace-compatible wrapper lives
in ``docs/examples/hf_integration.py``.
"""

from __future__ import annotations

from typing import cast

import torch
import torch.nn as nn

from dpo.config import DPOConfig
from dpo.loss import DPOLossBase, DPOLossOutput
from dpo.utils import get_sequence_log_probs, split_preference_outputs


class DPOTrainer:
    """Compute DPO losses and metrics for a policy/reference model pair.

    Args:
        policy: The trainable model. Must map ``(input_ids, attention_mask)`` to
            logits of shape ``(batch, seq_len, vocab_size)``.
        reference: The frozen reference model, or ``None`` for reference-free
            training. When provided it is switched to eval mode and all of its
            parameters have ``requires_grad`` disabled.
        config: The DPO configuration.
        loss_fn: A concrete :class:`~dpo.loss.DPOLossBase` instance whose
            ``forward`` produces the loss.
    """

    def __init__(
        self,
        policy: nn.Module,
        reference: nn.Module | None,
        config: DPOConfig,
        loss_fn: DPOLossBase,
    ) -> None:
        self.policy = policy
        self.reference = reference
        self.config = config
        self.loss_fn = loss_fn

        if reference is not None:
            # The reference is frozen: it provides a fixed anchor distribution
            # and must never receive gradients.
            reference.eval()
            for param in reference.parameters():
                param.requires_grad_(False)

    # ------------------------------------------------------------------ #
    # Model plumbing                                                      #
    # ------------------------------------------------------------------ #

    def enable_gradient_checkpointing(self) -> None:
        """Enable activation checkpointing on the policy if it is supported.

        Gradient checkpointing trades compute for memory by recomputing
        activations in the backward pass. For models whose first checkpointed
        block is a frozen embedding (common in HuggingFace), the inputs must be
        told to require grad, otherwise the recomputation graph is empty. We
        call the relevant hooks only when the policy exposes them, so this is a
        no-op for plain ``nn.Module`` policies.
        """
        enable_ckpt = getattr(self.policy, "gradient_checkpointing_enable", None)
        if callable(enable_ckpt):
            enable_ckpt()
        require_grads = getattr(self.policy, "enable_input_require_grads", None)
        if callable(require_grads):
            require_grads()

    @staticmethod
    def _forward_logits(
        model: nn.Module,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Run ``model`` and normalise its output to a plain logits tensor.

        Args:
            model: Any module returning logits or an object with ``.logits``.
            input_ids: ``(batch, seq_len)`` token ids.
            attention_mask: ``(batch, seq_len)`` attention mask.

        Returns:
            Logits of shape ``(batch, seq_len, vocab_size)``.
        """
        output = model(input_ids, attention_mask=attention_mask)
        # HuggingFace models return a ``ModelOutput`` exposing ``.logits``;
        # plain modules return the tensor directly. Support both. The cast tells
        # the type checker the dynamic ``getattr`` result is a Tensor.
        logits = getattr(output, "logits", output)
        return cast(torch.Tensor, logits)

    def _sequence_log_probs(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Reduce logits to per-sequence log-probs honouring the config flags.

        Both ``length_normalization`` and ``token_level_kl`` request a per-token
        average instead of a sum (a token-level rather than sequence-level
        score), so either flag enables averaging.
        """
        average_log_prob = (
            self.config.length_normalization or self.config.token_level_kl
        )
        return get_sequence_log_probs(
            logits, labels, attention_mask, average_log_prob=average_log_prob
        )

    # ------------------------------------------------------------------ #
    # Loss / metrics                                                      #
    # ------------------------------------------------------------------ #

    def compute_dpo_loss(self, batch: dict[str, torch.Tensor]) -> DPOLossOutput:
        """Compute the DPO loss for a concatenated preference batch.

        The ``batch`` is expected to follow the layout produced by
        :func:`~dpo.utils.build_preference_batch`: the chosen and rejected
        examples are stacked along the batch dimension and a boolean
        ``chosen_mask`` marks the chosen half. This lets us run a *single*
        forward pass through the policy (and, if present, the reference) instead
        of two, which is both faster and keeps both halves on identical kernels.

        Args:
            batch: Dict with keys ``input_ids``, ``attention_mask``, ``labels``
                (each ``(2*batch, seq_len)``) and ``chosen_mask``
                (``(2*batch,)`` bool).

        Returns:
            The :class:`~dpo.loss.DPOLossOutput` for this batch.
        """
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        labels = batch["labels"]
        chosen_mask = batch["chosen_mask"]

        # Single forward pass over [chosen; rejected] for the trainable policy.
        policy_logits = self._forward_logits(
            self.policy, input_ids, attention_mask
        )
        policy_log_probs = self._sequence_log_probs(
            policy_logits, labels, attention_mask
        )
        policy_chosen_lp, policy_rejected_lp = split_preference_outputs(
            policy_log_probs, chosen_mask
        )

        # Reference forward pass under ``no_grad`` (it is frozen). Skipped when
        # reference-free or no reference model was supplied.
        if self.config.reference_free or self.reference is None:
            reference_chosen_lp: torch.Tensor | None = None
            reference_rejected_lp: torch.Tensor | None = None
        else:
            with torch.no_grad():
                reference_logits = self._forward_logits(
                    self.reference, input_ids, attention_mask
                )
                reference_log_probs = self._sequence_log_probs(
                    reference_logits, labels, attention_mask
                )
            reference_chosen_lp, reference_rejected_lp = split_preference_outputs(
                reference_log_probs, chosen_mask
            )

        return self.loss_fn.forward(
            policy_chosen_lp,
            policy_rejected_lp,
            reference_chosen_lp,
            reference_rejected_lp,
        )

    def _metrics_dict(self, output: DPOLossOutput) -> dict[str, float]:
        """Flatten a :class:`DPOLossOutput` into a ``str -> float`` dict.

        Args:
            output: The loss output to summarise.

        Returns:
            A dict containing the standard scalar metrics plus every
            variant-specific entry from ``output.metrics``.
        """
        metrics: dict[str, float] = {
            "loss": output.loss.item(),
            "reward_margin": output.reward_margin.item(),
            "accuracy": output.accuracy.item(),
            "chosen_rewards_mean": output.chosen_rewards.mean().item(),
            "rejected_rewards_mean": output.rejected_rewards.mean().item(),
        }
        # Merge in any variant-specific diagnostics without clobbering the
        # standard keys above.
        metrics.update(output.metrics)
        return metrics

    def get_batch_metrics(
        self, batch: dict[str, torch.Tensor]
    ) -> dict[str, float]:
        """Compute all metrics for ``batch`` without tracking gradients.

        Args:
            batch: A concatenated preference batch (see
                :meth:`compute_dpo_loss`).

        Returns:
            The flattened metrics dict.
        """
        with torch.no_grad():
            output = self.compute_dpo_loss(batch)
        return self._metrics_dict(output)

    def evaluation_step(
        self, batch: dict[str, torch.Tensor]
    ) -> dict[str, float]:
        """Run one evaluation step and return its metrics.

        Args:
            batch: A concatenated preference batch.

        Returns:
            A metrics dict guaranteed to contain ``loss``, ``reward_margin``,
            ``accuracy``, ``chosen_rewards_mean`` and ``rejected_rewards_mean``.
        """
        return self.get_batch_metrics(batch)
