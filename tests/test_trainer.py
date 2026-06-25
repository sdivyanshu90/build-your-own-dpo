# tests/test_trainer.py
"""Integration tests for :class:`dpo.trainer.DPOTrainer`."""

from __future__ import annotations

import torch
import torch.nn as nn

from dpo.config import DPOConfig
from dpo.loss import DPOLoss, DPOLossOutput
from dpo.trainer import DPOTrainer


def test_trainer_compute_loss_returns_valid_output(
    tiny_policy, tiny_reference, dpo_config, preference_batch
) -> None:
    """A full forward pass returns a finite, well-formed DPOLossOutput."""
    trainer = DPOTrainer(
        tiny_policy, tiny_reference, dpo_config, DPOLoss(dpo_config)
    )
    output = trainer.compute_dpo_loss(preference_batch)

    assert isinstance(output, DPOLossOutput)
    assert output.loss.dim() == 0
    assert output.loss.isfinite()
    # Chosen/rejected halves each have BATCH_SIZE entries.
    assert output.chosen_rewards.shape == output.rejected_rewards.shape


def test_trainer_reference_gradients_are_none(
    tiny_policy, tiny_reference, dpo_config, preference_batch
) -> None:
    """The frozen reference never accumulates gradients."""
    trainer = DPOTrainer(
        tiny_policy, tiny_reference, dpo_config, DPOLoss(dpo_config)
    )
    output = trainer.compute_dpo_loss(preference_batch)
    output.loss.backward()

    assert all(param.grad is None for param in tiny_reference.parameters())


def test_trainer_policy_gradients_exist(
    tiny_policy, tiny_reference, dpo_config, preference_batch
) -> None:
    """At least one policy parameter receives a gradient after backward."""
    trainer = DPOTrainer(
        tiny_policy, tiny_reference, dpo_config, DPOLoss(dpo_config)
    )
    output = trainer.compute_dpo_loss(preference_batch)
    output.loss.backward()

    assert any(
        param.grad is not None for param in tiny_policy.parameters()
    )


def test_evaluation_step_returns_metrics_dict(
    tiny_policy, tiny_reference, dpo_config, preference_batch
) -> None:
    """evaluation_step returns all standard scalar metrics."""
    trainer = DPOTrainer(
        tiny_policy, tiny_reference, dpo_config, DPOLoss(dpo_config)
    )
    metrics = trainer.evaluation_step(preference_batch)

    expected_keys = {
        "loss",
        "reward_margin",
        "accuracy",
        "chosen_rewards_mean",
        "rejected_rewards_mean",
    }
    assert expected_keys.issubset(metrics.keys())
    assert all(isinstance(value, float) for value in metrics.values())


def test_trainer_works_without_reference(tiny_policy, preference_batch) -> None:
    """reference=None with reference_free=True runs without crashing."""
    config = DPOConfig(beta=0.1, loss_type="dpo", reference_free=True)
    trainer = DPOTrainer(tiny_policy, None, config, DPOLoss(config))

    output = trainer.compute_dpo_loss(preference_batch)
    assert output.loss.isfinite()


def test_enable_gradient_checkpointing_is_noop_for_plain_module(
    tiny_policy, dpo_config
) -> None:
    """Calling the helper on a model without the hooks is a harmless no-op."""
    trainer = DPOTrainer(tiny_policy, None, dpo_config, DPOLoss(dpo_config))
    # tiny_policy exposes neither hook; the call must simply do nothing.
    trainer.enable_gradient_checkpointing()


def test_enable_gradient_checkpointing_calls_hooks(dpo_config) -> None:
    """When the policy exposes the hooks, both are invoked."""

    class _CheckpointablePolicy(nn.Module):
        """Minimal module recording whether the checkpoint hooks were called."""

        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(4, 4)
            self.checkpointing_enabled = False
            self.input_grads_enabled = False

        def gradient_checkpointing_enable(self) -> None:
            self.checkpointing_enabled = True

        def enable_input_require_grads(self) -> None:
            self.input_grads_enabled = True

        def forward(
            self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
        ) -> torch.Tensor:
            return self.linear(input_ids)

    policy = _CheckpointablePolicy()
    trainer = DPOTrainer(policy, None, dpo_config, DPOLoss(dpo_config))
    trainer.enable_gradient_checkpointing()

    assert policy.checkpointing_enabled
    assert policy.input_grads_enabled
