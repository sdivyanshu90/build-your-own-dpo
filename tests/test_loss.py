# tests/test_loss.py
"""Unit, numerical and behavioural tests for the DPO loss family."""

from __future__ import annotations

import warnings

import pytest
import torch

from dpo.config import DPOConfig
from dpo.loss import (
    CDPOLoss,
    DPOLoss,
    DPOLossBase,
    DPOLossOutput,
    IPOLoss,
    RPOLoss,
    create_dpo_loss,
)
from dpo.trainer import DPOTrainer

SEED = 42


# --------------------------------------------------------------------------- #
# Mathematical correctness                                                     #
# --------------------------------------------------------------------------- #


def test_loss_equals_manual_calculation() -> None:
    """DPOLoss matches a hand-rolled DPO computation to within 1e-5.

    The reference value is computed with raw PyTorch ops only (no call to the
    class under test) so this genuinely validates the implementation.
    """
    beta = 0.1
    policy_chosen = torch.tensor([-2.0, -3.0, -1.5, -4.0])
    policy_rejected = torch.tensor([-2.5, -2.0, -3.0, -3.5])
    reference_chosen = torch.tensor([-2.2, -2.8, -1.7, -3.9])
    reference_rejected = torch.tensor([-2.4, -2.1, -2.9, -3.6])

    # Manual DPO loss: -mean(log sigmoid(beta * (lr_w - lr_l))).
    log_ratio_w = policy_chosen - reference_chosen
    log_ratio_l = policy_rejected - reference_rejected
    logits = beta * (log_ratio_w - log_ratio_l)
    manual_loss = -torch.log(torch.sigmoid(logits)).mean()

    loss_fn = DPOLoss(DPOConfig(beta=beta, loss_type="dpo"))
    output = loss_fn.forward(
        policy_chosen, policy_rejected, reference_chosen, reference_rejected
    )

    assert torch.allclose(output.loss, manual_loss, atol=1e-5)


def test_preferred_response_lower_loss(dpo_loss_fn: DPOLoss) -> None:
    """Loss is lower when the policy clearly prefers the chosen response."""
    reference = torch.zeros(4)
    # Strong preference: chosen >> rejected.
    pref_chosen = torch.zeros(4)
    pref_rejected = torch.full((4,), -3.0)
    # No preference: chosen == rejected.
    equal_chosen = torch.zeros(4)
    equal_rejected = torch.zeros(4)

    loss_preferred = dpo_loss_fn.forward(
        pref_chosen, pref_rejected, reference, reference
    ).loss
    loss_equal = dpo_loss_fn.forward(
        equal_chosen, equal_rejected, reference, reference
    ).loss

    assert loss_preferred < loss_equal


def test_ipo_loss_degenerate_prevention() -> None:
    """IPO penalises an unboundedly large margin; DPO rewards it.

    This is the core IPO insight: by targeting a *finite* margin 1/(2β) the IPO
    loss increases once the margin overshoots, removing DPO's degenerate
    equilibrium at margin -> +inf.
    """
    beta = 0.1
    reference = torch.zeros(4)
    ipo = IPOLoss(DPOConfig(beta=beta, loss_type="ipo"))
    dpo = DPOLoss(DPOConfig(beta=beta, loss_type="dpo"))

    # Margin equal to the IPO target 1/(2β) = 5.0 -> ~zero IPO loss.
    target_chosen = torch.full((4,), 5.0)
    target_rejected = torch.zeros(4)
    # A vastly larger margin.
    huge_chosen = torch.full((4,), 100.0)
    huge_rejected = torch.zeros(4)

    ipo_target = ipo.forward(
        target_chosen, target_rejected, reference, reference
    ).loss
    ipo_huge = ipo.forward(huge_chosen, huge_rejected, reference, reference).loss
    # IPO loss grows as the margin overshoots the target.
    assert ipo_huge > ipo_target

    dpo_target = dpo.forward(
        target_chosen, target_rejected, reference, reference
    ).loss
    dpo_huge = dpo.forward(huge_chosen, huge_rejected, reference, reference).loss
    # DPO, in contrast, keeps decreasing as the margin grows.
    assert dpo_huge < dpo_target


def test_cdpo_loss_at_zero_smoothing_equals_dpo() -> None:
    """cDPO with label_smoothing=0 is numerically identical to DPO."""
    torch.manual_seed(SEED)
    policy_chosen = torch.randn(8)
    policy_rejected = torch.randn(8)
    reference_chosen = torch.randn(8)
    reference_rejected = torch.randn(8)

    dpo = DPOLoss(DPOConfig(beta=0.1, loss_type="dpo"))
    cdpo = CDPOLoss(DPOConfig(beta=0.1, loss_type="cdpo", label_smoothing=0.0))

    dpo_out = dpo.forward(
        policy_chosen, policy_rejected, reference_chosen, reference_rejected
    )
    cdpo_out = cdpo.forward(
        policy_chosen, policy_rejected, reference_chosen, reference_rejected
    )

    assert torch.allclose(dpo_out.loss, cdpo_out.loss, atol=1e-6)
    assert torch.allclose(dpo_out.chosen_rewards, cdpo_out.chosen_rewards)
    assert torch.allclose(dpo_out.rejected_rewards, cdpo_out.rejected_rewards)


def test_reference_required_raises_when_not_reference_free() -> None:
    """Passing None references without reference_free raises ValueError."""
    loss_fn = DPOLoss(DPOConfig(beta=0.1, loss_type="dpo"))
    policy_chosen = torch.zeros(2)
    policy_rejected = torch.zeros(2)
    with pytest.raises(ValueError):
        loss_fn.forward(policy_chosen, policy_rejected, None, None)


def test_abstract_base_forward_raises_not_implemented(dpo_config) -> None:
    """A subclass delegating to the base forward hits NotImplementedError."""

    class _PassthroughLoss(DPOLossBase):
        def forward(  # type: ignore[override]
            self, *args, **kwargs
        ) -> DPOLossOutput:
            # Deliberately delegate to the un-implemented base method.
            return super().forward(*args, **kwargs)

    loss_fn = _PassthroughLoss(dpo_config)
    with pytest.raises(NotImplementedError):
        loss_fn.forward(torch.zeros(2), torch.zeros(2))


def test_reference_free_mode() -> None:
    """reference_free=True uses raw policy log-probs and accepts None refs."""
    beta = 0.1
    config = DPOConfig(beta=beta, loss_type="dpo", reference_free=True)
    loss_fn = DPOLoss(config)

    torch.manual_seed(SEED)
    policy_chosen = torch.randn(4)
    policy_rejected = torch.randn(4)

    output = loss_fn.forward(policy_chosen, policy_rejected, None, None)

    assert torch.isfinite(output.loss)
    # Implicit reward is β * raw policy log-prob (no reference subtraction).
    assert torch.allclose(output.chosen_rewards, beta * policy_chosen)
    assert torch.allclose(output.rejected_rewards, beta * policy_rejected)


# --------------------------------------------------------------------------- #
# Numerical stability                                                          #
# --------------------------------------------------------------------------- #


def test_loss_is_finite_for_large_inputs() -> None:
    """Extreme log-prob gaps stay finite and raise no warnings (β=1.0)."""
    config = DPOConfig(beta=1.0, loss_type="dpo")
    loss_fn = DPOLoss(config)
    policy_chosen = torch.zeros(4)
    policy_rejected = torch.full((4,), -1000.0)
    reference = torch.zeros(4)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # Both orderings of the extreme gap.
        forward_out = loss_fn.forward(
            policy_chosen, policy_rejected, reference, reference
        )
        reverse_out = loss_fn.forward(
            policy_rejected, policy_chosen, reference, reference
        )

    assert torch.isfinite(forward_out.loss)
    assert torch.isfinite(reverse_out.loss)
    assert len(caught) == 0


def test_loss_is_finite_for_very_small_beta() -> None:
    """A tiny β=1e-4 does not produce NaN/inf."""
    config = DPOConfig(beta=1e-4, loss_type="dpo")
    loss_fn = DPOLoss(config)
    torch.manual_seed(SEED)
    policy_chosen = torch.randn(4) * 10.0
    policy_rejected = torch.randn(4) * 10.0
    reference_chosen = torch.randn(4) * 10.0
    reference_rejected = torch.randn(4) * 10.0

    output = loss_fn.forward(
        policy_chosen, policy_rejected, reference_chosen, reference_rejected
    )
    assert torch.isfinite(output.loss)


def test_gradient_is_finite(
    tiny_policy, tiny_reference, dpo_config, preference_batch
) -> None:
    """Back-propagating the loss yields finite gradients on every policy param."""
    trainer = DPOTrainer(
        tiny_policy, tiny_reference, dpo_config, DPOLoss(dpo_config)
    )
    output = trainer.compute_dpo_loss(preference_batch)
    output.loss.backward()

    assert all(
        param.grad.isfinite().all()
        for param in tiny_policy.parameters()
        if param.grad is not None
    )


def test_no_nan_with_padded_sequences(tiny_policy, tiny_reference) -> None:
    """Fully padded tails produce no NaN in either the loss or the gradients."""
    config = DPOConfig(beta=0.1, loss_type="dpo")
    trainer = DPOTrainer(tiny_policy, tiny_reference, config, DPOLoss(config))

    torch.manual_seed(SEED)
    batch_size, seq_len, real_len = 2, 8, 4
    input_ids = torch.randint(1, 100, (2 * batch_size, seq_len))
    # Real tokens only in the first ``real_len`` positions; the rest is padding.
    attention_mask = torch.zeros(2 * batch_size, seq_len, dtype=torch.long)
    attention_mask[:, :real_len] = 1
    labels = input_ids.clone()
    chosen_mask = torch.zeros(2 * batch_size, dtype=torch.bool)
    chosen_mask[:batch_size] = True

    batch = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "chosen_mask": chosen_mask,
    }

    output = trainer.compute_dpo_loss(batch)
    assert not torch.isnan(output.loss)
    output.loss.backward()
    for param in tiny_policy.parameters():
        if param.grad is not None:
            assert not torch.isnan(param.grad).any()


# --------------------------------------------------------------------------- #
# Shape contracts                                                             #
# --------------------------------------------------------------------------- #


def test_output_shapes(dpo_loss_fn: DPOLoss) -> None:
    """Loss/margin/accuracy are scalars; rewards have shape (batch,)."""
    batch_size = 4
    torch.manual_seed(SEED)
    policy_chosen = torch.randn(batch_size)
    policy_rejected = torch.randn(batch_size)
    reference_chosen = torch.randn(batch_size)
    reference_rejected = torch.randn(batch_size)

    output = dpo_loss_fn.forward(
        policy_chosen, policy_rejected, reference_chosen, reference_rejected
    )

    assert output.loss.dim() == 0
    assert output.chosen_rewards.shape == (batch_size,)
    assert output.rejected_rewards.shape == (batch_size,)
    assert output.reward_margin.dim() == 0
    assert output.accuracy.dim() == 0


def test_batch_size_1(dpo_loss_fn: DPOLoss) -> None:
    """Batch size 1 works without squeeze errors."""
    policy_chosen = torch.tensor([-1.0])
    policy_rejected = torch.tensor([-2.0])
    reference = torch.tensor([-1.5])

    output = dpo_loss_fn.forward(
        policy_chosen, policy_rejected, reference, reference
    )
    assert output.loss.dim() == 0
    assert output.chosen_rewards.shape == (1,)


def test_large_batch(dpo_loss_fn: DPOLoss) -> None:
    """A large batch (32) over long sequences (512) is handled correctly."""
    torch.manual_seed(SEED)
    batch_size, seq_len = 32, 512
    # Build sequence log-probs by summing per-token log-probs over 512 tokens.
    policy_chosen = torch.randn(batch_size, seq_len).sum(dim=-1)
    policy_rejected = torch.randn(batch_size, seq_len).sum(dim=-1)
    reference_chosen = torch.randn(batch_size, seq_len).sum(dim=-1)
    reference_rejected = torch.randn(batch_size, seq_len).sum(dim=-1)

    output = dpo_loss_fn.forward(
        policy_chosen, policy_rejected, reference_chosen, reference_rejected
    )
    assert torch.isfinite(output.loss)
    assert output.chosen_rewards.shape == (batch_size,)


# --------------------------------------------------------------------------- #
# Behavioural tests                                                           #
# --------------------------------------------------------------------------- #


def test_accuracy_is_1_when_policy_always_prefers_chosen(
    dpo_loss_fn: DPOLoss,
) -> None:
    """Accuracy is 1.0 when every chosen log-ratio exceeds the rejected one."""
    policy_chosen = torch.zeros(4)
    policy_rejected = torch.full((4,), -5.0)
    reference = torch.zeros(4)

    output = dpo_loss_fn.forward(
        policy_chosen, policy_rejected, reference, reference
    )
    assert output.accuracy.item() == 1.0


def test_accuracy_is_0_when_policy_always_prefers_rejected(
    dpo_loss_fn: DPOLoss,
) -> None:
    """Accuracy is 0.0 when every rejected log-ratio exceeds the chosen one."""
    policy_chosen = torch.full((4,), -5.0)
    policy_rejected = torch.zeros(4)
    reference = torch.zeros(4)

    output = dpo_loss_fn.forward(
        policy_chosen, policy_rejected, reference, reference
    )
    assert output.accuracy.item() == 0.0


@pytest.mark.parametrize(
    "chosen, rejected, expect_positive_margin",
    [
        # Majority (3/4) prefer chosen -> accuracy 0.75 -> margin > 0.
        ([1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 2.0], True),
        # Majority (3/4) prefer rejected -> accuracy 0.25 -> margin < 0.
        ([0.0, 0.0, 0.0, 2.0], [1.0, 1.0, 1.0, 1.0], False),
    ],
)
def test_reward_margin_sign(
    dpo_loss_fn: DPOLoss,
    chosen: list[float],
    rejected: list[float],
    expect_positive_margin: bool,
) -> None:
    """reward_margin > 0 iff accuracy > 0.5 on a symmetric batch."""
    policy_chosen = torch.tensor(chosen)
    policy_rejected = torch.tensor(rejected)
    reference = torch.zeros(4)

    output = dpo_loss_fn.forward(
        policy_chosen, policy_rejected, reference, reference
    )
    margin_positive = output.reward_margin.item() > 0
    accuracy_above_half = output.accuracy.item() > 0.5
    assert margin_positive == accuracy_above_half == expect_positive_margin


def test_loss_decreases_with_gradient_step(
    tiny_policy, tiny_reference, dpo_config, preference_batch
) -> None:
    """A few SGD steps on the same batch reduce the DPO loss."""
    trainer = DPOTrainer(
        tiny_policy, tiny_reference, dpo_config, DPOLoss(dpo_config)
    )
    optimizer = torch.optim.SGD(tiny_policy.parameters(), lr=0.1)

    loss_before = trainer.compute_dpo_loss(preference_batch).loss.item()
    for _ in range(5):
        optimizer.zero_grad()
        loss = trainer.compute_dpo_loss(preference_batch).loss
        loss.backward()
        optimizer.step()
    loss_after = trainer.compute_dpo_loss(preference_batch).loss.item()

    assert loss_after < loss_before


@pytest.mark.parametrize("loss_type", ["dpo", "ipo", "cdpo", "slic", "rpo"])
def test_all_loss_types_run(loss_type: str) -> None:
    """Every loss variant produces a finite loss and a variant-specific metric."""
    torch.manual_seed(SEED)
    policy_chosen = torch.randn(4) - 1.0
    policy_rejected = torch.randn(4) - 1.0
    reference_chosen = torch.randn(4) - 1.0
    reference_rejected = torch.randn(4) - 1.0

    # Configure only the fields each variant is allowed to consume.
    kwargs: dict[str, float] = {}
    if loss_type == "cdpo":
        kwargs["label_smoothing"] = 0.1
    if loss_type in ("slic", "rpo"):
        kwargs["sft_weight"] = 0.1
    config = DPOConfig(beta=0.1, loss_type=loss_type, **kwargs)
    loss_fn = create_dpo_loss(config)

    output = loss_fn.forward(
        policy_chosen, policy_rejected, reference_chosen, reference_rejected
    )

    assert isinstance(output, DPOLossOutput)
    assert torch.isfinite(output.loss)
    # Each variant must surface at least one diagnostic keyed by its own name.
    assert any(key.startswith(loss_type) for key in output.metrics)


def test_sft_weight_increases_rpo_loss() -> None:
    """A positive RPO sft_weight raises the loss when y_w is suboptimal."""
    # Suboptimal: the chosen response has a low (very negative) log-prob.
    policy_chosen = torch.full((4,), -5.0)
    policy_rejected = torch.full((4,), -5.0)
    reference = torch.zeros(4)

    loss_no_sft = RPOLoss(
        DPOConfig(beta=0.1, loss_type="rpo", sft_weight=0.0)
    ).forward(policy_chosen, policy_rejected, reference, reference).loss
    loss_with_sft = RPOLoss(
        DPOConfig(beta=0.1, loss_type="rpo", sft_weight=0.5)
    ).forward(policy_chosen, policy_rejected, reference, reference).loss

    assert loss_with_sft >= loss_no_sft
