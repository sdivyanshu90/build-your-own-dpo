# dpo/loss.py
"""DPO loss functions and its principal variants.

This module is the heart of the project. It implements the standard DPO loss
(Rafailov et al., 2023) together with four variants — IPO (Azar et al., 2023),
cDPO (label-smoothed DPO), SLiC (Zhao/Mitchell et al., 2023) and RPO (Liu et
al., 2024) — behind a common :class:`DPOLossBase` interface.

Notation (matching the paper):
    * ``π_θ``  — the trainable policy.
    * ``π_ref`` — the frozen reference (usually the SFT checkpoint).
    * ``y_w``  — the chosen / winning response; ``y_l`` — the rejected one.
    * ``β``    — the KL temperature (``config.beta``).

The *implicit reward* assigned by DPO to a response ``y`` is

.. math::

    r_\\theta(x, y) = \\beta \\, \\log \\frac{\\pi_\\theta(y \\mid x)}
                                              {\\pi_{ref}(y \\mid x)}

which is exactly ``β`` times the log-ratio computed in
:meth:`DPOLossBase.compute_log_ratios`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from dpo.config import DPOConfig
from dpo.utils import compute_accuracy

# The argument to ``logsigmoid`` is ``β * (log_ratio_w - log_ratio_l)``. With a
# pathological batch this can blow up; ``logsigmoid`` itself is stable, but we
# clamp first as a defensive guard so that downstream ``.item()`` / logging
# never sees an inf. exp(500) is still finite in float64, and float32 saturates
# ``logsigmoid`` to ~0 / ~-x long before this, so 500 never distorts a
# legitimate gradient.
MAX_LOGIT_MAGNITUDE = 500.0  # clamp bound for the sigmoid argument


@dataclass
class DPOLossOutput:
    """Structured return value of every DPO loss ``forward``.

    Attributes:
        loss: Scalar training loss (already reduced over the batch).
        chosen_rewards: ``(batch,)`` implicit reward ``β·log(π_θ/π_ref)`` for
            ``y_w`` (detached — for logging only).
        rejected_rewards: ``(batch,)`` implicit reward for ``y_l`` (detached).
        reward_margin: Scalar ``mean(chosen_rewards - rejected_rewards)``.
        accuracy: Scalar in ``[0, 1]`` — fraction of pairs ranked correctly.
        metrics: Variant-specific diagnostics (always contains at least one
            key unique to the variant that produced it).
    """

    loss: torch.Tensor
    chosen_rewards: torch.Tensor
    rejected_rewards: torch.Tensor
    reward_margin: torch.Tensor
    accuracy: torch.Tensor
    metrics: dict[str, float]


class DPOLossBase(ABC):
    """Abstract base class for all DPO loss variants.

    Subclasses implement :meth:`forward`; the shared bookkeeping (log-ratio
    computation and reward/accuracy statistics) lives here so that the variants
    stay focused on their distinctive objective.

    Args:
        config: The :class:`~dpo.config.DPOConfig` driving the loss.
    """

    def __init__(self, config: DPOConfig) -> None:
        self.config = config
        # Cache the temperature; every variant reads it on the hot path.
        self.beta: float = config.beta

    def compute_log_ratios(
        self,
        policy_chosen_log_probs: torch.Tensor,
        policy_rejected_log_probs: torch.Tensor,
        reference_chosen_log_probs: torch.Tensor | None,
        reference_rejected_log_probs: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute ``log(π_θ(y|x) / π_ref(y|x))`` for the chosen and rejected y.

        In log-space the ratio is a difference, so this is simply
        ``policy_log_probs - reference_log_probs``. When ``config.reference_free``
        is set the reference term is dropped (equivalent to a uniform reference,
        whose log-probability is a constant that cancels in every pairwise
        objective), and the raw policy log-probabilities are returned unchanged.

        Args:
            policy_chosen_log_probs: ``(batch,)`` ``log π_θ(y_w | x)``.
            policy_rejected_log_probs: ``(batch,)`` ``log π_θ(y_l | x)``.
            reference_chosen_log_probs: ``(batch,)`` ``log π_ref(y_w | x)`` or
                ``None`` when ``reference_free``.
            reference_rejected_log_probs: ``(batch,)`` ``log π_ref(y_l | x)`` or
                ``None`` when ``reference_free``.

        Returns:
            ``(chosen_log_ratios, rejected_log_ratios)``, each ``(batch,)``.

        Raises:
            ValueError: If a reference is required but ``None`` was supplied.
        """
        if self.config.reference_free:
            # π_ref is uniform: log π_ref(y|x) is a constant independent of y,
            # so the log-ratio reduces to the raw policy log-probability.
            return policy_chosen_log_probs, policy_rejected_log_probs

        if (
            reference_chosen_log_probs is None
            or reference_rejected_log_probs is None
        ):
            raise ValueError(
                "reference log-probabilities are required when "
                "config.reference_free is False, but got None. Either pass the "
                "reference log-probs or set reference_free=True."
            )

        # log(a / b) = log(a) - log(b).
        chosen_log_ratios = policy_chosen_log_probs - reference_chosen_log_probs
        rejected_log_ratios = (
            policy_rejected_log_probs - reference_rejected_log_probs
        )
        return chosen_log_ratios, rejected_log_ratios

    def _reward_statistics(
        self,
        chosen_log_ratios: torch.Tensor,
        rejected_log_ratios: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Derive the standard reward diagnostics from the log-ratios.

        Args:
            chosen_log_ratios: ``(batch,)`` log-ratio for ``y_w``.
            rejected_log_ratios: ``(batch,)`` log-ratio for ``y_l``.

        Returns:
            ``(chosen_rewards, rejected_rewards, reward_margin, accuracy)``.
            Rewards are detached because they are diagnostics, not part of the
            loss graph.
        """
        # Implicit reward is β times the log-ratio (Eq. 5, Rafailov et al. 2023).
        chosen_rewards = self.beta * chosen_log_ratios.detach()
        rejected_rewards = self.beta * rejected_log_ratios.detach()
        reward_margin = (chosen_rewards - rejected_rewards).mean()
        # Accuracy is monotonic in the log-ratios (β > 0), so we can measure it
        # on the rewards directly.
        accuracy = compute_accuracy(chosen_rewards, rejected_rewards)
        return chosen_rewards, rejected_rewards, reward_margin, accuracy

    @abstractmethod
    def forward(
        self,
        policy_chosen_log_probs: torch.Tensor,
        policy_rejected_log_probs: torch.Tensor,
        reference_chosen_log_probs: torch.Tensor | None = None,
        reference_rejected_log_probs: torch.Tensor | None = None,
    ) -> DPOLossOutput:
        """Compute the loss for one batch of preference pairs.

        Args:
            policy_chosen_log_probs: ``(batch,)`` ``log π_θ(y_w | x)``.
            policy_rejected_log_probs: ``(batch,)`` ``log π_θ(y_l | x)``.
            reference_chosen_log_probs: ``(batch,)`` ``log π_ref(y_w | x)`` or
                ``None``.
            reference_rejected_log_probs: ``(batch,)`` ``log π_ref(y_l | x)`` or
                ``None``.

        Returns:
            A populated :class:`DPOLossOutput`.
        """
        raise NotImplementedError


class DPOLoss(DPOLossBase):
    """Standard Direct Preference Optimization loss.

    Implements Equation (7) of Rafailov et al., 2023::

        L_DPO = -E[ log σ( β·(log_ratio_w - log_ratio_l) ) ]
    """

    def forward(
        self,
        policy_chosen_log_probs: torch.Tensor,
        policy_rejected_log_probs: torch.Tensor,
        reference_chosen_log_probs: torch.Tensor | None = None,
        reference_rejected_log_probs: torch.Tensor | None = None,
    ) -> DPOLossOutput:
        """See :meth:`DPOLossBase.forward`."""
        chosen_log_ratios, rejected_log_ratios = self.compute_log_ratios(
            policy_chosen_log_probs,
            policy_rejected_log_probs,
            reference_chosen_log_probs,
            reference_rejected_log_probs,
        )

        # The "logits" of the preference: how much more the policy prefers y_w
        # over y_l, relative to the reference. This is the argument of σ in
        # Equation (7).
        preference_logits = chosen_log_ratios - rejected_log_ratios
        scaled_logits = (self.beta * preference_logits).clamp(
            min=-MAX_LOGIT_MAGNITUDE, max=MAX_LOGIT_MAGNITUDE
        )

        # We use ``F.logsigmoid`` instead of ``torch.log(torch.sigmoid(x))``:
        # logsigmoid(x) = -softplus(-x) is evaluated by a single fused kernel
        # that never forms the intermediate ``sigmoid(x)``. The naive version
        # underflows to ``log(0) = -inf`` for very negative x, whereas
        # logsigmoid stays finite and accurate across the whole range.
        per_example_loss = -F.logsigmoid(scaled_logits)  # Equation (7)
        loss = per_example_loss.mean()

        chosen_rewards, rejected_rewards, reward_margin, accuracy = (
            self._reward_statistics(chosen_log_ratios, rejected_log_ratios)
        )
        metrics = {
            # Variant-specific: the mean preference logit before scaling.
            "dpo_preference_logit_mean": preference_logits.detach().mean().item(),
            "dpo_loss": loss.detach().item(),
        }
        return DPOLossOutput(
            loss=loss,
            chosen_rewards=chosen_rewards,
            rejected_rewards=rejected_rewards,
            reward_margin=reward_margin,
            accuracy=accuracy,
            metrics=metrics,
        )


class IPOLoss(DPOLossBase):
    """Identity Preference Optimization (Azar et al., 2023).

    DPO's sigmoid objective is minimised only in the limit where the margin
    ``log_ratio_w - log_ratio_l`` tends to ``+∞``; with separable data this
    drives the policy to a degenerate, over-confident solution and effectively
    ignores ``β``. IPO replaces the sigmoid with a squared error that pins the
    margin to a *finite* target ``1 / (2β)``::

        L_IPO = E[ ( (log_ratio_w - log_ratio_l) - 1/(2β) )^2 ]

    Because the loss *increases* once the margin overshoots the target, IPO can
    never benefit from pushing the margin to infinity — the degenerate
    equilibrium is removed.
    """

    def forward(
        self,
        policy_chosen_log_probs: torch.Tensor,
        policy_rejected_log_probs: torch.Tensor,
        reference_chosen_log_probs: torch.Tensor | None = None,
        reference_rejected_log_probs: torch.Tensor | None = None,
    ) -> DPOLossOutput:
        """See :meth:`DPOLossBase.forward`."""
        chosen_log_ratios, rejected_log_ratios = self.compute_log_ratios(
            policy_chosen_log_probs,
            policy_rejected_log_probs,
            reference_chosen_log_probs,
            reference_rejected_log_probs,
        )

        margin = chosen_log_ratios - rejected_log_ratios
        # Target margin from Azar et al. (2023): the optimum sits at 1/(2β),
        # not at infinity. Larger β -> smaller target -> policy stays closer to
        # the reference.
        target_margin = 1.0 / (2.0 * self.beta)
        per_example_loss = (margin - target_margin) ** 2
        loss = per_example_loss.mean()

        chosen_rewards, rejected_rewards, reward_margin, accuracy = (
            self._reward_statistics(chosen_log_ratios, rejected_log_ratios)
        )
        metrics = {
            # Variant-specific: the finite margin target and the realised margin.
            "ipo_target_margin": target_margin,
            "ipo_margin_mean": margin.detach().mean().item(),
        }
        return DPOLossOutput(
            loss=loss,
            chosen_rewards=chosen_rewards,
            rejected_rewards=rejected_rewards,
            reward_margin=reward_margin,
            accuracy=accuracy,
            metrics=metrics,
        )


class CDPOLoss(DPOLossBase):
    """Conservative DPO — DPO with preference-label smoothing.

    Human annotations are noisy: a fraction ``ε = label_smoothing`` of the
    "chosen vs rejected" labels are assumed to be flipped. Modelling the label
    as a Bernoulli mixture yields::

        L_cDPO = -(1-ε)·log σ( β·logit) - ε·log σ(-β·logit)

    where ``logit = log_ratio_w - log_ratio_l``. The second term is the loss the
    model *would* incur if this pair were actually a reversed preference; it
    softly discourages the policy from becoming infinitely confident on any
    single pair. With ``ε = 0`` this reduces exactly to :class:`DPOLoss`.
    """

    def forward(
        self,
        policy_chosen_log_probs: torch.Tensor,
        policy_rejected_log_probs: torch.Tensor,
        reference_chosen_log_probs: torch.Tensor | None = None,
        reference_rejected_log_probs: torch.Tensor | None = None,
    ) -> DPOLossOutput:
        """See :meth:`DPOLossBase.forward`."""
        chosen_log_ratios, rejected_log_ratios = self.compute_log_ratios(
            policy_chosen_log_probs,
            policy_rejected_log_probs,
            reference_chosen_log_probs,
            reference_rejected_log_probs,
        )

        epsilon = self.config.label_smoothing
        preference_logits = chosen_log_ratios - rejected_log_ratios
        scaled_logits = (self.beta * preference_logits).clamp(
            min=-MAX_LOGIT_MAGNITUDE, max=MAX_LOGIT_MAGNITUDE
        )

        # Soft target: with probability (1-ε) trust the annotation, with
        # probability ε assume it was flipped. ``logsigmoid`` keeps both terms
        # numerically safe for large |scaled_logits|.
        per_example_loss = (
            -(1.0 - epsilon) * F.logsigmoid(scaled_logits)
            - epsilon * F.logsigmoid(-scaled_logits)
        )
        loss = per_example_loss.mean()

        chosen_rewards, rejected_rewards, reward_margin, accuracy = (
            self._reward_statistics(chosen_log_ratios, rejected_log_ratios)
        )
        metrics = {
            # Variant-specific: echo the smoothing actually applied.
            "cdpo_label_smoothing": float(epsilon),
            "cdpo_preference_logit_mean": preference_logits.detach().mean().item(),
        }
        return DPOLossOutput(
            loss=loss,
            chosen_rewards=chosen_rewards,
            rejected_rewards=rejected_rewards,
            reward_margin=reward_margin,
            accuracy=accuracy,
            metrics=metrics,
        )


class SLiCLoss(DPOLossBase):
    """Sequence Likelihood Calibration with a hinge ranking loss.

    SLiC does **not** use a reference model (this is intentional — it calibrates
    the policy's own likelihoods). It combines a margin hinge that wants the
    chosen response to out-score the rejected one by at least ``β`` with an SFT
    term that keeps the chosen response likely::

        hinge = max(0, β - (log π_θ(y_w) - log π_θ(y_l)))
        sft   = -mean(log π_θ(y_w))
        L_SLiC = mean(hinge) + sft_weight · sft

    Here ``β`` plays the role of the hinge margin δ rather than a KL temperature.
    """

    def forward(
        self,
        policy_chosen_log_probs: torch.Tensor,
        policy_rejected_log_probs: torch.Tensor,
        reference_chosen_log_probs: torch.Tensor | None = None,
        reference_rejected_log_probs: torch.Tensor | None = None,
    ) -> DPOLossOutput:
        """See :meth:`DPOLossBase.forward`. Reference log-probs are ignored."""
        # SLiC operates purely on policy likelihoods; the reference arguments are
        # accepted for interface compatibility but deliberately unused.
        likelihood_margin = policy_chosen_log_probs - policy_rejected_log_probs

        # Hinge: no loss once the margin exceeds δ = β; otherwise linear penalty.
        hinge_loss = F.relu(self.beta - likelihood_margin)
        # SFT term keeps the chosen response from losing absolute probability
        # mass (calibration), weighted by ``sft_weight``.
        sft_loss = -policy_chosen_log_probs.mean()
        loss = hinge_loss.mean() + self.config.sft_weight * sft_loss

        # For reporting we expose β·log π_θ as a pseudo-reward so the dashboards
        # match the other variants; there is no reference subtraction.
        chosen_rewards = (self.beta * policy_chosen_log_probs).detach()
        rejected_rewards = (self.beta * policy_rejected_log_probs).detach()
        reward_margin = (chosen_rewards - rejected_rewards).mean()
        accuracy = compute_accuracy(
            policy_chosen_log_probs.detach(),
            policy_rejected_log_probs.detach(),
        )
        metrics = {
            # Variant-specific diagnostics.
            "slic_hinge_loss_mean": hinge_loss.detach().mean().item(),
            "slic_sft_loss": sft_loss.detach().item(),
        }
        return DPOLossOutput(
            loss=loss,
            chosen_rewards=chosen_rewards,
            rejected_rewards=rejected_rewards,
            reward_margin=reward_margin,
            accuracy=accuracy,
            metrics=metrics,
        )


class RPOLoss(DPOLossBase):
    """Robust Preference Optimization — DPO plus an SFT anchor on ``y_w``.

    Plain DPO only constrains the *difference* of log-ratios, so the optimiser
    can lower ``log π_θ(y_w)`` as long as it lowers ``log π_θ(y_l)`` faster —
    "likelihood collapse". RPO adds a per-example SFT term that explicitly keeps
    the chosen response likely::

        L_RPO = -log σ( β·(log_ratio_w - log_ratio_l) ) + sft_weight·(-log π_θ(y_w))

    The SFT anchor prevents collapse and was shown empirically to improve
    downstream task performance (Liu et al., 2024).
    """

    def forward(
        self,
        policy_chosen_log_probs: torch.Tensor,
        policy_rejected_log_probs: torch.Tensor,
        reference_chosen_log_probs: torch.Tensor | None = None,
        reference_rejected_log_probs: torch.Tensor | None = None,
    ) -> DPOLossOutput:
        """See :meth:`DPOLossBase.forward`."""
        chosen_log_ratios, rejected_log_ratios = self.compute_log_ratios(
            policy_chosen_log_probs,
            policy_rejected_log_probs,
            reference_chosen_log_probs,
            reference_rejected_log_probs,
        )

        preference_logits = chosen_log_ratios - rejected_log_ratios
        scaled_logits = (self.beta * preference_logits).clamp(
            min=-MAX_LOGIT_MAGNITUDE, max=MAX_LOGIT_MAGNITUDE
        )
        dpo_loss = -F.logsigmoid(scaled_logits)  # per example

        # SFT anchor: negative log-likelihood of the chosen response. Because
        # log-probs are <= 0, this term is >= 0 and grows as y_w becomes less
        # likely, directly counteracting likelihood collapse.
        sft_loss = -policy_chosen_log_probs  # per example
        per_example_loss = dpo_loss + self.config.sft_weight * sft_loss
        loss = per_example_loss.mean()

        chosen_rewards, rejected_rewards, reward_margin, accuracy = (
            self._reward_statistics(chosen_log_ratios, rejected_log_ratios)
        )
        metrics = {
            # Variant-specific diagnostics.
            "rpo_sft_weight": float(self.config.sft_weight),
            "rpo_sft_loss_mean": sft_loss.detach().mean().item(),
        }
        return DPOLossOutput(
            loss=loss,
            chosen_rewards=chosen_rewards,
            rejected_rewards=rejected_rewards,
            reward_margin=reward_margin,
            accuracy=accuracy,
            metrics=metrics,
        )


# Lowercase alias matching the spelling used in the paper/spec ("cDPO").
cDPOLoss = CDPOLoss

# Registry mapping ``config.loss_type`` to its implementing class.
_LOSS_REGISTRY: dict[str, type[DPOLossBase]] = {
    "dpo": DPOLoss,
    "ipo": IPOLoss,
    "cdpo": CDPOLoss,
    "slic": SLiCLoss,
    "rpo": RPOLoss,
}


def create_dpo_loss(config: DPOConfig) -> DPOLossBase:
    """Instantiate the loss class selected by ``config.loss_type``.

    Args:
        config: A validated :class:`~dpo.config.DPOConfig`.

    Returns:
        The matching :class:`DPOLossBase` subclass instance.

    Raises:
        ValueError: If ``config.loss_type`` is not registered (should be
            unreachable given :class:`DPOConfig` validation).
    """
    try:
        loss_cls = _LOSS_REGISTRY[config.loss_type]
    except KeyError as exc:  # pragma: no cover - guarded by config validation
        raise ValueError(
            f"No loss registered for loss_type={config.loss_type!r}. "
            f"Known types: {tuple(_LOSS_REGISTRY)}."
        ) from exc
    return loss_cls(config)
