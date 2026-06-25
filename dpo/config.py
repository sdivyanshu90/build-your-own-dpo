# dpo/config.py
"""Configuration objects for Direct Preference Optimization (DPO).

This module defines :class:`DPOConfig`, a plain :mod:`dataclasses` dataclass
that captures every hyperparameter required by the DPO loss family. We avoid
third-party validation libraries (e.g. Pydantic) on purpose: the only hard
dependency of this project is PyTorch, so the configuration object must stay
dependency-free.

All validation happens eagerly in :meth:`DPOConfig.__post_init__` so that an
invalid configuration fails loudly at construction time rather than producing a
confusing error deep inside a training loop.

Reference:
    Rafailov et al., 2023, "Direct Preference Optimization: Your Language Model
    is Secretly a Reward Model" (https://arxiv.org/abs/2305.18290).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, get_args

# --------------------------------------------------------------------------- #
# Named constants (the project forbids "magic numbers").                       #
# --------------------------------------------------------------------------- #

# The set of supported loss variants. Kept in sync with the ``loss_type``
# Literal annotation below via ``get_args`` so there is a single source of
# truth.
LossType = Literal["dpo", "ipo", "cdpo", "slic", "rpo"]

# beta must be strictly positive: a value of exactly 0 removes the KL penalty
# and makes the closed-form optimal policy ill-defined (division by beta).
MIN_BETA_EXCLUSIVE = 0.0  # beta lives in the open interval (0, inf)

# Label smoothing is a probability mass that is "flipped" onto the rejected
# response. Smoothing above 0.5 would mean we trust the *rejected* response
# more than the chosen one, which is nonsensical for a preference pair.
LABEL_SMOOTHING_MIN = 0.0  # 0.0 == no smoothing == standard DPO
LABEL_SMOOTHING_MAX = 0.5  # 0.5 == labels carry no preference signal at all

# The auxiliary SFT loss weight. 0.0 disables it; values above 1.0 would let
# the SFT term dominate the preference signal, defeating the purpose of DPO.
SFT_WEIGHT_MIN = 0.0
SFT_WEIGHT_MAX = 1.0

# Variants that genuinely consume ``sft_weight``. SLiC adds an SFT term on the
# chosen response, and RPO adds an SFT regulariser; for every other variant a
# non-zero ``sft_weight`` is silently ignored, so we reject it to avoid
# surprising the user.
SFT_WEIGHT_LOSS_TYPES = ("slic", "rpo")

# Only cDPO interprets ``label_smoothing``. For every other variant a non-zero
# value would be ignored, so we reject it.
LABEL_SMOOTHING_LOSS_TYPES = ("cdpo",)


@dataclass
class DPOConfig:
    """Hyperparameters for the DPO loss family.

    Attributes:
        beta: DPO temperature ``β``. Controls how strongly the policy is
            penalised for deviating from the reference policy. Smaller values
            allow larger deviations; larger values keep the policy close to the
            reference. Must lie in the open interval ``(0, inf)``. The paper
            default is ``0.1`` (Rafailov et al., 2023); typical values fall in
            ``[0.01, 1.0]``.
        loss_type: Which DPO variant to use. One of ``"dpo"``, ``"ipo"``,
            ``"cdpo"``, ``"slic"`` or ``"rpo"``.
        label_smoothing: Conservative-DPO (cDPO) label smoothing. Smooths the
            preference labels to account for noisy human annotations. Must lie
            in ``[0.0, 0.5]``; ``0.0`` recovers standard DPO. Only meaningful
            when ``loss_type == "cdpo"``.
        reference_free: If ``True``, the reference model term is dropped
            entirely (equivalent to assuming a uniform reference policy). Useful
            for debugging and for ablations. The reference log-probabilities may
            then be ``None``.
        sft_weight: Weight of the auxiliary supervised-fine-tuning (SFT) loss on
            the chosen response. Used by ``"rpo"`` and ``"slic"``. Must lie in
            ``[0.0, 1.0]``; recommended range ``0.1``–``0.3`` for RPO.
        length_normalization: If ``True``, sequence log-probabilities are
            divided by the number of (unpadded) tokens before the loss is
            computed. Mitigates the length bias whereby longer sequences
            accumulate more log-probability mass.
        token_level_kl: If ``True``, the implicit KL is computed at the token
            level by averaging per-token log-probabilities rather than summing
            them. Like ``length_normalization`` this turns the sequence score
            into a per-token average; it requires matching tokenisation between
            the policy and the reference.

    Raises:
        TypeError: If any field has the wrong Python type.
        ValueError: If any field is out of range, ``loss_type`` is unknown, or a
            field is set that the chosen ``loss_type`` cannot consume.
    """

    beta: float = 0.1
    loss_type: LossType = "dpo"
    label_smoothing: float = 0.0
    reference_free: bool = False
    sft_weight: float = 0.0
    length_normalization: bool = False
    token_level_kl: bool = False

    def __post_init__(self) -> None:
        """Validate every field eagerly. See class docstring for the contract."""
        self._validate_beta()
        self._validate_loss_type()
        self._validate_label_smoothing()
        self._validate_sft_weight()
        self._validate_booleans()
        self._validate_mutual_exclusion()

    # ------------------------------------------------------------------ #
    # Individual validators. Each raises a descriptive error that states #
    # the violation, the value received, and the expected range/type.    #
    # ------------------------------------------------------------------ #

    def _validate_beta(self) -> None:
        """Ensure ``beta`` is a finite, strictly-positive real number."""
        # ``bool`` is a subclass of ``int`` in Python; we exclude it explicitly
        # because ``DPOConfig(beta=True)`` is almost certainly a mistake.
        if isinstance(self.beta, bool) or not isinstance(self.beta, (int, float)):
            raise TypeError(
                f"beta must be a float, got {type(self.beta).__name__}. "
                "Pass a real number such as 0.1."
            )
        # Normalise integers (e.g. ``beta=1``) to float for downstream math.
        self.beta = float(self.beta)
        if not math.isfinite(self.beta) or self.beta <= MIN_BETA_EXCLUSIVE:
            raise ValueError(
                f"beta must be in (0, inf), got {self.beta}. "
                "A beta of 0 would collapse the KL constraint entirely, and the "
                "closed-form optimal policy divides by beta."
            )

    def _validate_loss_type(self) -> None:
        """Ensure ``loss_type`` is one of the supported variants."""
        valid = get_args(LossType)
        if self.loss_type not in valid:
            raise ValueError(
                f"loss_type must be one of {valid}, got {self.loss_type!r}."
            )

    def _validate_label_smoothing(self) -> None:
        """Ensure ``label_smoothing`` is a float in ``[0, 0.5]``."""
        if isinstance(self.label_smoothing, bool) or not isinstance(
            self.label_smoothing, (int, float)
        ):
            raise TypeError(
                f"label_smoothing must be a float, got "
                f"{type(self.label_smoothing).__name__}."
            )
        self.label_smoothing = float(self.label_smoothing)
        if not LABEL_SMOOTHING_MIN <= self.label_smoothing <= LABEL_SMOOTHING_MAX:
            raise ValueError(
                f"label_smoothing must be in "
                f"[{LABEL_SMOOTHING_MIN}, {LABEL_SMOOTHING_MAX}], got "
                f"{self.label_smoothing}. Values above 0.5 would mean trusting "
                "the rejected response more than the chosen one."
            )

    def _validate_sft_weight(self) -> None:
        """Ensure ``sft_weight`` is a float in ``[0, 1]``."""
        if isinstance(self.sft_weight, bool) or not isinstance(
            self.sft_weight, (int, float)
        ):
            raise TypeError(
                f"sft_weight must be a float, got {type(self.sft_weight).__name__}."
            )
        self.sft_weight = float(self.sft_weight)
        if not SFT_WEIGHT_MIN <= self.sft_weight <= SFT_WEIGHT_MAX:
            raise ValueError(
                f"sft_weight must be in [{SFT_WEIGHT_MIN}, {SFT_WEIGHT_MAX}], got "
                f"{self.sft_weight}. A weight above 1.0 would let the SFT term "
                "overwhelm the preference signal."
            )

    def _validate_booleans(self) -> None:
        """Ensure the boolean flags are genuinely booleans."""
        for name in ("reference_free", "length_normalization", "token_level_kl"):
            value = getattr(self, name)
            if not isinstance(value, bool):
                raise TypeError(
                    f"{name} must be a bool, got {type(value).__name__}."
                )

    def _validate_mutual_exclusion(self) -> None:
        """Reject fields that the chosen ``loss_type`` cannot consume."""
        # label_smoothing only has an effect under cDPO.
        if (
            self.label_smoothing > LABEL_SMOOTHING_MIN
            and self.loss_type not in LABEL_SMOOTHING_LOSS_TYPES
        ):
            raise ValueError(
                f"label_smoothing={self.label_smoothing} is only used by "
                f"loss_type in {LABEL_SMOOTHING_LOSS_TYPES}, but loss_type is "
                f"{self.loss_type!r}. Set label_smoothing=0.0 or use 'cdpo'."
            )
        # sft_weight only has an effect under RPO and SLiC.
        if (
            self.sft_weight > SFT_WEIGHT_MIN
            and self.loss_type not in SFT_WEIGHT_LOSS_TYPES
        ):
            raise ValueError(
                f"sft_weight={self.sft_weight} is only used by loss_type in "
                f"{SFT_WEIGHT_LOSS_TYPES}, but loss_type is {self.loss_type!r}. "
                "Set sft_weight=0.0 or use 'rpo'/'slic'."
            )
