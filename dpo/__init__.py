# dpo/__init__.py
"""Build Your Own DPO — a from-scratch Direct Preference Optimization toolkit.

Public API:
    Configuration:
        * :class:`~dpo.config.DPOConfig`
    Losses:
        * :class:`~dpo.loss.DPOLossBase` (abstract base)
        * :class:`~dpo.loss.DPOLoss`, :class:`~dpo.loss.IPOLoss`,
          :class:`~dpo.loss.CDPOLoss` (alias ``cDPOLoss``),
          :class:`~dpo.loss.SLiCLoss`, :class:`~dpo.loss.RPOLoss`
        * :class:`~dpo.loss.DPOLossOutput`, :func:`~dpo.loss.create_dpo_loss`
    Utilities:
        * :func:`~dpo.utils.get_sequence_log_probs`,
          :func:`~dpo.utils.build_preference_batch`,
          :func:`~dpo.utils.split_preference_outputs`,
          :func:`~dpo.utils.compute_accuracy`
    Training:
        * :class:`~dpo.trainer.DPOTrainer`
"""

from __future__ import annotations

from dpo.config import DPOConfig
from dpo.loss import (
    CDPOLoss,
    DPOLoss,
    DPOLossBase,
    DPOLossOutput,
    IPOLoss,
    RPOLoss,
    SLiCLoss,
    cDPOLoss,
    create_dpo_loss,
)
from dpo.trainer import DPOTrainer
from dpo.utils import (
    build_preference_batch,
    compute_accuracy,
    get_sequence_log_probs,
    split_preference_outputs,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # config
    "DPOConfig",
    # losses
    "DPOLossBase",
    "DPOLoss",
    "IPOLoss",
    "CDPOLoss",
    "cDPOLoss",
    "SLiCLoss",
    "RPOLoss",
    "DPOLossOutput",
    "create_dpo_loss",
    # utils
    "get_sequence_log_probs",
    "build_preference_batch",
    "split_preference_outputs",
    "compute_accuracy",
    # trainer
    "DPOTrainer",
]
