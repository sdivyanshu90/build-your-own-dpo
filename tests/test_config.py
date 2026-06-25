# tests/test_config.py
"""Validation tests for :class:`dpo.config.DPOConfig`."""

from __future__ import annotations

import pytest

from dpo.config import DPOConfig


def test_defaults_are_valid() -> None:
    """The default configuration constructs without error."""
    config = DPOConfig()
    assert config.beta == 0.1
    assert config.loss_type == "dpo"


def test_int_beta_is_coerced_to_float() -> None:
    """An integer beta is normalised to float for downstream math."""
    config = DPOConfig(beta=1)
    assert isinstance(config.beta, float)
    assert config.beta == 1.0


@pytest.mark.parametrize("bad_beta", ["0.1", None, [0.1]])
def test_beta_wrong_type_raises(bad_beta: object) -> None:
    """A non-numeric beta raises TypeError."""
    with pytest.raises(TypeError):
        DPOConfig(beta=bad_beta)  # type: ignore[arg-type]


def test_beta_bool_raises() -> None:
    """A boolean beta is rejected even though bool is an int subclass."""
    with pytest.raises(TypeError):
        DPOConfig(beta=True)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_beta", [0.0, -1.0, float("inf"), float("nan")])
def test_beta_out_of_range_raises(bad_beta: float) -> None:
    """A non-finite or non-positive beta raises ValueError."""
    with pytest.raises(ValueError):
        DPOConfig(beta=bad_beta)


def test_unknown_loss_type_raises() -> None:
    """An unsupported loss_type raises ValueError."""
    with pytest.raises(ValueError):
        DPOConfig(loss_type="banana")  # type: ignore[arg-type]


def test_label_smoothing_wrong_type_raises() -> None:
    """A non-numeric label_smoothing raises TypeError."""
    with pytest.raises(TypeError):
        DPOConfig(loss_type="cdpo", label_smoothing="big")  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_value", [-0.1, 0.6, 1.0])
def test_label_smoothing_out_of_range_raises(bad_value: float) -> None:
    """label_smoothing outside [0, 0.5] raises ValueError."""
    with pytest.raises(ValueError):
        DPOConfig(loss_type="cdpo", label_smoothing=bad_value)


def test_sft_weight_wrong_type_raises() -> None:
    """A non-numeric sft_weight raises TypeError."""
    with pytest.raises(TypeError):
        DPOConfig(loss_type="rpo", sft_weight="lots")  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_value", [-0.1, 1.5])
def test_sft_weight_out_of_range_raises(bad_value: float) -> None:
    """sft_weight outside [0, 1] raises ValueError."""
    with pytest.raises(ValueError):
        DPOConfig(loss_type="rpo", sft_weight=bad_value)


@pytest.mark.parametrize(
    "field", ["reference_free", "length_normalization", "token_level_kl"]
)
def test_boolean_fields_wrong_type_raise(field: str) -> None:
    """The boolean flags must be genuine booleans."""
    with pytest.raises(TypeError):
        DPOConfig(**{field: "yes"})  # type: ignore[arg-type]


def test_label_smoothing_requires_cdpo() -> None:
    """A non-zero label_smoothing is rejected for non-cDPO losses."""
    with pytest.raises(ValueError):
        DPOConfig(loss_type="dpo", label_smoothing=0.2)


def test_sft_weight_requires_rpo_or_slic() -> None:
    """A non-zero sft_weight is rejected for non-RPO/SLiC losses."""
    with pytest.raises(ValueError):
        DPOConfig(loss_type="dpo", sft_weight=0.2)


def test_sft_weight_allowed_for_slic() -> None:
    """SLiC accepts a non-zero sft_weight."""
    config = DPOConfig(loss_type="slic", sft_weight=0.3)
    assert config.sft_weight == 0.3
