# tests/conftest.py
"""Shared pytest fixtures for the DPO test suite.

The models here are deliberately tiny and built from scratch with
``nn.TransformerDecoderLayer`` so the tests never touch the network or load any
pretrained weights. Every fixture seeds ``torch`` with ``SEED`` for
reproducibility.
"""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn

from dpo.config import DPOConfig
from dpo.loss import DPOLoss
from dpo.utils import build_preference_batch

# Reproducibility seed used by every fixture (and referenced from tests).
SEED = 42

# Tiny-model architecture constants (kept well below any real LM so tests run
# in milliseconds on CPU).
VOCAB_SIZE = 100
HIDDEN_DIM = 64
NUM_HEADS = 2
NUM_LAYERS = 2
FEEDFORWARD_DIM = 128
MAX_POSITIONS = 512  # upper bound on sequence length the model can embed

# Synthetic preference-batch shape.
BATCH_SIZE = 4
SEQ_LEN = 12


class TinyCausalLM(nn.Module):
    """A minimal decoder-only language model for tests.

    Built from ``nn.TransformerDecoderLayer`` blocks. Each layer is fed the
    embeddings as both the target and the (causally masked) memory, so the model
    behaves like a small autoregressive LM without any cross-attention to an
    external encoder. It exists only to produce differentiable logits — it is
    never trained to convergence.

    Args:
        vocab_size: Size of the token vocabulary.
        d_model: Hidden dimension.
        nhead: Number of attention heads.
        num_layers: Number of decoder layers.
        dim_feedforward: Feedforward width inside each layer.
        max_positions: Maximum supported sequence length.
    """

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        d_model: int = HIDDEN_DIM,
        nhead: int = NUM_HEADS,
        num_layers: int = NUM_LAYERS,
        dim_feedforward: int = FEEDFORWARD_DIM,
        max_positions: int = MAX_POSITIONS,
    ) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_positions, d_model)
        self.layers = nn.ModuleList(
            [
                nn.TransformerDecoderLayer(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    batch_first=True,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Map token ids to vocabulary logits.

        Args:
            input_ids: ``(batch, seq_len)`` token ids.
            attention_mask: Optional ``(batch, seq_len)`` mask (1=real, 0=pad).

        Returns:
            Logits of shape ``(batch, seq_len, vocab_size)``.
        """
        batch_size, seq_len = input_ids.shape
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        hidden = self.token_embedding(input_ids) + self.position_embedding(
            positions
        )

        # Causal mask: position i may attend only to positions <= i. We use a
        # boolean mask (True == "not allowed to attend") so its dtype matches the
        # boolean key-padding mask below — mixing bool and float masks is
        # deprecated in PyTorch.
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, dtype=torch.bool, device=input_ids.device),
            diagonal=1,
        )
        # Key-padding mask: True marks padded keys to be ignored. Our test
        # batches always keep position 0 real, so no attention row is fully
        # masked (which would otherwise produce NaNs).
        key_padding_mask = None
        if attention_mask is not None:
            key_padding_mask = attention_mask == 0

        memory = hidden
        for layer in self.layers:
            hidden = layer(
                hidden,
                memory,
                tgt_mask=causal_mask,
                memory_mask=causal_mask,
                tgt_key_padding_mask=key_padding_mask,
                memory_key_padding_mask=key_padding_mask,
            )
        hidden = self.final_norm(hidden)
        return self.lm_head(hidden)


@pytest.fixture
def dpo_config() -> DPOConfig:
    """A standard DPO config with ``beta=0.1`` and ``loss_type='dpo'``."""
    torch.manual_seed(SEED)
    return DPOConfig(beta=0.1, loss_type="dpo")


@pytest.fixture
def tiny_policy() -> TinyCausalLM:
    """A freshly initialised tiny transformer (the trainable policy)."""
    torch.manual_seed(SEED)
    return TinyCausalLM()


@pytest.fixture
def tiny_reference(tiny_policy: TinyCausalLM) -> TinyCausalLM:
    """A frozen copy of ``tiny_policy`` (the reference model)."""
    torch.manual_seed(SEED)
    reference = copy.deepcopy(tiny_policy)
    reference.eval()
    for param in reference.parameters():
        param.requires_grad_(False)
    return reference


@pytest.fixture
def preference_batch() -> dict[str, torch.Tensor]:
    """A synthetic concatenated preference batch of 4 examples.

    Each example has sequence length 12 with varying amounts of right padding.
    Position 0 is always a real token so no attention row is ever fully masked.
    Returns the layout produced by :func:`dpo.utils.build_preference_batch`.
    """
    torch.manual_seed(SEED)

    # Token ids in [1, VOCAB_SIZE) so id 0 can act as a pad id if desired.
    chosen_input_ids = torch.randint(1, VOCAB_SIZE, (BATCH_SIZE, SEQ_LEN))
    rejected_input_ids = torch.randint(1, VOCAB_SIZE, (BATCH_SIZE, SEQ_LEN))

    # Per-example real lengths (all >= 6, so plenty of real tokens remain).
    chosen_lengths = torch.tensor([12, 10, 8, 6])
    rejected_lengths = torch.tensor([11, 9, 7, 6])

    def _mask_from_lengths(lengths: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(SEQ_LEN).unsqueeze(0)  # (1, seq_len)
        return (positions < lengths.unsqueeze(1)).long()  # (batch, seq_len)

    chosen_attention_mask = _mask_from_lengths(chosen_lengths)
    rejected_attention_mask = _mask_from_lengths(rejected_lengths)

    # Labels are aligned with input_ids for this synthetic setup.
    chosen_labels = chosen_input_ids.clone()
    rejected_labels = rejected_input_ids.clone()

    return build_preference_batch(
        chosen_input_ids,
        chosen_attention_mask,
        chosen_labels,
        rejected_input_ids,
        rejected_attention_mask,
        rejected_labels,
    )


@pytest.fixture
def dpo_loss_fn(dpo_config: DPOConfig) -> DPOLoss:
    """A :class:`DPOLoss` instance built from :func:`dpo_config`."""
    return DPOLoss(dpo_config)
