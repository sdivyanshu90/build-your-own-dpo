# API Reference

Auto-generated-style reference for the public surface of the `dpo` package. All
tensors follow PyTorch conventions; "batch" refers to the number of preference
pairs.

---

## `dpo.config`

### `class DPOConfig`

Dataclass holding every DPO hyperparameter. Validated eagerly in
`__post_init__`.

| Field | Type | Default | Meaning |
|-------|------|---------|---------|
| `beta` | `float` | `0.1` | KL temperature `β`, in `(0, ∞)`. Smaller → larger deviation from the reference. |
| `loss_type` | `Literal["dpo","ipo","cdpo","slic","rpo"]` | `"dpo"` | Which variant to build. |
| `label_smoothing` | `float` | `0.0` | cDPO label noise `ε`, in `[0, 0.5]`. Only valid for `loss_type="cdpo"`. |
| `reference_free` | `bool` | `False` | Drop the reference term (assume a uniform reference). |
| `sft_weight` | `float` | `0.0` | Auxiliary SFT weight `λ`, in `[0, 1]`. Only valid for `"rpo"`/`"slic"`. |
| `length_normalization` | `bool` | `False` | Divide sequence log-probs by token count (length debiasing). |
| `token_level_kl` | `bool` | `False` | Use per-token (averaged) scores; like `length_normalization`, enables averaging. |

**Raises:** `TypeError` for wrong field types; `ValueError` for out-of-range
values, an unknown `loss_type`, or a field a variant cannot consume (e.g.
`label_smoothing > 0` with `loss_type="dpo"`).

---

## `dpo.utils`

### `get_sequence_log_probs(logits, labels, attention_mask, average_log_prob=False) -> Tensor`

Reduce `(batch, seq_len, vocab)` logits to per-sequence log-probabilities of
shape `(batch,)`. Uses `F.log_softmax` + `gather`; masks padding to 0; **sums**
per-token log-probs (the log of a product of token probabilities) unless
`average_log_prob=True`, in which case it divides by the unpadded token count.
Asserts `labels.shape == attention_mask.shape`.

### `build_preference_batch(chosen_input_ids, chosen_attention_mask, chosen_labels, rejected_input_ids, rejected_attention_mask, rejected_labels) -> dict[str, Tensor]`

Concatenate chosen (first) and rejected (last) along the batch dimension for a
single forward pass. Returns keys `input_ids`, `attention_mask`, `labels` (each
`(2*batch, seq_len)`) and `chosen_mask` (`(2*batch,)` bool, `True` for chosen).

### `split_preference_outputs(logits, chosen_mask) -> tuple[Tensor, Tensor]`

Inverse of `build_preference_batch`: split a `(2*batch, ...)` tensor into
`(chosen, rejected)` using the boolean `chosen_mask`.

### `compute_accuracy(chosen_log_probs, rejected_log_probs) -> Tensor`

Scalar in `[0, 1]`: the fraction of pairs where the chosen score strictly
exceeds the rejected score. The primary DPO evaluation metric.

---

## `dpo.loss`

### `@dataclass DPOLossOutput`

| Field | Shape | Meaning |
|-------|-------|---------|
| `loss` | scalar | The training loss (reduced over the batch). |
| `chosen_rewards` | `(batch,)` | Implicit reward `β·log(π_θ/π_ref)` for `y_w` (detached). |
| `rejected_rewards` | `(batch,)` | Implicit reward for `y_l` (detached). |
| `reward_margin` | scalar | `mean(chosen_rewards - rejected_rewards)`. |
| `accuracy` | scalar | Fraction of pairs ranked correctly. |
| `metrics` | `dict[str, float]` | Variant-specific diagnostics. |

### `class DPOLossBase(ABC)`

- `__init__(self, config: DPOConfig)`
- `compute_log_ratios(policy_chosen_log_probs, policy_rejected_log_probs, reference_chosen_log_probs, reference_rejected_log_probs) -> tuple[Tensor, Tensor]` — returns `log(π_θ/π_ref)` for chosen and rejected (raw policy log-probs when `reference_free`). Raises `ValueError` if a reference is required but `None`.
- `forward(...) -> DPOLossOutput` — **abstract**.

### Concrete losses

| Class | `loss_type` | Objective (per pair, `h = log-ratio gap`) |
|-------|-------------|--------------------------------------------|
| `DPOLoss` | `"dpo"` | `-log σ(β·h)` |
| `IPOLoss` | `"ipo"` | `(h - 1/(2β))²` |
| `CDPOLoss` (alias `cDPOLoss`) | `"cdpo"` | `-(1-ε)·log σ(β·h) - ε·log σ(-β·h)` |
| `SLiCLoss` | `"slic"` | `max(0, β - (logπ_w - logπ_l)) + λ·(-logπ_w)` (no reference) |
| `RPOLoss` | `"rpo"` | `-log σ(β·h) + λ·(-logπ_w)` |

Each `forward` signature is:

```python
forward(
    policy_chosen_log_probs: Tensor,            # (batch,)
    policy_rejected_log_probs: Tensor,          # (batch,)
    reference_chosen_log_probs: Tensor | None = None,
    reference_rejected_log_probs: Tensor | None = None,
) -> DPOLossOutput
```

### `create_dpo_loss(config: DPOConfig) -> DPOLossBase`

Factory returning the loss class selected by `config.loss_type`.

---

## `dpo.trainer`

### `class DPOTrainer`

- `__init__(self, policy, reference, config, loss_fn)` — freezes the reference
  (eval mode, `requires_grad=False`) when one is supplied.
- `enable_gradient_checkpointing() -> None` — calls the policy's checkpointing
  hooks if present (no-op otherwise).
- `compute_dpo_loss(batch) -> DPOLossOutput` — one forward pass through the
  policy (and, unless reference-free, the reference under `torch.no_grad()`) over
  a concatenated batch; returns the loss output.
- `get_batch_metrics(batch) -> dict[str, float]` — metrics only, no gradients.
- `evaluation_step(batch) -> dict[str, float]` — guaranteed keys: `loss`,
  `reward_margin`, `accuracy`, `chosen_rewards_mean`, `rejected_rewards_mean`,
  plus the variant metrics.

`batch` is the dict produced by `build_preference_batch`.
