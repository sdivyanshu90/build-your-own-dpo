# Build Your Own DPO

A from-scratch, dependency-light, **numerically stable** implementation of
**Direct Preference Optimization (DPO)** and its main variants (IPO, cDPO, SLiC,
RPO). DPO aligns a language model with human preferences *without* a reward
model, *without* PPO, and *without* a critic: starting from the RLHF objective,
one can show the optimal policy has a closed form, which lets the reward be
rewritten as a log-ratio between the policy and a frozen reference. Substituting
that into the Bradley-Terry preference likelihood collapses the whole pipeline
into a single supervised classification loss over `(prompt, chosen, rejected)`
triples — stable to train and trivial to implement. The full derivation lives in
[`docs/theory.md`](docs/theory.md).

```
dpo/        core library (config, utils, loss, trainer)
tests/      pytest suite (unit, numerical, integration) — 100% line coverage
docs/       theory.md, api_reference.md, runnable examples
```

## Installation

```bash
pip install -e .            # core: torch, numpy
pip install -e ".[dev]"     # + pytest, pytest-cov, hypothesis
pip install -e ".[hf]"      # + transformers, datasets (for the HF example)
```

Requires Python ≥ 3.10 and PyTorch ≥ 2.1.

## Quick Start

The loss works directly on log-probabilities — no model required:

```python
import torch
from dpo.config import DPOConfig
from dpo.loss import DPOLoss

# Per-sequence log-probs: log π(y | x) for the chosen and rejected responses,
# under the trainable policy and the frozen reference. Shape: (batch,).
policy_chosen   = torch.tensor([-2.0, -3.0, -1.5, -4.0])
policy_rejected = torch.tensor([-2.5, -2.0, -3.0, -3.5])
ref_chosen      = torch.tensor([-2.2, -2.8, -1.7, -3.9])
ref_rejected    = torch.tensor([-2.4, -2.1, -2.9, -3.6])

loss_fn = DPOLoss(DPOConfig(beta=0.1, loss_type="dpo"))
out = loss_fn.forward(policy_chosen, policy_rejected, ref_chosen, ref_rejected)

print(f"loss     = {out.loss.item():.4f}")
print(f"accuracy = {out.accuracy.item():.2f}")   # fraction ranked correctly
print(f"margin   = {out.reward_margin.item():+.4f}")
out.loss.backward()  # differentiable w.r.t. the policy log-probs
```

See [`docs/examples/basic_dpo.py`](docs/examples/basic_dpo.py) for a version that
starts from raw logits, and
[`docs/examples/hf_integration.py`](docs/examples/hf_integration.py) for a
HuggingFace causal-LM trainer.

## Loss Types

`h = log(π_θ(y_w|x)/π_ref(y_w|x)) − log(π_θ(y_l|x)/π_ref(y_l|x))` is the
log-ratio gap.

| Name | Class | Key formula (per pair) | When to use |
|------|-------|------------------------|-------------|
| **DPO** | `DPOLoss` | `−log σ(β·h)` | The default. General preference alignment with a reference model. |
| **IPO** | `IPOLoss` | `(h − 1/(2β))²` | Separable/clean data where DPO over-fits by driving the margin to ∞. |
| **cDPO** | `CDPOLoss` | `−(1−ε)·log σ(β·h) − ε·log σ(−β·h)` | Noisy human labels; set `ε = label_smoothing`. |
| **SLiC** | `SLiCLoss` | `max(0, β − (logπ_w − logπ_l)) + λ·(−logπ_w)` | Reference-free, margin/hinge calibration. |
| **RPO** | `RPOLoss` | `−log σ(β·h) + λ·(−logπ_w)` | Prevent likelihood collapse; improves downstream tasks. |

Build any of them from a config with the factory:

```python
from dpo.loss import create_dpo_loss
loss_fn = create_dpo_loss(DPOConfig(loss_type="rpo", sft_weight=0.2))
```

## Hyperparameter Guide

- **`beta` (KL temperature, default `0.1`).** Controls how far the policy may
  move from the reference. **Smaller** (`0.01`–`0.05`) → more aggressive,
  larger deviations, risk of over-fitting; **larger** (`0.5`–`1.0`) → conservative,
  stays near the reference. Recommended range **`0.01`–`1.0`**; `0.1` is the
  paper default and a good first choice. For IPO, `β` also sets the target
  margin `1/(2β)`; for SLiC it is reused as the hinge margin `δ`.
- **`label_smoothing` (cDPO only, default `0.0`).** The assumed fraction of
  flipped/mislabelled pairs `ε`, in `[0, 0.5]`. Use your estimated annotation
  error rate — e.g. **`0.1`–`0.2`** for crowd-sourced labels. `0.0` recovers
  standard DPO.
- **`sft_weight` (RPO/SLiC only, default `0.0`).** Weight `λ` of the SFT anchor
  on the chosen response, in `[0, 1]`. Recommended **`0.1`–`0.3`** for RPO:
  enough to prevent likelihood collapse without drowning the preference signal.

Two more flags mitigate length bias (see theory §1.7):
`length_normalization=True` averages log-probs over tokens, and
`token_level_kl=True` scores at the token level.

## Running Tests

```bash
pytest                                   # uses pyproject's coverage settings
pytest --cov=dpo --cov-report=term-missing
pytest tests/test_loss.py -k stability   # a focused subset
```

The suite (63 tests) covers mathematical correctness against hand-computed
references, numerical stability under extreme inputs, shape contracts,
end-to-end training behaviour, and full config validation — at 100% line
coverage of the `dpo` package.

## References

- **DPO** — Rafailov et al. (2023), *Direct Preference Optimization: Your
  Language Model is Secretly a Reward Model.* arXiv:2305.18290.
- **IPO** — Azar et al. (2023), *A General Theoretical Paradigm to Understand
  Learning from Human Preferences.* arXiv:2310.12036.
- **SLiC** — Zhao, Mitchell et al. (2023), *SLiC-HF: Sequence Likelihood
  Calibration with Human Feedback.* arXiv:2305.10425.
- **RPO** — Liu et al. (2024), *Robust Preference Optimization* (SFT-anchored
  DPO).

## License

MIT.
