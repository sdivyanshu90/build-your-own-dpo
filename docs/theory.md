# The Theory of Direct Preference Optimization (DPO)

> A self-contained derivation of DPO and its variants, from the RLHF objective
> to a numerically stable loss you can implement in a dozen lines of PyTorch.

This document assumes familiarity with standard maximum-likelihood language
model training and basic probability, but nothing about RLHF. Every equation is
derived; nothing is taken on faith.

**Notation.** Throughout, `x` is a prompt, `y` a response, `y_w` the
human-preferred ("winning") response and `y_l` the rejected ("losing") one.
`π_θ` is the trainable policy with parameters `θ`, `π_ref` is a frozen reference
policy, `σ(z) = 1/(1+e^{-z})` is the logistic sigmoid, and `β > 0` is a
temperature. `D` denotes a dataset of triples `(x, y_w, y_l)`.

---

## 1.1 Background: RLHF and Its Limitations

### The three-stage RLHF pipeline

Reinforcement Learning from Human Feedback (RLHF) aligns a pretrained language
model with human preferences in three stages.

**Stage 1 — Supervised fine-tuning (SFT).** Start from a pretrained base model
and fine-tune it on high-quality demonstrations `(x, y)` with the ordinary
cross-entropy (next-token) objective. The result, `π_SFT`, can follow
instructions but is not yet optimized for *preference*. This model usually
doubles as the reference policy `π_ref`.

**Stage 2 — Reward model training.** Collect comparisons: for a prompt `x`, show
annotators two responses and record which they prefer. Train a scalar reward
model `r_φ(x, y)` so that it assigns a higher score to the preferred response.
The standard objective is the Bradley-Terry negative log-likelihood (derived in
§1.2):

```
L(φ) = -E_{(x, y_w, y_l)~D} [ log σ( r_φ(x, y_w) - r_φ(x, y_l) ) ]
```

**Stage 3 — RL fine-tuning (PPO).** Optimize the policy to maximize the learned
reward while staying close to the reference, using Proximal Policy Optimization
(PPO):

```
max_{π_θ}  E_{x~D, y~π_θ(·|x)} [ r_φ(x, y) ]  -  β · KL[ π_θ(·|x) || π_ref(·|x) ]
```

The KL term is a leash: without it the policy would chase the reward off the
manifold of fluent text and exploit whatever quirks the reward model has.

### Why this is painful

1. **PPO is unstable.** It is an on-policy actor-critic method with a clipped
   surrogate objective. It needs careful tuning of the learning rate, clip
   range, GAE parameters, value-function coefficient and KL controller; small
   changes can cause divergence or collapse.

2. **Reward over-optimization ("reward hacking").** The reward model `r_φ` is a
   *learned, imperfect proxy* for true human preference. As the policy is
   optimized against it, the policy drifts into regions where `r_φ` is
   inaccurate, and Goodhart's law bites: the proxy reward keeps climbing while
   true quality stalls or drops.

3. **KL sensitivity.** `β` trades reward against fidelity. Too small and the
   policy collapses to a few reward-hacking modes; too large and it barely moves
   from `π_ref`. The sweet spot is dataset- and reward-model-specific.

4. **Four models in memory.** PPO simultaneously holds the **policy** (trained),
   a **reference** (frozen, for the KL term), the **reward model** (frozen), and
   a **critic / value network** (trained). That is enormous memory and compute
   overhead, and a substantial engineering surface.

### A concrete reward-hacking example

Suppose the comparison data was collected from annotators who — all else equal —
slightly preferred longer, more thorough answers. The reward model learns a weak
but real correlation: *more tokens → higher reward*. During PPO the policy
discovers it can raise its reward simply by padding: restating the question,
adding caveats, enumerating "in summary" paragraphs. Measured reward climbs
steadily; meanwhile the answers become bloated and *less* useful to a real
reader. The policy has optimized the proxy (length-biased `r_φ`) instead of the
target (helpfulness). This is the canonical length-bias failure of RLHF.

DPO's promise: get the same preference alignment **without** an explicit reward
model, **without** PPO, and **without** a critic — using a single, stable,
supervised-style loss.

---

## 1.2 The Bradley-Terry Preference Model

### From a latent reward to a preference probability

Assume there exists a "true" but unobservable reward function `r*(x, y)` scoring
how good response `y` is for prompt `x`. The **Bradley-Terry** model says the
probability that a human prefers `y_w` over `y_l` depends only on the *difference*
of their rewards, passed through a sigmoid:

```
P(y_w ≻ y_l | x) = σ( r*(x, y_w) - r*(x, y_l) )                       (BT)
```

This is exactly logistic regression on the reward gap. If `r*(x, y_w)` exceeds
`r*(x, y_l)` by a lot, the probability approaches 1; if they are equal, it is
exactly 1/2 (a coin flip, as it should be for two equally good answers); the
model is also symmetric, `P(y_w ≻ y_l) = 1 - P(y_l ≻ y_w)`.

A short derivation of why the sigmoid is the *right* link: model each response's
"utility" as its reward plus i.i.d. Gumbel noise, `u(y) = r*(x, y) + ε`. The
human prefers whichever utility is larger. The difference of two independent
Gumbel variables is logistic-distributed, so
`P(u(y_w) > u(y_l)) = σ(r*(x, y_w) - r*(x, y_l))`. The sigmoid is not an
arbitrary squashing function — it falls out of a noisy-utility choice model.

### What "latent" means

`r*` is **latent**: it is a theoretical construct that explains the observed
preferences, but we never see a number labelled "reward" in the data. We only
ever observe *binary comparisons* — which of two responses a human picked.
Crucially, `r*` is **unidentifiable up to a prompt-dependent shift**: adding any
function `c(x)` to every response's reward leaves equation (BT) unchanged,
because `(r*(x, y_w)+c(x)) - (r*(x, y_l)+c(x)) = r*(x, y_w) - r*(x, y_l)`. This
"reward is only defined up to a per-prompt constant" fact is the linchpin that
makes DPO work (§1.3).

### The reward-model training objective

To fit a parametric reward `r_φ` to the comparison data, maximize the likelihood
of the observed preferences under (BT). With the convention that the labelled
winner is always `y_w`, the negative log-likelihood is a **binary cross-entropy**
over preference pairs:

```
L(φ) = -E_{(x, y_w, y_l)~D} [ log σ( r_φ(x, y_w) - r_φ(x, y_l) ) ]    (RM)
```

Each term pushes the reward gap `r_φ(x, y_w) - r_φ(x, y_l)` to be positive and
large. This is precisely the loss used in Stage 2 of RLHF — and, as we will see,
DPO is what you get when you substitute a clever expression for `r_φ` into this
very objective.

---

## 1.3 The DPO Reparameterization

DPO's central trick is to recognize that the **optimal policy of the RLHF
objective has a closed form**, and that closed form lets us write the reward in
terms of the policy. Substituting that into (RM) eliminates the reward model
entirely.

### Step 0 — The KL-regularized reward objective

```
max_{π_θ}  E_{x~D}  E_{y~π_θ(·|x)} [ r(x, y) ]  -  β · KL[ π_θ(·|x) || π_ref(·|x) ]   (1)
```

Term by term:

- `π_θ(·|x)` — the trainable policy's distribution over responses to `x`.
- `π_ref(·|x)` — the frozen reference (usually the SFT model).
- `r(x, y)` — a reward function (for the derivation, treat it as given).
- `β` — the KL temperature: how dearly we pay for moving away from `π_ref`.
- `D` — the distribution of prompts.

### Step 1 — Solve for the optimal policy

Fix a prompt `x` and write `KL[π || π_ref] = E_{y~π}[ log(π(y|x)/π_ref(y|x)) ]`.
The per-prompt objective is

```
J(π) = E_{y~π} [ r(x, y) - β log(π(y|x)/π_ref(y|x)) ].
```

Divide by `β` and flip the sign to minimize:

```
min_{π}  E_{y~π} [ log(π(y|x)/π_ref(y|x)) - (1/β) r(x, y) ]
       = min_{π}  E_{y~π} [ log( π(y|x) / ( π_ref(y|x) e^{r(x,y)/β} ) ) ].
```

Define a normalized distribution

```
π*(y|x) = (1/Z(x)) · π_ref(y|x) · exp( r(x, y) / β ),                  (2)
   where   Z(x) = Σ_y π_ref(y|x) · exp( r(x, y) / β )                  (3)
```

is the **partition function** that makes `π*` sum to 1. Then the objective is
exactly a KL divergence to `π*`:

```
E_{y~π} [ log( π(y|x) / (Z(x) π*(y|x)) ) ] = KL[ π(·|x) || π*(·|x) ] - log Z(x).
```

Since `log Z(x)` does not depend on `π`, minimizing the left side is the same as
minimizing `KL[π || π*]`, which is minimized (and equals 0) **iff `π = π*`**.
Therefore the optimal policy is exactly equation (2):

```
π*(y|x) = (1/Z(x)) · π_ref(y|x) · exp( r(x, y) / β ).                  (Eq. 4, Rafailov et al. 2023)
```

Intuition: the optimal policy *reweights* the reference by an exponential tilt
toward high-reward responses, with `β` controlling how aggressive the tilt is.

### Step 2 — Invert: write the reward in terms of the policy

Take logs of (2) and solve for `r`:

```
log π*(y|x) = log π_ref(y|x) + r(x, y)/β - log Z(x)
⇒  r(x, y) = β · log( π*(y|x) / π_ref(y|x) )  +  β · log Z(x).         (Eq. 5, Rafailov et al. 2023)
```

This says: **any** reward function can be represented by **some** policy via this
relation. The reward is the (β-scaled) log-ratio of the optimal policy to the
reference, plus a `y`-independent offset `β log Z(x)`.

### Step 3 — The partition function cancels

Now plug (Eq. 5) into the Bradley-Terry reward gap. The `β log Z(x)` terms — note
they depend only on `x`, **not on `y`** — cancel:

```
r(x, y_w) - r(x, y_l)
  = β log( π*(y_w|x)/π_ref(y_w|x) ) + β log Z(x)
  - β log( π*(y_l|x)/π_ref(y_l|x) ) - β log Z(x)
  = β log( π_θ(y_w|x)/π_ref(y_w|x) ) - β log( π_θ(y_l|x)/π_ref(y_l|x) ).
```

(We rename `π* → π_θ`: we will *parameterize* the policy and learn it.) This is
why `Z(x)` — the intractable sum over all possible responses — never has to be
computed. It was the single biggest obstacle, and the structure of the
preference model (a *difference* of rewards at the same prompt) annihilates it.
This is exactly the unidentifiability-up-to-`c(x)` observation from §1.2, now
working in our favor.

### Step 4 — The DPO loss

Substitute the cancelled reward gap into the Bradley-Terry NLL (RM). The reward
model `r_φ` is gone; in its place is the policy itself:

```
L_DPO(π_θ; π_ref)
  = -E_{(x,y_w,y_l)~D} [ log σ( β log(π_θ(y_w|x)/π_ref(y_w|x))
                              - β log(π_θ(y_l|x)/π_ref(y_l|x)) ) ].    (Eq. 7, Rafailov et al. 2023)
```

### In plain English

DPO trains the policy so that, **relative to the reference**, the preferred
response becomes more likely and the rejected response becomes less likely — and
it does so with a single supervised classification loss. There is no reward
model, no PPO, no critic, no sampling from the policy during training. You need
only four numbers per example: the log-probabilities of `y_w` and `y_l` under
the policy and under the reference.

---

## 1.4 The Log-Ratio as an Implicit Reward

Equation (5) tells us how to read DPO's behaviour. Define the **implicit reward**

```
r̂_θ(x, y) = β · log( π_θ(y|x) / π_ref(y|x) ).                         (implicit reward)
```

DPO is *literally* fitting a Bradley-Terry reward model whose reward is this
log-ratio. Two consequences:

- **No separate reward model.** The "reward" is a deterministic function of the
  policy you are already training. You never train, store, or query a second
  network.
- **No distribution shift.** In classic RLHF the reward model is trained on data
  from `π_SFT` but then queried on samples from an ever-changing `π_θ`; it is
  evaluated off-distribution and its errors compound (this is what reward hacking
  exploits). In DPO the "reward" *is* the policy, so it is always exactly
  on-distribution. There is no proxy to over-optimize.

### The role of β

`β` is the same KL temperature from (1), and it controls how far the policy may
roam from the reference.

- **Small `β` (→ 0):** the KL leash is loose. The exponential tilt
  `exp(r/β)` in (2) becomes extreme, so `π*` concentrates almost all its mass on
  the single highest-reward response — the policy can deviate arbitrarily far
  from `π_ref`. In the loss, the implicit reward gap is divided by a tiny number,
  so even small log-ratio differences produce huge logits: training becomes
  aggressive and prone to overfitting the preference labels.
- **Large `β` (→ ∞):** the KL leash is tight. The tilt `exp(r/β) → 1`, so
  `π* → π_ref`: the policy barely moves regardless of the rewards. In the loss,
  the logits are scaled toward 0, `σ(·) → 1/2`, gradients shrink, and the policy
  stays conservative.

A tiny numerical illustration. Suppose for one pair the policy log-ratios are
`log(π_θ/π_ref) = +0.5` for `y_w` and `-0.5` for `y_l`, so the log-ratio gap is
`1.0`. The DPO logit is `β · 1.0`:

| β        | logit = β·gap | σ(logit) | per-example loss = -log σ |
|----------|---------------|----------|---------------------------|
| 0.01     | 0.01          | 0.5025   | 0.688                     |
| 0.1      | 0.10          | 0.5250   | 0.644                     |
| 1.0      | 1.00          | 0.7311   | 0.313                     |
| 10.0     | 10.0          | 0.99995  | 0.00005                   |

At `β = 0.01` the same policy gap barely registers as a preference (loss near
`log 2 ≈ 0.693`), so the optimizer pushes hard to widen it; at `β = 10` the gap
is already "more than enough" and the loss is essentially 0, so the policy is
left near the reference. The paper default `β = 0.1` sits deliberately at the
conservative end.

---

## 1.5 Numerical Stability Analysis

### Why naive `log σ(x)` is unstable

The per-example loss is `-log σ(z)` where `z = β·(log-ratio gap)`. Implemented
naively as `torch.log(torch.sigmoid(z))`, this breaks at both extremes:

- **Very negative `z`:** `σ(z) → 0`, so `log σ(z) → log(0) = -∞`. In float32 the
  sigmoid *underflows to exactly 0.0* once `z ≲ -89`, and `log(0.0)` returns
  `-inf`; the subsequent backward pass produces `nan` gradients that silently
  poison every parameter.
- **Very positive `z`:** `σ(z) → 1`, and `log(1) = 0` is fine in value, but all
  precision in `1 - σ(z)` is lost — the function flattens to 0 and the gradient,
  which should be the small positive `1 - σ(z)`, rounds to exactly 0. Learning
  stalls even though the example is not yet perfectly classified.

### The log-sum-exp / softplus identity

Rewrite `log σ` exactly:

```
log σ(x) = log( 1 / (1 + e^{-x}) )
         = -log( 1 + e^{-x} )
         = -softplus(-x),                                            (logsigmoid identity)
```

where `softplus(u) = log(1 + e^u)`. The win is that `softplus` has a stable
implementation via the identity `softplus(u) = max(u, 0) + log(1 + e^{-|u|})`:
the `e^{-|u|}` term is always in `(0, 1]`, so it never overflows, and the `max(u,
0)` carries the large-magnitude part exactly. Consequently:

- For very negative `x` (large positive `-x`): `softplus(-x) ≈ -x`, so
  `log σ(x) ≈ x` — a large finite negative number, never `-inf`.
- For very positive `x`: `softplus(-x) ≈ e^{-x} ≈ 0`, so `log σ(x) ≈ 0` while
  retaining the correct exponentially small gradient.

PyTorch's `F.logsigmoid(x)` is exactly this stable kernel, computed in one pass
without ever materializing `σ(x)`. **This is why every loss in this project uses
`F.logsigmoid` and never `torch.log(torch.sigmoid(...))`.** As a belt-and-braces
guard we additionally clamp the argument to `[-500, 500]` before passing it in,
so that even an adversarial batch cannot turn a logged `.item()` into an `inf`.

### Sum, not mean, over sequence positions

A sequence's probability is the product of its per-token probabilities, so its
log-probability is the **sum** of per-token log-probabilities:

```
log π(y|x) = Σ_{i=1}^{|y|} log π(t_i | x, t_{<i}).
```

If we instead *averaged* (divided by length), we would be computing a per-token
geometric mean. That distorts the loss for variable-length sequences: every
additional real token can only *lower* the summed log-probability (probabilities
are ≤ 1), which is the correct, honest penalty for committing to a longer
response. Averaging cancels that penalty and makes a long sequence look as
"cheap" as a short one — directly inducing the length bias of §1.7. We therefore
**sum by default**, and expose averaging only as the explicit, opt-in
`average_log_prob` / `length_normalization` knob for when length-debiasing is
genuinely wanted. (Padding positions are masked to contribute exactly 0 before
summing, so they never leak into the score.)

---

## 1.6 Variants and Extensions

Each variant keeps DPO's reward-model-free structure but changes the per-pair
objective. Below, `h = log(π_θ(y_w|x)/π_ref(y_w|x)) - log(π_θ(y_l|x)/π_ref(y_l|x))`
is the **log-ratio gap** (the implicit-reward gap divided by `β`).

### IPO — Identity Preference Optimization (Azar et al., 2023)

**(a) Problem.** DPO's `-log σ(βh)` is monotonically decreasing in `h`: it is
only ever *fully* minimized as `h → +∞`. With cleanly separable preference data
(the common case), the optimizer therefore drives `h` toward infinity, ignoring
`β` and pushing the policy to an over-confident, degenerate solution that can
forget the reference entirely.

**(b) Objective.** IPO regresses the log-ratio gap onto a *finite* target
`1/(2β)` with a squared error:

```
L_IPO = E[ ( h - 1/(2β) )² ].
```

Because the loss rises again once `h` overshoots the target, there is no longer
any incentive to send `h → ∞`; the degenerate equilibrium is removed and `β`
regains real control over how far the policy moves.

**(c) When to use.** When your preference data is (nearly) deterministic /
separable, when you observe DPO over-fitting or the reference being forgotten, or
when you want `β` to behave as a predictable margin control.

### SLiC — Sequence Likelihood Calibration (Zhao & Mitchell et al., 2023)

**(a) Problem.** DPO ties everything to the reference and the sigmoid link; SLiC
takes a simpler, reference-free, max-margin view and calibrates the model's own
likelihoods.

**(b) Objective.** A hinge ranking loss on the policy likelihoods plus an SFT
regularizer on the winner:

```
L_SLiC = max( 0, δ - ( log π_θ(y_w|x) - log π_θ(y_l|x) ) )  +  λ · ( -log π_θ(y_w|x) ),
```

where `δ` is the desired margin (we reuse `β` for it in code) and `λ` the SFT
weight. Once `y_w` out-scores `y_l` by at least `δ`, the hinge contributes
nothing — unlike DPO it does not keep pushing the gap wider. **SLiC uses no
reference model**, by design: the SFT term, not a KL leash, anchors the policy.

**(c) When to use.** When you want to avoid maintaining a reference model
entirely, prefer a margin/hinge formulation, or are calibrating an existing model
on its own outputs.

### cDPO — Conservative DPO (label-smoothed DPO)

**(a) Problem.** Human labels are noisy; a fraction of "chosen vs rejected" pairs
are simply mislabelled. Standard DPO trusts every label completely and will
become arbitrarily confident even on a wrong one.

**(b) Objective.** Treat each label as correct with probability `1-ε` and flipped
with probability `ε = label_smoothing`:

```
L_cDPO = -(1-ε) · log σ( βh )  -  ε · log σ( -βh ).
```

This is the cross-entropy against a *soft* target. The second term is the loss
the pair would incur if the preference were actually reversed; it caps how
confident the policy can become on any single pair. With `ε = 0` this is exactly
DPO.

**(c) When to use.** Whenever annotation quality is a concern — crowd-sourced
labels, known annotator disagreement, or distilled/AI feedback with estimable
error rate `ε`.

### RPO — Robust Preference Optimization (Liu et al., 2024)

**(a) Problem.** DPO constrains only the *difference* of log-ratios. The
optimizer is free to lower `log π_θ(y_w)` as long as it lowers `log π_θ(y_l)`
faster — so the absolute likelihood of *good* responses can collapse (see §1.7).

**(b) Objective.** Add a per-example SFT anchor on the winning response:

```
L_RPO = -log σ( βh )  +  λ · ( -log π_θ(y_w|x) ).
```

The SFT term explicitly rewards keeping `y_w` likely, counteracting collapse.

**(c) When to use.** When you observe the chosen response's likelihood falling
during DPO training, or want a single knob (`λ = sft_weight`, recommended
`0.1`–`0.3`) that empirically improves downstream task performance.

---

## 1.7 Failure Modes and Mitigations

### Likelihood collapse

**Symptom.** As training proceeds, `log π_θ(y_w|x)` — the probability of the
*good* response — *decreases*, sometimes dramatically, even though accuracy on
the preference task looks fine.

**Why it happens.** DPO only cares about the gap `log π_θ(y_w) - log π_θ(y_l)`
(relative to the reference). The cheapest way to widen that gap is often to crush
`log π_θ(y_l)` toward `-∞`; because nothing pins the absolute level, the
optimizer drags `log π_θ(y_w)` down with it (the model becomes generally less
confident about *everything* in that region). The gap stays positive, the loss
goes down, yet the policy is now assigning low probability to the very responses
we want it to produce.

**Mitigation.** Add an SFT auxiliary loss `-log π_θ(y_w|x)` on the winner. This
is exactly **RPO** (and the SFT term in **SLiC**). It anchors the absolute
likelihood of good responses so the gap is widened by raising `y_w` rather than
only by sinking `y_l`. In this library: `loss_type="rpo"` with a modest
`sft_weight`.

### Reference model drift / mismatch

**Symptom.** Training is unstable or the KL penalty seems to "fight" the data;
the policy is penalized for moving toward responses that the data says are good.

**Why it happens.** The KL term measures distance to `π_ref`, and DPO's
derivation assumes the preference data is consistent with `π_ref` as the starting
point. If the preference pairs were generated by (or annotated relative to) a
*different* model than `π_ref`, the implicit reward `β log(π_θ/π_ref)` is anchored
to the wrong baseline and the regularization is misaligned.

**Mitigation.** **Always use, as the reference, the same model that generated the
preference data** (typically the SFT checkpoint the comparisons were drawn from).
When that is impossible, an SFT pass on the preferred responses to bring `π_ref`
onto the data distribution before DPO helps. (For ablation/debugging this library
also supports `reference_free=True`, which drops the reference term entirely —
useful for isolating effects, not for production alignment.)

### Length bias

**Symptom.** The policy learns to prefer systematically longer (or shorter)
responses regardless of content quality.

**Why it happens.** Sequence log-probability is a *sum* over tokens, so longer
sequences accumulate more (negative) log-probability mass. If `y_w` and `y_l`
differ markedly in length, the gap `log π_θ(y_w) - log π_θ(y_l)` is partly a
length artifact, not a quality signal — and the model can lower the loss by
exploiting length rather than content.

**Mitigation.** Length-normalize: divide each sequence log-probability by its
(unpadded) token count so the score is a per-token average, or apply token-level
weighting. In this library: `length_normalization=True` (or the related
`token_level_kl=True`), which routes through `get_sequence_log_probs(...,
average_log_prob=True)`. Use it deliberately — recall from §1.5 that summing is
the "honest" default; normalize only when you specifically want to remove the
length signal.

---

## References

- Rafailov, R., Sharma, A., Mitchell, E., Ermon, S., Manning, C. D., & Finn, C.
  (2023). *Direct Preference Optimization: Your Language Model is Secretly a
  Reward Model.* arXiv:2305.18290.
- Azar, M. G., Guo, Z. D., Piot, B., Munos, R., Rowland, M., Valko, M., &
  Calandriello, D. (2023). *A General Theoretical Paradigm to Understand Learning
  from Human Preferences* (IPO). arXiv:2310.12036.
- Zhao, Y., Joshi, R., Liu, T., Khalman, M., Saleh, M., & Liu, P. J. (2023).
  *SLiC-HF: Sequence Likelihood Calibration with Human Feedback.*
  arXiv:2305.10425.
- Liu, T., et al. (2024). *Statistical Rejection Sampling / Robust Preference
  Optimization (RPO): adding an SFT anchor to DPO.*
- Bradley, R. A., & Terry, M. E. (1952). *Rank Analysis of Incomplete Block
  Designs: I. The Method of Paired Comparisons.* Biometrika, 39(3/4), 324–345.
- Christiano, P., Leike, J., Brown, T. B., Martic, M., Legg, S., & Amodei, D.
  (2017). *Deep Reinforcement Learning from Human Preferences.* arXiv:1706.03741.
