# RWKV-AnchorOPD: Outcome-Anchored, Sign-Preserving Privileged On-Policy Distillation for Long-Horizon Verifiable Tasks

> **Language**: [中文](./README.md) | **English**  
> **Published**: 2026-12-28  
> **Research Focus**: **RWKV Architecture** (Post-training for long-horizon verifiable tasks)  
> **Web Version**: [中文网页版](https://w1c2j3.github.io/rwkv-anchor-opd-notes/) | [English Web Version](https://w1c2j3.github.io/rwkv-anchor-opd-notes/en.html)  
> **Open-Source Operator**: [Alic-Li/rwkv_lightning_cuda#101](https://github.com/Alic-Li/rwkv_lightning_cuda/pull/101) (Merged to `main`)  
> **Research Scope**: This work is conducted specifically for the **RWKV linear-state recurrent architecture** on long-horizon verifiable post-training tasks. This note introduces the core problem diagnosis, mathematical invariants, and merged open-source training operator of `RWKV-AnchorOPD`; systematic validation and engineering iteration remain ongoing.

---

## 0. Executive Summary

Post-training models on multi-step reasoning and long-horizon verifiable tasks (such as complex code modification, multi-turn environment interaction, and iterative self-correction) confronts a fundamental tension:

1. **Outcome-only sparse signals are too coarse**: A trajectory spanning dozens of steps and thousands of tokens receives only a single scalar terminal verdict. Broadcasting one flat scalar across every token fails to distinguish pivotal turning points from routine scaffolding, resulting in low signal-to-noise gradients.
2. **Naïve on-policy teacher distillation is systematically biased**: A natural intuition is to score student-generated trajectories token-by-token using a stronger teacher model (On-Policy Distillation, OPD). However, when the teacher is **blind**—lacking access to the post-hoc verification outcome or reference solution—its probabilities largely reflect its own stylistic priors rather than correctness. Injecting raw blind teacher scores directly into training objectives causes directional drift and can even penalize valid student exploration on passing trajectories while reinforcing fluent mistakes on failing ones.

To resolve both failure modes simultaneously, we introduce **`RWKV-AnchorOPD`** (*Outcome-Anchored, Zero-Mean, Sign-Preserving Privileged On-Policy Distillation*), built around **three strict mathematical invariants**:

- **Privileged Differential Debiasing (Privileged PMI)**: Contrast a teacher's log-probability conditioned on post-hoc privileged outcome context $z$ against the same teacher's blind log-probability without $z$. Taking the difference cancels the teacher's unconditioned stylistic prior and isolates pure task-relevant information gain.
- **Outcome Anchoring & Strict Sign Preservation**: Teacher feedback is never permitted to override a verified terminal outcome. Instead, it acts strictly as a bounded positive multiplicative modulator on top of the outer outcome anchor—**passing trajectories never receive negative local updates, and failing trajectories never receive positive local updates**.
- **Within-Trajectory Role-Wise Zero-Mean Conservation**: Standardization is performed strictly inside each individual trajectory and separately per semantic token role, while structural/formatting tokens remain strictly neutral (modulation factor fixed at $1$). This guarantees that total trajectory-level gradient mass is conserved and purely redistributed toward high-leverage decision tokens.

The core C++ training operator and diagnostic telemetry of `RWKV-AnchorOPD` are already open-sourced and merged into [Alic-Li/rwkv_lightning_cuda#101](https://github.com/Alic-Li/rwkv_lightning_cuda/pull/101).

---

## 1. Motivation: Why Does Blind On-Policy Distillation Backfire on Long-Horizon Tasks?

Suppose a student model generates a multi-step trajectory $\tau = (x_1, x_2, \dots, x_T)$ and an external verifier produces a trajectory-level outcome anchor $A^{\text{out}} \in \mathbb{R}$ (positive for success, negative for failure). Our goal is to assign per-token training weights $w_t$ across $t = 1, \dots, T$.

### 1.1 Structural Comparison of Credit Assignment Schemes

| Scheme | Credit Granularity | Immune to Teacher Style Bias | Preserves Outcome Sign | Conserves Trajectory Mass | Core Failure Mode |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Coarse Outcome-Only** ($w_t \equiv A^{\text{out}}$) | Coarse (flat across trajectory) | Inherently immune | Strictly preserved | Inherently conserved | Pivotal decisions and routine boilerplate receive identical credit; noisy gradients on long horizons |
| **Blind On-Policy Distillation** (raw $\log P_T(x_t \mid h_t)$) | Fine (per-token) | **Fragile** | **Easily violated** | **Not conserved** | Blind teacher overrides valid exploration with stylistic priors; triggers local sign flips and drift |
| **`RWKV-AnchorOPD`** (Anchored Sign-Preserving Privileged PMI) | **Fine (per-token)** | **Canceled via differencing** | **Strictly preserved** | **Zero-mean conserved** | Requires verifiable tasks where post-hoc privileged context $z$ can be formed |

### 1.2 Decomposing the Blind-Teacher Mismatch

Why can a strictly stronger teacher hurt performance when used blindly on-policy? Two coupled effects dominate:

1. **Stylistic Priors Overwhelm Correctness Signals**: Even when a student discovers a completely valid, verified solution path, differing phrasing, reasoning cadence, or step ordering causes a blind teacher to assign low $\log P_T(x_t \mid h_t)$. Treating low blind probability as a penalty trains the student to abandon working exploration strategies in favor of surface mimicry.
2. **Sign Flips Corrupt the Verifiable Anchor**: Under additive, non-sign-preserving formulations (e.g., $w_t = A^{\text{out}} + \lambda \cdot s_t$), a sharp negative teacher signal on a verified passing trajectory ($A^{\text{out}} > 0$) can flip $w_t < 0$, actively punishing valid steps; symmetrically, fluent but wrong continuations on a failing trajectory ($A^{\text{out}} < 0$) can flip $w_t > 0$. Once the verifiable outcome anchor is broken, task performance degrades rapidly.

---

## 2. Core Design: The Three Mathematical Invariants of `RWKV-AnchorOPD`

`RWKV-AnchorOPD` cleanly decouples *where credit should focus* from *which direction the trajectory should move*:

```mermaid
flowchart LR
    H["Student prefix h_t and generated token x_t"] --> P["Privileged teacher\nlog P_T(x_t | h_t, z)"]
    H --> B["Blind teacher\nlog P_T(x_t | h_t)"]
    Z["Post-hoc privileged context z"] --> P
    P --> PMI["1. Privileged PMI Debiasing\nPMI_t = log P_priv - log P_blind"]
    B --> PMI
    PMI --> ZN["2. Within-Trajectory Role-Wise Zero-Mean\n(Structural tokens forced neutral)"]
    ZN --> MOD["3. Bounded Sign-Preserving Modulation\nm_t = clip(1 ± λ · z̄_t, α_min, α_max)"]
    OUT["Verified Outcome Anchor A_out"] --> MUL["Final Per-Token Weight\nw_t = m_t · A_out"]
    MOD --> MUL
```

### 2.1 Invariant 1 — Privileged Differential Debiasing (Privileged PMI)

Given the same teacher $T$, the student's prefix $h_t$, and post-hoc privileged context $z$ (available only after verification), we discard absolute teacher log-probabilities and compute the pointwise mutual information shift induced by revealing $z$:

$$\text{PMI}_t = \log P_T(x_t \mid h_t, z) - \log P_T(x_t \mid h_t)$$

From a Bayesian and information-theoretic perspective, this difference carries two foundational properties:

1. **Bayesian Equivalence — Implicit Process Potential Shaping (What is the student learning?)**  
   By Bayes' rule, $P_T(x_t, z \mid h_t) = P_T(x_t \mid h_t, z)\,P_T(z \mid h_t) = P_T(z \mid h_t, x_t)\,P_T(x_t \mid h_t)$, which immediately yields the exact identity:

   $$\text{PMI}_t = \log \frac{P_T(x_t \mid h_t, z)}{P_T(x_t \mid h_t)} \;\equiv\; \log \frac{P_T(z \mid h_t, x_t)}{P_T(z \mid h_t)} = \Phi_T(h_{t+1}) - \Phi_T(h_t)$$

   where $\Phi_T(h_t) = \log P_T(z \mid h_t)$ is the teacher's posterior log-likelihood of reaching the verified target $z$ from prefix $h_t$. Although the left-hand side is computed cheaply with two forward passes of the teacher, it is mathematically identical to measuring **how much the student's own generated action $x_t$ moves the trajectory closer to vs. further from the verified outcome $z$**. The teacher acts purely as a **zero-shot implicit process value function**, while the trajectory $(h_t, x_t) \sim \pi_\theta$, the verified outcome anchor $A^{\text{out}}$, and the parameter update $\nabla_\theta \log \pi_\theta(x_t \mid h_t)$ all operate strictly on **the student's own on-policy distribution**.

2. **Why Intentionally Drop the Blind Imitation Term in Cross-Architecture Distillation?**  
   Decomposing a general privileged distillation signal gives:

   $$\log \frac{P_T(x_t \mid h_t, z)}{\pi_\theta(x_t \mid h_t)} = \underbrace{\log \frac{P_T(x_t \mid h_t)}{\pi_\theta(x_t \mid h_t)}}_{\text{Blind imitation discrepancy}} + \underbrace{\log \frac{P_T(x_t \mid h_t, z)}{P_T(x_t \mid h_t)}}_{\text{Privileged information gain }(\text{PMI}_t)}$$

   In self-distillation, the first term vanishes identically; however, **precisely in cross-architecture settings (such as an RWKV student paired with a stronger external teacher), the blind imitation term conflates tokenization granularity, calibration gaps, and stylistic priors—making it the primary source of blind-teacher mismatch**. `RWKV-AnchorOPD` deliberately projects out the first term and retains only $\text{PMI}_t$:
   - **Routine prose and boilerplate**: Knowing $z$ barely changes teacher probability, so $\text{PMI}_t \approx 0$—unconditioned stylistic priors cancel out;
   - **Pivotal correct insights or actions**: Knowing $z$ raises confidence in $x_t$, yielding $\text{PMI}_t > 0$;
   - **Off-track or erroneous decisions**: Knowing $z$ lowers confidence in $x_t$, yielding $\text{PMI}_t < 0$.

To keep extreme outlier tokens from dominating trajectory variance, raw values are symmetrically bounded:

$$\hat{p}_t = \operatorname{clip}\!\big(\text{PMI}_t,\ -c_{\text{pmi}},\ +c_{\text{pmi}}\big)$$

### 2.2 Invariant 2 — Within-Trajectory Role-Wise Zero-Mean Conservation

Standardizing across a whole batch allows long trajectories and varying task difficulties to distort each other and introduces nonzero global drift when PMI is skewed. `RWKV-AnchorOPD` therefore enforces two strict scoping rules:

1. **Strictly Within Each Complete Trajectory**: Even when long trajectories are segmented for training, segments sharing the same `episode_id` are re-aggregated into one full episode before computing normalization statistics.
2. **Role-Wise Normalization with Mandatory Structural Neutrality**:
   - Formatting delimiters, protocol wrappers, and non-semantic positions are tagged as **neutral (`token_class = 0`)** and locked to $m_t \equiv 1$, ensuring teacher variance never leaks into syntax scaffolding.
   - For semantic classes ($c > 0$, such as reasoning, core actions, and final output), each valid class $S_c$ within a trajectory is standardized using a variance floor $\tilde{\sigma}_c = \max(\sigma_c, \sigma_{\min})$ (falling back to the trajectory's pooled semantic tokens if $|S_c|$ is below a minimum token threshold), clipped to $[-z_{\text{clip}}, +z_{\text{clip}}]$, and **re-centered after clipping**:

$$\tilde{z}_t = \operatorname{clip}\!\left(\frac{\hat{p}_t - \mu_c}{\tilde{\sigma}_c},\ -z_{\text{clip}},\ +z_{\text{clip}}\right), \qquad \bar{z}_t = \tilde{z}_t - \frac{1}{|S_c|}\sum_{j \in S_c} \tilde{z}_j$$

Post-clip re-centering guarantees exact zero mean even under heavily skewed PMI distributions that saturate $\pm z_{\text{clip}}$:

$$\sum_{t \in S_c} \bar{z}_t = 0$$

### 2.3 Invariant 3 — Outcome-Anchored Sign-Preserving Modulation

Finally, the zero-mean normalized signal $\bar{z}_t$ modulates the verified outer outcome anchor $A^{\text{out}}$ multiplicatively, with symmetric sign inversion for failing trajectories ($0 < \alpha_{\min} \le 1 \le \alpha_{\max}$, $\lambda \ge 0$):

$$m_t = \begin{cases}
\operatorname{clip}\!\big(1 + \lambda \bar{z}_t,\ \alpha_{\min},\ \alpha_{\max}\big), & A^{\text{out}} > 0 \\[6pt]
\operatorname{clip}\!\big(1 - \lambda \bar{z}_t,\ \alpha_{\min},\ \alpha_{\max}\big), & A^{\text{out}} < 0 \\[6pt]
1, & \text{neutral token or } A^{\text{out}} = 0
\end{cases}$$

$$w_t = m_t \cdot A^{\text{out}}$$

| Terminal Outcome | Token Privileged PMI | Factor $m_t$ | Effective Optimization Semantics |
| :--- | :--- | :---: | :--- |
| **Passing** ($A^{\text{out}} > 0$) | High PMI ($\bar{z}_t > 0$, decisive correct step) | $(1, \alpha_{\max}]$ | **Amplifies positive weighting** on pivotal correct decisions |
| **Passing** ($A^{\text{out}} > 0$) | Low PMI ($\bar{z}_t < 0$, detour or redundancy) | $[\alpha_{\min}, 1)$ | **Down-weights** without ever penalizing a passing trajectory |
| **Failing** ($A^{\text{out}} < 0$) | Low PMI ($\bar{z}_t < 0$, root-cause mistake) | $(1, \alpha_{\max}]$ | **Concentrates suppression** on error-inducing decisions |
| **Failing** ($A^{\text{out}} < 0$) | High PMI ($\bar{z}_t > 0$, locally reasonable step) | $[\alpha_{\min}, 1)$ | **Spares reasonable steps** without ever positively reinforcing a failure |

This yields four hard mathematical guarantees:

1. **Zero Sign Violations**: Since $\alpha_{\min} > 0$, $\operatorname{sign}(w_t) \equiv \operatorname{sign}(A^{\text{out}})$ holds unconditionally at every token.
2. **Exact Mass Conservation (Unclamped Regime)**: Because $\sum \bar{z}_t = 0$, total trajectory weight equals the unmodulated baseline while focusing gradient signal on decisive tokens.
3. **Exact Identity Reduction**: At $\lambda = 0$, $m_t \equiv 1$ and $w_t$ collapses bit-for-bit to the unmodulated outer anchor.
4. **Bounded Robustness**: Double clipping ($\pm c_{\text{pmi}}$, $\pm z_{\text{clip}}$, and $[\alpha_{\min}, \alpha_{\max}]$) prevents outlier teacher log-probabilities from causing gradient spikes.

---

## 3. Why These Invariants Matter Especially for Linear-State Recurrent Architectures (RWKV)

Unlike architectures that retain an explicit token-by-token KV cache across the entire prompt, linear-state recurrent models such as RWKV propagate long-range context through a fixed-size recurrent hidden state. This amplifies two sensitivities during long-horizon post-training:

- **Non-zero drift accumulates through recurrent state dynamics**: Gradients from late tokens flow continuously backward through the recurrent state into earlier context. Any systematic nonzero shift or stylistic bias from a blind teacher compounds across long sequences and destabilizes memory dynamics.
- **Formatting and boundary corruption is costlier**: Multi-step trajectories rely heavily on clean structural transitions and stopping discipline. Injecting noisy teacher scores onto structural delimiters easily induces format instability.

By constraining external teacher knowledge strictly to **debiased, role-isolated, zero-mean, sign-preserving credit redistribution**, `RWKV-AnchorOPD` delivers dense token-level guidance while protecting recurrent state stability.

---

## 4. Open-Source Training Operator (`rwkv_lightning_cuda` PR #101)

To let the community inspect and test these invariants directly, the core backend-agnostic C++ implementation has been merged upstream into [Alic-Li/rwkv_lightning_cuda](https://github.com/Alic-Li/rwkv_lightning_cuda) ([PR #101](https://github.com/Alic-Li/rwkv_lightning_cuda/pull/101), passing cross-platform Linux/Windows CUDA CI):

- **Core Header**: `include/rwkv/bf16_training/anchor_opd.hpp`
- **Unified Coverage**: Integrated into both the online training server (`POST /v1/train`, `/health`) and offline dataset trainers.
- **Public Interface Overview** (see [PR #101](https://github.com/Alic-Li/rwkv_lightning_cuda/pull/101) documentation):
  - **Inputs**: Optional token-aligned `teacher_pmi` (or paired `teacher_priv_logprobs` + `teacher_blind_logprobs`, allowing `null` for neutral slots), optional `token_classes` (`0` / `null` forced neutral; positive integers for semantic classes), and optional `episode_id` for cross-segment full-episode aggregation.
  - **Built-in Telemetry**: Returns live diagnostics including `active_tokens`, `neutral_tokens`, `max_zero_mean_residual`, `sign_violations`, `mean_factor`, `clamp_low_fraction`, `clamp_high_fraction`, and `pass_minus_fail_pmi`.
  - **Automated Verification**: `test/training/anchor_opd_test.cpp` and accompanying HTTP end-to-end tests assert `sign_violations == 0`, machine-precision zero-mean conservation (`max_zero_mean_residual < 1e-12`), strict neutrality of masked slots, multi-segment episode grouping, and exact identity reduction at $\lambda = 0$ under adversarial skewed inputs.

### Mechanism Verification Status (as of 2026-12-28)

In our current mechanism checks and controlled diagnostics:

- **Mathematical invariants hold unconditionally**: Zero sign violations across adversarial stress tests and live pipelines, post-clip zero-mean residuals at floating-point machine precision ($< 10^{-12}$), and exact $\lambda = 0$ parity;
- **Debiased signal exhibits clean directional separation**: Relative to blind teacher distillation, privileged differential PMI markedly lowers step-to-step gradient noise and maintains positive passing-vs-failing PMI separation in paired diagnostics;
- **Operator stability**: Verified across multi-platform CI and sustained multi-step workloads.

---

## 5. Ongoing Iteration

Focused specifically on strengthening **RWKV** on long-horizon verifiable tasks, our ongoing iteration targets the following areas:

- [ ] **Comprehensive Public Benchmark Validation**: Continuously refining and verifying task completion, aggregate score, and long-horizon execution stability under transparent protocols;
- [ ] **General Capability Retention**: Ensuring targeted post-training preserves RWKV's foundational language, coding, and long-context capabilities;
- [ ] **Controlled System Ablations**: Completing matched comparisons of Outcome-Only Baseline vs. Blind Distillation vs. `RWKV-AnchorOPD` and sensitivity boundary studies;
- [ ] **Recurrent State Dynamics**: Deepening the study of how token-level credit redistribution interacts with RWKV's linear recurrent memory dynamics over long horizons.

---

## Citation

If you find the `RWKV-AnchorOPD` design note or open-source C++ operator helpful in your research, please cite:

```bibtex
@misc{rwkv_anchor_opd_2026,
  title  = {RWKV-AnchorOPD: Outcome-Anchored, Sign-Preserving Privileged On-Policy Distillation for Long-Horizon Verifiable Tasks},
  author = {w1c2j3},
  year   = {2026},
  month  = dec,
  url    = {https://github.com/w1c2j3/rwkv-anchor-opd-notes}
}
```

## Links

- Open-source C++ operator (merged to `main`): [Alic-Li/rwkv_lightning_cuda#101](https://github.com/Alic-Li/rwkv_lightning_cuda/pull/101)
- Blog repository: [w1c2j3/rwkv-anchor-opd-notes](https://github.com/w1c2j3/rwkv-anchor-opd-notes)
