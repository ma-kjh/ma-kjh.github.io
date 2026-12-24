---
layout: research-notes
title: "Reshaping Action Flow: Correcting a Behavior Without Forgetting a Task"
subtitle: "Guided velocity targets and adaptive retain-subspace projection"
note_authors:
  - name: "Jeonghyeon Kim"
    url: "https://ma-kjh.github.io/"
date: 2026-12-24
kind: "Paper Review"
topic: "VLA"
math: true
summary: "A mathematical walkthrough of post-deployment flow-policy editing, exact gradient protection in an eigenbasis, and its edit-versus-retention trade-off on SafeLIBERO."
tags: ["VLA", "Flow Matching", "Behavior Correction", "Gradient Projection", "SafeLIBERO"]
permalink: /notes/vla/reshaping-action-flow/
---

**Paper:** Yu-Jung Lin et al., *Reshaping Action Flow: Behavior Correction for Flow-Matching Vision-Language-Action Policies*, [arXiv v1 (12 December 2026)](https://arxiv.org/abs/2612.19798v1). This review is based on the full paper and its Algorithm 1. I did not locate an author-released implementation as of 24 December 2026; the implementation sketch below is a derivation, not an inspected code release.

## 1. What is being corrected?

A pretrained VLA policy may be competent at placing an object but follow a direct trajectory that collides with a new obstacle. Filtering its actions at runtime can work, but that filter must remain available at deployment. Training on demonstrations of the corrected behavior changes the policy itself, although it may disturb performance on the original tasks.

The paper studies how to learn the correction in the action module while avoiding unnecessary change to the original task competence. Two mechanisms act together: modify **what velocity the policy is trained to predict**, then constrain **which parameter directions can change**.

![Reshaping Action Flow guided velocity target]({{ "/assets/images/research-notes/reshaping-action-flow-guided-target.svg" | relative_url }})

*Figure 1. Original schematic based on §III. The velocity extrapolation is a training target, not guidance repeatedly applied at inference.*

The correction dataset $$\mathcal D_{edit}$$ contains desired successful behavior. The retain dataset $$\mathcal D_{retain}$$ contains the original training data. The method requires the latter to construct a reference subspace; it is not retain-free.

## 2. Guided velocity target

At time $$t$$ in a demonstration, the image observation $$o_t$$, state $$s_t$$, and instruction $$l$$ give a VLM context $$c_t$$. The action chunk $$A\in\mathbb R^{H\times 7}$$ consists of future actions starting at $$t$$. Let $$z\sim\mathcal N(0,I)$$ be noise of the same shape.

The paper uses a **data-time convention**, the reverse of the noise-time convention in the OpenPI code:

$$
A_\tau=(1-\tau)z+\tau A,\qquad v^\star=A-z,\qquad 0\leq\tau\leq1.
$$

Thus $$A_0=z$$ and $$A_1=A$$. The frozen policy predicts

$$
v_0=v_{\theta_0}(A_\tau,\tau,c_t,s_t),
$$

also with shape $$[H,7]$$. Define the correction direction $$r=v^\star-v_0$$. The training target becomes

$$
\boxed{v_{\mathrm{CFG}}=v_0+\eta(v^\star-v_0)}
$$

with $$\eta$$ the guidance strength. The edited policy, initialized from the base weights, minimizes the squared error to this new target:

$$
\mathcal L_{\mathrm{edit}}(\theta)
=\mathbb E_{\xi,t,z,\tau}\left[\|v_\theta-v_{\mathrm{CFG}}\|_2^2\right].
$$

For the same input, $$\eta=0$$ asks the model to reproduce the base prediction; $$\eta=1$$ reproduces ordinary flow-matching behavior cloning; and $$\eta>1$$ extrapolates beyond the demonstrated velocity, away from $$v_0$$. This is not a direct likelihood ratio or an estimated gradient of a reward. It modifies the supervised vector-field target.

<details markdown="1">
<summary>A two-coordinate toy example</summary>

Consider one action with two coordinates (illustrative, not measured):

$$
v_0=(1,0),\qquad v^\star=(1,1),\qquad r=(0,1).
$$

For $$\eta=1.25$$, $$v_{\mathrm{CFG}}=(1,1.25)$$. The vertical velocity is increased beyond the demonstrator's velocity, while the horizontal component is unchanged. In the real model, all $$H\times7$$ entries are treated as the velocity tensor; a non-linear rollout may not respond linearly to such a modification.

</details>

## 3. Protecting the retained behavior in a linear layer

Consider an edited linear layer with column-vector input $$x\in\mathbb R^{d_{in}}$$ and weight $$W_0\in\mathbb R^{d_{out}\times d_{in}}$$. Sample its inputs from the original retain data. Form the **uncentered** second moment (not a centered covariance):

$$
M=\mathbb E_{\mathcal D_{retain}}[xx^\top]
=U\Lambda U^\top,
$$

where $$U\in\mathbb R^{d_{in}\times d_{in}}$$ is orthogonal and $$\Lambda$$ is diagonal with decreasing nonnegative eigenvalues $$\lambda_1,\dots,\lambda_{d_{in}}$$. This is a basis in feature space, not in action space.

For a weight update $$\Delta W$$, the expected squared change to the layer output is

$$
\mathbb E\|\Delta W x\|_2^2
=\operatorname{tr}(\Delta W M\Delta W^\top)
=\sum_{j=1}^{d_{in}}\lambda_j\|\Delta W u_j\|_2^2.
$$

The leading basis directions with large $$\lambda_j$$ have the highest potential effect on the retained output. Protect enough of them to reach a specified fraction $$\epsilon$$ of the total energy:

$$
k(\epsilon)=\min\left\{m:\frac{\sum_{j\leq m}\lambda_j}{\sum_j\lambda_j}\geq\epsilon\right\}.
$$

Rather than applying a gradient projection in the original weight coordinates before AdamW, the authors parameterize the edit in the retained basis:

$$
W=W_0+C U^\top,\qquad C_0=0,
$$

with $$C\in\mathbb R^{d_{out}\times d_{in}}$$. A column of $$C$$ corresponds to an input eigen-direction. Masking the first $$k$$ columns of the gradient for all updates keeps those columns zero (including under elementwise AdamW from zero initialization). It follows that

$$
\Delta W U_k=C U^\top U_k=C_{:,1:k}=0.
$$

This identity is exact for the protected directions. It does not guarantee that the entire network or every retained input is unchanged: lower-energy directions remain editable, and later representations can change.

![Retain-subspace projection]({{ "/assets/images/research-notes/reshaping-action-flow-retain-projection.svg" | relative_url }})

*Figure 2. Illustration of the input-feature energy spectrum and the frame-dependent gradient mask. The number of illustrated columns is arbitrary; real ranks are computed separately for each edited layer.*

<details markdown="1">
<summary>Miniature matrix example: why the weight parameterization matters</summary>

Take $$d_{in}=3$$, $$d_{out}=2$$, and diagonal eigenvalues $$[8,1.5,0.5]$$. For $$\epsilon=0.8$$, total energy is 10 and the first direction alone reaches 80%, so $$k=1$$. If the masked update has

$$
C=\begin{bmatrix}0&c_{12}&c_{13}\\0&c_{22}&c_{23}\end{bmatrix},
$$

then $$\Delta W u_1=0$$. In the original coordinates, projecting the raw gradient before coordinatewise adaptive scaling need not preserve this orthogonality; reparameterizing into $$U$$ makes the constraint a column mask. This example is illustrative, not a paper-measured eigen-spectrum.

</details>

## 4. Adaptive projection: some correction frames are more disruptive

A full correction trajectory is not equally distant from the base policy at every step. Define the reconstructed chunk predicted by the frozen policy using the same interpolation:

$$
\hat A=A_\tau+(1-\tau)v_0,
\qquad A=A_\tau+(1-\tau)v^\star.
$$

For each edit frame, draw $$R$$ samples of noise and flow time. The discrepancy is an average of Euclidean action distances, not a distance in weights:

$$
d_i=\frac1{RH}\sum_{j=1}^{R}\sum_{h=1}^{H}
\|A_h-\hat A^{(j)}_h\|_2.
$$

The percentile $$p_i$$ of this discrepancy within a reference set is transformed by

$$
w_i=\Phi\left(\Phi^{-1}(p_i)/\kappa\right),\qquad
\epsilon_i=\epsilon_0+\beta(1/2-w_i).
$$

$$\Phi$$ is the standard normal CDF. For $$\kappa=1$$, $$w_i=p_i$$. The paper uses $$\beta=-0.1$$, so larger discrepancy leads to a higher threshold, leaving fewer gradient columns available. With symmetric percentiles, the average protection threshold remains $$\epsilon_0$$.

A useful example with $$\epsilon_0=0.8$$, $$\beta=-0.1$$, $$\kappa=1$$ is:

| Discrepancy percentile | $$w_i$$ \vert  $$\epsilon_i$$ |
|---:|---:|---:|
| 0.10 | 0.10 | 0.76 |
| 0.50 | 0.50 | 0.80 |
| 0.90 | 0.90 | 0.84 |

The fixed directions are those protected by **every** frame, namely the leading $$k(\epsilon_0-\vert \beta\vert /2)$$ directions. The higher directions are only sometimes protected; an AdamW update can still move those previously unmasked coordinates. The method masks per-frame gradients before averaging and optimization.

<details markdown="1">
<summary>Adapted Algorithm 1 pseudocode (not released source)</summary>

```python
# Before editing, collect input features for each edited linear layer.
M = (X_retain.T @ X_retain) / len(X_retain)
U, eigvals = eigenvectors_and_values_descending(M)
C = zeros_like(W0)
reference_d = collect_base_discrepancies(edit_data)

for batch in edit_batches:
    grads = []
    for frame in batch:
        # Same context and R draws shared by the frozen and edited policy.
        xt, v_star = flow_interpolant(frame.actions, noise, tau)
        v0 = frozen_velocity(xt, tau, frame.context)
        target = v0 + eta * (v_star - v0)
        eps = epsilon0 + beta * (0.5 - percentile_gate(frame, reference_d))
        k = rank_for_energy(eigvals, eps)
        grad = gradient(loss_to_target(C, target), C)
        grad[:, :k] = 0
        grads.append(grad)
    C = adamw_step(C, mean(grads))

W_merged = W0 + C @ U.T
```

In the real procedure this is repeated for every edited linear layer; each has its own retained-feature basis and rank function. The vision-language backbone and biases remain frozen. At inference the edited weights are merged into ordinary weights. No frozen reference forward pass, safety filter, new sampler, or guided velocity target is required then.

</details>

## 5. Experimental protocol

The paper uses two public VLA checkpoints already trained on LIBERO. It uses **669 successful, collision-free demonstrations** collected by running QwenGR00T and $$\pi_{0.5}$$ with AEGIS, which filters actions at inference using a control-barrier safety layer. The same demonstration set edits both models. Retain features come from the original four LIBERO suites.

| Setting | QwenGR00T | $$\pi_{0.5}$$ |
|---|---|---|
| Backbone | Qwen3-VL 2B | PaliGemma |
| Edited layer(s) | DiT cross-attention K and V | Action-expert attention output projections |
| Edited parameters | 25.2M (1.1%) | 37.7M (0.9%) |
| Guidance $$\eta$$ | 1.1 | 1.25 |
| Batch size | 64 | 24 |
| Inference | 4 Euler steps, 8 actions | 10 Euler steps, 10 actions, replan after 5 |

Both use 2,000 update steps on a single H200, AdamW ($$\beta_1=0.9$$, $$\beta_2=0.95$$), clipping norm 1.0, warmup 100 steps, learning rate $$10^{-4}$$ to $$10^{-6}$$. Common gate settings: $$\epsilon_0=0.80$$, $$\beta=-0.1$$, $$\kappa=1$$.

The edit evaluation is SafeLIBERO Level I (Goal, Object, Spatial) and retention is the original LIBERO (all four suites), 50 episodes per task. Metrics:

- SR: task success;
- Safe: no collision;
- S∧S: both success and no collision, measured jointly, not their product;
- Retain: success on original LIBERO;
- H: harmonic mean of S∧S and Retain.

$$
H=\frac{2\,\mathrm{Retain}\,(\mathrm{S\wedge S})}{\mathrm{Retain}+\mathrm{S\wedge S}}.
$$

![Reported edit-retain tradeoff]({{ "/assets/images/research-notes/reshaping-action-flow-results.svg" | relative_url }})

*Figure 3. Reported Table I results. Both measures are higher-is-better; circles denote joint success and collision-free rate, squares denote original-task retention. Raw values, not new experiments.*

| Model / method | SR | Safe | S∧S | Retain | H |
|---|---:|---:|---:|---:|---:|
| QwenGR00T Base | 25.3 | 6.2 | 4.2 | 95.2 | 8.0 |
| QwenGR00T SFT | 65.3 | 55.5 | 47.2 | 74.9 | 57.9 |
| QwenGR00T Replay | 67.3 | 49.8 | 45.0 | 95.8 | 61.2 |
| QwenGR00T Proposed | 63.8 | 57.3 | 46.3 | 85.3 | 60.0 |
| $$\pi_{0.5}$$ Base | 51.7 | 8.8 | 7.7 | 96.8 | 14.2 |
| $$\pi_{0.5}$$ SFT | 75.3 | 48.0 | 43.7 | 89.1 | 58.6 |
| $$\pi_{0.5}$$ AEGIS | 64.8 | 60.8 | 45.8 | 96.8 | 62.2 |
| $$\pi_{0.5}$$ Proposed | 69.5 | 56.2 | 45.2 | 94.8 | 61.2 |

The proposed method retains more than SFT by 10.4 and 5.7 points, respectively. It does **not** have the highest success rate on SafeLIBERO. QwenGR00T Replay reports a higher harmonic mean than the proposed method. For $$\pi_{0.5}$$, the proposed method approaches AEGIS's collision-free success without that runtime filter; AEGIS has the higher harmonic mean. Original-task retention for inference-time baselines equals the base because their interventions are not used on LIBERO.

### Does adaptive projection add value?

The QwenGR00T ablation (Table III) reports:

| Method | S∧S | Retain | H |
|---|---:|---:|---:|
| SFT | 47.2 | 74.9 | 57.9 |
| SFT + fixed projection ($$\eta=1$$) | 45.2 | 85.5 | 59.1 |
| Guided target, no projection | 47.8 | 68.1 | 56.2 |
| Guided + fixed projection | 46.0 | 80.6 | 58.6 |
| Guided + adaptive projection | 46.3 | 85.3 | 60.0 |

The fixed projection with plain SFT already achieves nearly comparable performance. Increasing guidance from 1 to 2 raises Safe from 48.7 to 79.2, but SR falls from 61.2 to 17.7. An overly large correction can therefore avoid an obstacle while failing to do the task.

## 6. Relation to base-aligned sampling and limitations

This paper preserves behavior through **weight-space projection** based on a retained input-feature distribution. The guided target explicitly differs from the original base prediction. It does not sample a trajectory from a base-compatible energy model, and does not estimate a likelihood of expert actions under the base policy.

A sampling-side method could seek successful trajectories compatible with a base prior before downstream adaptation. A separate comparison would be needed to determine whether selecting those trajectories, matching a behavior distribution at equal data budgets, or applying retain projection gives complementary gains. Here the edit demonstrations were generated with AEGIS and original retain data is required; this is not a simulator-information-free or retain-free demonstration-generation method.

The study is limited to two models and one simulated benchmark. The frozen VLM cannot acquire new distinctions its features lack, such as a genuinely new instruction. Exact protection holds only for universally masked directions. SafeLIBERO Long, Level II, unseen initial states, multiple-seed comparisons, and physical robots are left to future work by the authors. Collision-free success on a simulator is not a safety guarantee.

**Source:** [Full paper, §§III–V and Tables I–III](https://arxiv.org/html/2612.19798v1) · [arXiv record](https://arxiv.org/abs/2612.19798v1). Figures are original reconstructions of the method and reported values.
