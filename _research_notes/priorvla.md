---
layout: research-notes
title: "PriorVLA: Keeping the Motor Prior During Adaptation"
subtitle: "A frozen action expert, three query interfaces, and a trainable denoising path"
note_authors:
  - name: "Jeonghyeon Kim"
    url: "https://ma-kjh.github.io/"
date: 2026-12-24
kind: "Paper Review"
topic: "VLA"
math: true
summary: "A code-informed review of PriorVLA, its dual action experts, masked attention, and evidence for preserving pretrained priors under distribution shift."
tags: ["VLA", "Flow Matching", "Generalization", "Prior Preservation", "LIBERO"]
permalink: /notes/vla/priorvla/
---

**Paper:** Xinyu Guo et al., *PriorVLA: Prior-Preserving Adaptation for Vision-Language-Action Models*, [arXiv v2 (25 November 2026)](https://arxiv.org/abs/2605.10925v2). The [authors' project page](https://priorvla.github.io/) identifies the paper as NeurIPS 2026. **Code:** [official repository, inspected commit 4bc5711](https://github.com/xinyuguo1566/PriorVLA/tree/4bc5711837a186d2b77af16ed972c9fa90a4526f).

## 1. What is the research question?

Suppose a pretrained robot policy already knows how to lift, grasp, and place objects across many scenes. We want it to specialize to a downstream task using a limited number of demonstrations. Updating all parameters can fit the task, but may discard useful pretrained behaviors. Freezing most parameters is another option, yet it does not tell the trainable branch how to use the information that remains.

PriorVLA asks a different question: can adaptation explicitly read the pretrained policy's internal motor representations, without overwriting the parameters that produce them? It duplicates the action expert. One expert remains frozen and the other performs downstream action generation. The method changes the information available to the optimizer, rather than introducing a new loss or a new trajectory data generator.

![PriorVLA dual action expert architecture]({{ "/assets/images/research-notes/priorvla-dual-experts.svg" | relative_url }})

*Figure 1. Original schematic based on §3.2–3.4 and Appendix A. The two experts see the same noisy action state; only the adaptation expert updates it.*

## 2. How are actions produced?

For a batch of $$B$$ observations, let $$A\in\mathbb R^{B\times H\times d_a}$$ be a chunk of $$H$$ future actions, $$z$$ independent standard Gaussian noise of the same shape, and $$t$$ the flow time. The released OpenPI implementation uses the **noise-time convention**

$$
x_t=t z+(1-t)A,\qquad u_t=z-A.
$$

At $$t=1$$, $$x_t=z$$; at $$t=0$$, $$x_t=A$$. The code samples time as $$0.999\operatorname{Beta}(1.5,1)+0.001$$. The adaptation expert predicts a velocity $$v_{\mathrm{Ada}}(x_t,t,o,l,s)$$ with shape $$[B,H,d_a]$$. Its training loss is

$$
\mathcal L=\mathbb E\left[\|v_{\mathrm{Ada}}(x_t,t,o,l,s)-u_t\|_2^2\right].
$$

The released implementation first averages squared error across the action-coordinate axis; the training loop further aggregates the batch and horizon. The inference recurrence is backward Euler:

$$
x_{t+\Delta t}=x_t+\Delta t\,v_{\mathrm{Ada}}(x_t,t,o,l,s),\qquad \Delta t=-1/K.
$$

There is **one** action trajectory, not two separately optimized trajectories. Both experts run at each step conditioned on the same $$x_t$$. The frozen expert exposes hidden states but its velocity is not used in the update. No imitation loss pulls the adaptation expert's velocity toward the frozen velocity.

<details markdown="1">
<summary>Tensor example from the public JAX recipe</summary>

The source defines a default internal action dimension of 32. A robot's physical 7-D or 14-D action can therefore differ from the model's padded dimension. The public LIBERO-10 configuration uses horizon $$H=10$$ and query counts SQ/MQ/AQ = 8/2/8. For a single batch of size $$B$$:

| Quantity | Shape |
|---|---|
| Noisy actions $$x_t$$ \vert  $$[B,10,32]$$ |
| Image/text prefix | $$[B,N_{obs}+8,2048]$$ |
| PE suffix (noisy action then MQ) | $$[B,10+2,1024]$$ |
| Adaptation suffix (AQ then noisy action) | $$[B,8+10,1024]$$ |
| Adaptation velocity | $$[B,10,32]$$ |

$$N_{obs}$$ is the number of observation tokens, including valid text tokens and image tokens. Padding masks apply. The hidden widths 2048 and 1024 are the released Gemma-2B / Gemma-300M definitions, not dimensions of the physical robot action.

The code reserves SQ positions before the text tokens, then replaces those placeholder embeddings with a learnable tensor. MQ and AQ are added at each denoising step. The RoboTwin recipe instead uses SQ/MQ/AQ = 64/16/64 and horizon 50. Query counts are independent of horizon.

See [pi0_config.py](https://github.com/xinyuguo1566/PriorVLA/blob/4bc5711837a186d2b77af16ed972c9fa90a4526f/src/openpi/models/pi0_config.py), [gemma.py](https://github.com/xinyuguo1566/PriorVLA/blob/4bc5711837a186d2b77af16ed972c9fa90a4526f/src/openpi/models/gemma.py), [config.py](https://github.com/xinyuguo1566/PriorVLA/blob/4bc5711837a186d2b77af16ed972c9fa90a4526f/src/openpi/training/config.py#L554), and [tokenizer.py](https://github.com/xinyuguo1566/PriorVLA/blob/4bc5711837a186d2b77af16ed972c9fa90a4526f/src/openpi/models/tokenizer.py#L24).

</details>

## 3. Where is the prior information read?

Each layer has queries, keys, and values. For conceptual clarity, suppress heads and the layer index:

$$
Q_x=H_xW_Q,\quad K_x=H_xW_K,\quad V_x=H_xW_V,
\qquad \operatorname{Attn}(Q,K,V)=\operatorname{softmax}(QK^\top/\sqrt{d_k}+M)V.
$$

Here $$M=0$$ for permitted attention entries and $$M=-\infty$$ for blocked entries. The actual implementation uses a Boolean mask and separate projection parameters for the corresponding expert streams; the tensor widths shown above need not be equal before projection.

![PriorVLA attention mask]({{ "/assets/images/research-notes/priorvla-attention-mask.svg" | relative_url }})

*Figure 2. Block attention mask reconstructed from Appendix A.4 and the released JAX code. The row specifies which token can read the keys in the column.*

- **Scene Queries (SQ):** read image, language and state context inside the VLM. OBS and SQ are in the same bidirectional block.
- **Motor Queries (MQ):** read the frozen expert's noisy-action tokens and their own tokens. They cannot directly attend to the VLM prefix.
- **Action Queries (AQ):** interact with the adaptation expert's noisy-action tokens. The adaptation block reads OBS, SQ and MQ but cannot directly read the frozen expert's raw noisy-action states.

The PE action tokens see OBS and their own action block. Their direct attention to SQ and MQ is blocked. This is a one-way readout at the expert level. It is not a mathematical guarantee that the frozen expert produces the exact original hidden states: the image encoder is trainable, and OBS can interact with SQ upstream.

### What is frozen?

The [freeze filter](https://github.com/xinyuguo1566/PriorVLA/blob/4bc5711837a186d2b77af16ed972c9fa90a4526f/src/openpi/models/pi0_config.py#L94) keeps the VLM's non-vision parameters, the first expert, and its projections frozen. The vision encoder, second expert, its projections, and the three query embeddings are trainable. The [dual-path weight loader](https://github.com/xinyuguo1566/PriorVLA/blob/4bc5711837a186d2b77af16ed972c9fa90a4526f/src/openpi/training/weight_loaders.py#L182) initializes the second expert by duplicating the pretrained expert parameters. The paper reports roughly 25% of the trainable parameters used by full fine-tuning.

<details markdown="1">
<summary>Adapted pseudocode (not a verbatim implementation)</summary>

```python
# Shape A: [B, H, action_dim]; noise has the same shape.
t = 0.999 * beta_sample(1.5, 1.0, shape=(B,)) + 0.001
x_t = t[:, None, None] * noise + (1 - t[:, None, None]) * A
target = noise - A

prefix = encode_observation_with_scene_queries(obs, SQ)
pe = embed_noisy_actions_with_motor_queries(x_t, t, MQ)
ada = embed_action_queries_and_noisy_actions(x_t, t, AQ)
# Actual repository uses a block mask over all three streams.
_, _, ada_states = masked_dual_expert(prefix, pe, ada)
velocity = adaptation_action_head(ada_states[:, -H:])
loss = mean(square(velocity - target))

# Inference, same x and same noise-time convention:
for t in descending_flow_steps(K):
    velocity = adaptation_velocity_with_prior_reads(x, t, obs)
    x = x - velocity / K
```

This illustrates [pi0.py: training and inference](https://github.com/xinyuguo1566/PriorVLA/blob/4bc5711837a186d2b77af16ed972c9fa90a4526f/src/openpi/models/pi0.py#L234). The released inference loop caches the VLM prefix once and recomputes both expert suffixes at each step. It maintains separate action projection/time conditioning for the two expert branches.

</details>

## 4. What does the experiment establish?

The study uses three settings, with different training granularity. The paper does not train one unified model over all RoboTwin tasks and all LIBERO suites.

| Setting | Training demonstrations | Model granularity | Horizon | Training |
|---|---:|---|---:|---|
| RoboTwin 2.0 | 10 / 50 / 250 per task | Per task (13 tasks) | 50 | 30k steps; batch 32 standard, 128 large |
| LIBERO | 50 per task | Per suite (4 suites × 10 tasks) | 10 | 30k steps; batch 256 |
| Real robot | 10 or 100–300 per task | Per task (8 tasks) | 50 | 30k steps; batch 32 |

RoboTwin evaluation uses 300 rollouts per task per Easy/Hard setting. Hard randomizes the scene background, clutter, lighting and table height rather than changing the robot embodiment. Real-world results combine OOD factors rather than isolating them individually. The paper uses a single-arm Franka and dual-arm AC-One, with task-specific success criteria.

![PriorVLA reported benchmark comparisons]({{ "/assets/images/research-notes/priorvla-results.svg" | relative_url }})

*Figure 3. Reported success rates from Tables 2, 3, 5 and 6. Bars use the authors' values, not new evaluations.*

| Benchmark / regime | $$\pi_{0.5}$$ | PriorVLA | Change (points) |
|---|---:|---:|---:|
| RoboTwin Standard / Hard | 42 | 53 | +11 |
| RoboTwin Large / Easy | 89 | 88 | −1 |
| LIBERO average | 96.9 | 99.1 | +2.2 |
| Real standard / OOD | 41 | 57 | +16 |
| Real 10-demo / OOD | 10 | 32 | +22 |
| Zero-shot task transfer | FFT 8.80 | 19.07 | +10.27 |

The LIBERO Long result is 97.6% versus 92.4% for the reported $$\pi_{0.5}$$ baseline. These are standard LIBERO results, not LIBERO-Pro/Plus or an instruction-generalization benchmark. For the separate zero-shot experiment, training uses LIBERO-10 and testing uses 30 tasks from the Spatial, Object and Goal suites, without more parameter updates. The absolute transfer success remains low.

### Which components matter?

On the six-task RoboTwin ablation subset, full PriorVLA obtains 49% Hard success. Removing the motor readout, using a randomly initialized PE, and making PE trainable give 42%, 43%, and 44%, respectively. Removing all three query types reduces Hard success to 28%; removing only SQ yields 30%. These controls support the role of pretrained information and the learnable interface, although they cannot isolate the causal effect of a particular hidden dimension.

On the 6-task seed comparison in Appendix D.6, reported Hard mean ± sample standard deviation is $$33.7\pm0.4$$ for FFT and $$49.0\pm0.6$$ for PriorVLA.

### Cost and evidence boundaries

The improvement comes with a deployment cost: in the reported A100 BF16 test (batch 1, ten denoising steps, 50 actions/chunk), latency increases from 88.59 to 124.51 ms, throughput falls from 11.29 to 8.03 chunks/s, and peak VRAM increases from 6.58 to 7.46 GiB. Training time varies by benchmark; the paper reports about 23.6 h per LIBERO suite on eight A100s (no directly measured retrained baseline in that row).

The results are not a guarantee of retaining every base-policy capability. RoboTwin covers 13 of 50 tasks, the real OOD factors are jointly perturbed, and the architecture has mainly been evaluated with one base VLA family.

## 5. Relation to base-aligned sampling

PriorVLA is an **architecture-side** approach to preserve access to the base policy's representations. A sampling-side approach instead changes which successful trajectories are selected or weighted for adaptation, for example using prior compatibility while retaining diversity and task success. Those mechanisms can be complementary, but they answer different questions.

A base-aligned sampling method would need to define and validate a trajectory or chunk compatibility score, compare equal-data and equal-rollout budgets, and evaluate unseen conditions independently. PriorVLA does not supply such a score or demonstrate that sampling high-likelihood base actions produces better adaptation. Its evidence is that retained internal information can improve downstream learning, even when the ordinary flow-matching objective remains unchanged.

**Sources:** [Paper v2, §§3–5, Appendices A–D](https://arxiv.org/html/2605.10925v2) · [Official project](https://priorvla.github.io/) · [Inspected code commit](https://github.com/xinyuguo1566/PriorVLA/tree/4bc5711837a186d2b77af16ed972c9fa90a4526f). All diagrams were redrawn for this review. Result figures use reported table values.
