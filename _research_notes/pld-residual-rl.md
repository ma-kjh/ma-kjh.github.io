---
layout: research-notes
title: "Probe, Learn, Distill: Teaching a VLA to Recover"
subtitle: "Residual reinforcement learning and deployment-aligned data collection"
note_authors:
  - name: "Jeonghyeon Kim"
    url: "https://ma-kjh.github.io/"
date: 2026-12-24
kind: "Paper Review"
topic: "VLA"
math: true
summary: "A technical walkthrough of PLD, its residual actor, hybrid trajectories, and generalization results."
tags: ["VLA", "Residual RL", "Distillation", "LIBERO"]
permalink: /notes/vla/pld-residual-rl/
---

Imagine a robot trying to pick up a cube. An expert approaches correctly, grasps it, and finishes the task. A deployed VLA instead pushes the cube into a corner. An expert demonstration of the ideal approach teaches almost nothing about how to recover from that corner. This is the mismatch addressed by [Self-Improving Vision-Language-Action Models with Data Generation via Residual RL](https://arxiv.org/abs/2511.00091), by Wenli Xiao, Haotian Lin and collaborators (ICLR 2026).

The approach, Probe–Learn–Distill (PLD), trains a lightweight task specialist to correct the base VLA, collects demonstrations that include its realistic mistakes and recovery, then transfers those demonstrations back into the VLA through ordinary supervised fine-tuning.

<figure>
  <img src="{{ '/assets/images/research-notes/pld-residual-rl-pipeline.svg' | relative_url }}" alt="A frozen base policy is paired with a learned residual actor; a random base-policy prefix and corrected suffix generate training data for ordinary SFT." loading="lazy">
  <figcaption>Figure 1. Three levels of PLD. Original schematic based on the paper's Sections 3.1–3.2 and Algorithm 1; the cells represent consecutive actions, not an actual rollout.</figcaption>
</figure>

## 1. A policy prior and a local controller

The base policy observes images, proprioception and language: $$x_t=(o_t,g)$$. The action head maps a visual-language feature to a control action:

$$
h_t=h_\theta(o_t,g),\qquad a_t^b=D_\phi(h_t).
$$

For this paper's single-arm setup, $$a_t^b\in\mathbb R^7$$: three translational, three rotational and one gripper component. A VLA can produce a chunk $$A_t^b\in\mathbb R^{H\times7}$$; the residual formulation in the paper is defined per action, not an invented residual chunk architecture.

Instead of updating all the VLA parameters through RL, PLD freezes the base and learns a Gaussian residual actor:

$$
a_t^\delta\sim\pi_\delta(\cdot\mid s_t,a_t^b),\qquad \bar a_t=a_t^b+a_t^\delta.
$$

Here $$s_t$$ is the actor's state representation (the paper describes visual encoder and control inputs), not necessarily the simulator's complete physical state. The correction is scaled to $$[-\xi,\xi]$$ per normalized component. The learned policy is a distribution over changes relative to a proposed base action. Even small changes can recover a grasp that the base would miss.

For example, in normalized 7-D coordinates, if the base outputs $$(0.20,0.10,0,0,0,0,-1)$$ and a residual outputs $$(-0.05,0.12,0,0,0,0,0)$$, the combined action is $$(0.15,0.22,0,0,0,0,-1)$$. This example is illustrative only and not an actual robot command from the paper.

## 2. How the specialist learns

The offline buffer is constructed from successful base-policy rollouts. In the main LIBERO specialist study, 50 successful episodes per task are collected. Cal-QL initializes the critic from this data; an online buffer is subsequently populated by warm-up and residual-guided interaction. Mini-batches contain equal offline and online samples.

With target critic $$Q^-$$, a schematic TD target (paper Eq. 2) is

$$
y_t=r_t+\gamma(1-d_t)\mathbb E_{\bar a_{t+1}\sim\bar\pi}Q^-(s_{t+1},\bar a_{t+1}).
$$

The terminal flag $$d_t$$ prevents bootstrapping past the episode. The critic minimizes a squared TD residual. The actor maximizes a SAC-style value plus entropy objective, rather than an explicit KL penalty to the base:

$$
J_\delta=\mathbb E\left[Q(s_t,a_t^b+a_t^\delta)-\lambda\log\pi_\delta(a_t^\delta\mid s_t,a_t^b)\right].
$$

These equations express the learning mechanism; details such as clipped double Q and entropy tuning follow the reported implementation. The base remains frozen. The critic sees actions executed by the combined policy, avoiding expensive differentiation through the base flow or token generation process.

The paper's Appendix C specifies a three-layer Gaussian MLP actor, double Q networks, pre-trained ResNetV1-10 image encoding, LayerNorm, hidden and latent size 256, replay capacity 250,000, batch 256, discount 0.99, AdamW LR $$3\times10^{-4}$$, target update rate 0.005, 100 warm-up episodes, critic-to-actor update ratio 2, action scale 0.5, and one on-the-fly residual sample by default. These are paper-reported settings, not independently audited source code.

## 3. A good expert is not necessarily good training data

A specialist trained to succeed quickly may produce a narrow set of nearly optimal trajectories. The VLA rarely visits exactly those states. PLD therefore introduces a second mechanism: draw a random probing horizon $$T_b$$ and run the base before letting the residual specialist take over.

$$
a_t=\begin{cases}a_t^b,&t<T_b,\\a_t^b+a_t^\delta,&t\ge T_b.\end{cases}
$$

The paper samples $$T_b$$ between zero and $$\alpha T$$ for an episode budget $$T$$. During specialist training, probing changes the initial-state distribution for RL; its prefix is not added to RL replay. During the later data-collection phase the full hybrid trajectory provides the SFT demonstration. This distinction matters: each approach uses the prefix for a different purpose.

A successful hybrid record contains both base actions and correction actions with their actual observations. The procedure can capture recovery from likely failure states rather than exclusively collecting clean trajectories from the specialist. The eventual VLA uses its ordinary SFT objective: autoregressive token negative log-likelihood, or a diffusion/flow-matching target appropriate to its action head. For example, in a flow-matching convention with noise action matrix $$Z\sim\mathcal N(0,I)$$ and demonstration action chunk $$A$$,

$$
A_u=(1-u)Z+uA,\qquad \mathcal L_{\mathrm{FM}}=\mathbb E\left[\left\|v_\theta(A_u,u,o,g)-(A-Z)\right\|_F^2\right].
$$

Here $$A_u$$ and the target velocity both have shape $$H\times d_a$$. This is an illustrative forward-time convention for flow matching; implementations can reverse the interpolation/time parameter. PLD does not propose a different flow-matching loss. Appendix C.2 reports rank-32 LoRA on eight L40 GPUs using default OpenVLA-OFT and $$\pi_0$$ training settings.

```python
# Reconstructed pseudocode from Algorithm 1, not official source.
offline = collect_successful_rollouts(frozen_base, n=50)
critic = cal_ql_initialize(offline)
online = ReplayBuffer()
for step in specialist_training:
    action = base_action() if warmup else base_action() + residual_action()
    online.add(env_step(action))
    batch = equal_mix(offline, online)
    update_critic_and_residual_actor(batch)
for task in tasks:
    for rollout in collection_budget:
        cut = random_probe_horizon()
        episode = execute_base_then_combined_policy(cut)
        if episode.success:
            sft_dataset.add(episode)
student = supervised_finetune(base, sft_dataset)
```

The [official project page](https://wenlixiao.com/self-improve-VLA-PLD) contains interactive videos and trajectory visualizations; I could not locate a linked public PLD training repository. The above reconstruction comes from the paper's algorithm and appendices, not a verified implementation.

## 4. What the experiments say

<figure>
  <img src="{{ '/assets/images/research-notes/pld-residual-rl-results.svg' | relative_url }}" alt="Published LIBERO and SimplerEnv success rates before and after PLD fine-tuning." loading="lazy">
  <figcaption>Figure 2. Redrawn from Tables 1–2 of Xiao et al. (2025). Percentage success, not new experimental results. The LIBERO table reports Spatial, Object and Goal, not the Long subset.</figcaption>
</figure>

- Specialist learning: 250k interaction steps, three seeds, 95% confidence intervals, eight selected LIBERO-90 tasks. The paper reports higher sample efficiency than WSRL and RLPD; residual pretraining does not use extra oracle demonstrations.
- In-distribution: across three LIBERO suites, $$\pi_0$$ average increases 93.4→97.2%; OpenVLA-OFT increases 91.8→99.2%. The largest OpenVLA improvement is Goal, 83.25→98.9%. Object stays at 99.1%. These are 50 episodes per task, a different protocol from LIBERO-PRO.
- SimplerEnv: Octo's four-task average 71.8→96.6%. Pick Carrot improves 43.3→93.9%, corresponding to +50.6 percentage points, not a 50.6-point gain on every task.

The unseen-task result is especially revealing (Table 3). Task coverage, rather than number of trajectories, is varied across LIBERO-90:

| Training task coverage | PLD seen / unseen | Human seen / unseen | Base rollouts seen / unseen |
|---|---:|---:|---:|
| 10% | 94.1 / 24.4 | 79.6 / 21.4 | 52.3 / 5.6 |
| 30% | 96.8 / 25.9 | 82.9 / 24.0 | 19.8 / 1.5 |
| 60% | 87.2 / 28.3 | 82.9 / 28.6 | 50.6 / 6.2 |
| 80% | 86.4 / 26.8 | 80.3 / 25.6 | 42.3 / 3.1 |
| 100% | 87.1 / N/A | 81.5 / N/A | 48.8 / N/A |

PLD improves seen tasks, but human demonstrations remain competitive on unseen tasks, including a slight lead at 60% coverage. The authors also find that on held-out long-horizon tasks, with one target human demonstration each, human data outperforms PLD data. Thus strong ID success does not establish universally superior transfer.

Ablating probing horizons, the paper reports peak/plateau around $$\alpha=0.6$$; performance deteriorates with more probing. More exposure to the base is not automatically better, because too long a failed prefix may be hard to rescue.

In the physical Franka experiments, all data methods achieve 30/30 peg insertions, while cube pick-up is 30/30 for PLD, 16/30 for RLPD and 10/30 for additional human data. Under cluttered conditions, blue cube pick-up is 28/30 vs. 12/30 human data, red cube 20/30 vs. 10/30. The YAM two-arm loop can operate for at least an hour with recovery; the paper explicitly says individual one-shot stages are not all perfect. These experiments started with 200 human teleoperated demonstrations; the claim concerns subsequent autonomous collection.

## 5. What PLD does and does not settle

PLD offers an important baseline for trajectory-distribution alignment. It modifies the state visitation distribution by rolling in with the base and obtaining successful corrections from a learned expert. It is not a Markov-chain method that transforms a previously available expert demonstration by optimizing an energy or target probability.

That difference suggests a practical research question: given existing successful demonstrations, can sampling or reweighting provide deployment-compatible actions without training a separate task-conditioned residual RL specialist? To answer fairly, compare methods under matched environment interactions and SFT data volume, and record both seen and unseen performance. A fixed successful trajectory cannot by itself establish generalization; avoid conflating greater base likelihood, behavioral diversity, and actual recovery competence.

Crucially, both PLD and any alternative must pay the cost of generating physically consistent observations after action changes. PLD's assumption of successful base rollouts for warm-start also deserves scrutiny on extremely difficult tasks. The near-99% number is not reported on instruction-swapped or perturbation-rich LIBERO-PRO suites. No new VLA experiment is presented in this review.

## References

- Xiao, Lin et al., [Self-Improving Vision-Language-Action Models with Data Generation via Residual RL](https://arxiv.org/html/2511.00091v1), arXiv 2025; [ICLR 2026 conference paper](https://openreview.net/pdf?id=eUGoqrZ6Ea).
- [Official project page](https://wenlixiao.com/self-improve-VLA-PLD): interactive visualizations and real-world videos.
- Implementation details from Algorithm 1, Appendix B–D and Tables 1–3, 5–6; pseudocode is a reconstruction.
