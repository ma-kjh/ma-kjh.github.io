---
layout: research-notes
title: "Fine-tuning VLA Policies: from SFT to RL"
subtitle: "Five papers: objectives, trained parameters, robot data, and results"
note_authors:
  - name: "Jeonghyeon Kim"
    url: "https://ma-kjh.github.io/"
date: 2026-12-27
kind: "Research Note"
topic: "VLA"
math: true
summary: "A survey of five papers on adapting VLA policies to downstream tasks: OpenVLA-OFT, πRL, RECAP, RL Token, and EXPO-FT."
tags: ["VLA", "Fine-tuning", "SFT", "Reinforcement Learning", "Survey"]
permalink: /notes/vla-finetuning/
---

A vision-language-action (VLA) policy takes camera images, a robot state, and a language instruction as input and outputs a sequence of robot actions, called an action chunk:

$$
a_{t:t+H-1} \sim \pi_\theta(\,\cdot \mid o_t, \ell\,).
$$

- $$o_t$$: observation, that is, camera images and the robot state
- $$\ell$$: language instruction
- $$H$$: number of actions predicted at once
- $$\theta$$: policy parameters, pretrained on data from many tasks and usually many robots

**Fine-tuning** adapts $$\theta$$, or a small network attached to the policy, to a downstream task. There are two families.

- **Supervised fine-tuning (SFT)** minimizes the difference between predicted and demonstrated actions. It needs demonstrations, but no reward and no robot interaction during training.
- **Reinforcement learning (RL)** maximizes the expected return $$\mathbb{E}_{\pi}\big[\sum_t \gamma^t r_t\big]$$. It needs rollouts, which are executions of the policy, and a reward. In these papers the reward only encodes success or failure, sometimes with a cost per time step.

The two are normally used in sequence: four of the five papers below run RL on a policy that was first fine-tuned with SFT.

<figure style="margin: 24px 0;" id="figure-1">
  <img src="{{ '/assets/images/research-notes/vlaft-pipeline.webp' | relative_url }}" alt="Pretraining, supervised fine-tuning on demonstrations, and reinforcement learning on rollouts, with the data source of each of the five papers.">
  <figcaption><small><strong>Figure 1.</strong> The usual order of adaptation, and the source of the task data in each paper.</small></figcaption>
</figure>

## The five papers {#the-five-papers}

| Paper | Family | Why it is in this list |
| --- | --- | --- |
| OpenVLA-OFT (Feb 2025) | SFT | Milestone. It set the SFT recipe that later papers use as a baseline or starting point |
| $$\pi_{\text{RL}}$$ (Oct 2025) | Online RL in simulation | Milestone. It makes policy-gradient RL applicable to flow-matching VLAs |
| RECAP / $$\pi^*_{0.6}$$ (Nov 2025) | Iterated offline RL on real robots | Milestone. It trains the whole VLA with RL on long real tasks |
| RL Token (Apr 2026) | Online RL on real robots | Active topic. It keeps the VLA frozen and trains a small actor and critic |
| EXPO-FT (May 2026) | Online RL on real robots | 30/30 successes on all eight tasks in its paper, with 19.1 minutes of robot data on average |

The selection is my judgment, not a ranking by citations. I looked for papers that introduced a mechanism others build on, or that report the strongest recent results. RL takes four of the five places because most recent methods that I found are RL methods. **No single paper is the state of the art overall**: the five use different robots, tasks, base models, and metrics. [The comparison in later papers](#later-papers) shows how far the ranking can change.

All five are on arXiv, and I read the arXiv versions.

### What each method trains {#what-each-method-trains}

<figure style="margin: 24px 0;" id="figure-2">
  <img src="{{ '/assets/images/research-notes/vlaft-trained.webp' | relative_url }}" alt="For each paper, whether the VLM backbone, the action module, and additional networks are trained or frozen.">
  <figcaption><small><strong>Figure 2.</strong> Parameters updated by each method. RL Token may first fine-tune the VLA with SFT; the VLA is then fixed during RL. For EXPO-FT, the image encoder of the VLM stays frozen.</small></figcaption>
</figure>

A VLA has two parts here. The **VLM backbone** is a vision-language model that encodes images and text. The **action module** converts its features into actions. In $$\pi_0$$, $$\pi_{0.5}$$, and $$\pi_{0.6}$$, this module is a flow-matching action expert, which generates actions from noise in several denoising steps.

## 1. OpenVLA-OFT: the SFT recipe {#openvla-oft-the-sft-recipe}

**Source:** Kim et al., *Fine-Tuning Vision-Language-Action Models: Optimizing Speed and Success*, 2025 (RSS 2025). [Paper](https://arxiv.org/abs/2502.19645) · [Code](https://github.com/moojink/openvla-oft) · [Project](https://openvla-oft.github.io/)

**Problem.** OpenVLA outputs one discrete token per action dimension, one after another. For a chunk of $$K$$ actions with $$D$$ dimensions, this takes $$KD$$ sequential decoder passes. The policy is slow, and action chunking is impractical.

**Method.** OFT changes three design choices and keeps the pretrained model:

1. **Parallel decoding with action chunks.** The decoder receives empty action embeddings and uses bidirectional attention, so that one pass predicts all $$KD$$ values.
2. **Continuous actions.** An MLP head replaces the 256-bin action tokens.
3. **L1 regression** as the loss:

$$
\mathcal{L}_{\text{SFT}}(\theta) = \mathbb{E}_{(o_t,\ell,a)\sim\mathcal{D}}\left[\frac{1}{KD}\,\big\lVert \hat a_\theta(o_t,\ell) - a_{t:t+K-1} \big\rVert_1\right].
$$

The backbone is trained with LoRA, which learns low-rank updates of the weights. LIBERO uses $$K=8$$.

<figure style="margin: 24px 0;" id="figure-3">
  <img src="{{ '/assets/images/research-notes/vlaft-oft.webp' | relative_url }}" alt="LIBERO success rate as OFT components are added, and success rate against throughput on LIBERO-Long.">
  <figcaption><small><strong>Figure 3.</strong> OpenVLA-OFT, 500 trials per suite. PD is parallel decoding. (a) Components added one after another; the axis starts at 40%. The last step also adds the wrist camera and robot state. (b) Success rate and throughput. The labels on the red line are the denoising steps at test time. Data from Tables I and II of the paper.</small></figcaption>
</figure>

**Results.** The average LIBERO success rate rises from 76.5% to 95.3% with the same inputs, and to 97.1% with the wrist camera and robot state. Throughput rises from 4.2 to 109.7 actions per second. A diffusion head reaches a similar success rate (95.4%) but is slower with many denoising steps.

**Limits.** L1 regression tends toward the median action, so the authors expect difficulty when demonstrations contain several distinct solutions. On their two-arm robot, the policy ignored the instruction unless they added FiLM, a layer that modulates the image features with the language embedding. More generally, SFT has no signal that tells it which demonstrated actions were slow or poor.

**Status today.** LIBERO is nearly saturated: a 2026 SFT method reports 98.4% ([NF-VLA](https://arxiv.org/abs/2611.20314), not read in full). Recent SFT work asks a different question, namely how to learn a new task without losing pretrained skills. [RETAIN](https://arxiv.org/abs/2512.08333) (abstract only) interpolates the weights of the pretrained and fine-tuned models. [ConSFT](https://arxiv.org/abs/2605.08879) (abstract only) scales down the gradients of low-confidence samples.

## 2. πRL: policy-gradient RL for flow-matching VLAs {#pirl}

**Source:** Chen et al., *π<sub>RL</sub>: Online RL Fine-tuning for Flow-based Vision-Language-Action Models*, 2025. [Paper](https://arxiv.org/abs/2510.25889) · [Code (RLinf)](https://github.com/RLinf/RLinf)

**Problem.** Policy-gradient methods such as PPO need the log-likelihood $$\log \pi_\theta(a \mid o)$$. A flow-matching policy starts from noise $$A^0 \sim \mathcal{N}(0, I)$$ and integrates a learned velocity field $$v_\theta$$ in steps of size $$\delta$$:

$$
A^{\tau+\delta} = A^{\tau} + v_\theta(A^{\tau}, o)\,\delta .
$$

With few steps, the exact likelihood is hard to compute accurately. The update is also deterministic, so it provides no exploration.

**Method.** $$\pi_{\text{RL}}$$ makes each denoising step a Gaussian, whose likelihood is known:

$$
p(A^{\tau+\delta} \mid A^{\tau}) = \mathcal{N}(\mu_\tau, \Sigma_\tau).
$$

- **Flow-Noise:** $$\mu_\tau$$ is the ordinary update above. A small network learns $$\Sigma_\tau$$ and is discarded after training.
- **Flow-SDE:** the ordinary differential equation is converted into a stochastic one with the same marginal distributions. This adds a correction term to $$\mu_\tau$$ and a fixed noise scale.

PPO then updates the action expert with the ratio $$\rho$$ of new to old likelihood and the advantage estimate $$\hat A$$:

$$
\mathcal{J}(\theta) = \mathbb{E}\Big[\min\big(\rho\,\hat A,\; \mathrm{clip}(\rho, 1-\epsilon, 1+\epsilon)\,\hat A\big)\Big].
$$

The VLM is frozen. LIBERO training uses 64 parallel environments and a binary success reward, on a machine with 8 H100 GPUs.

<figure style="margin: 24px 0;" id="figure-4">
  <img src="{{ '/assets/images/research-notes/vlaft-pirl.webp' | relative_url }}" alt="Success rates of SFT and RL on LIBERO suites and on ManiSkill training and shifted test conditions.">
  <figcaption><small><strong>Figure 4.</strong> π<sub>0.5</sub> before and after RL with Flow-Noise. (a) LIBERO, 500 initial states per suite. (b) ManiSkill in the training setting and under visual, execution, and semantic shifts. Data from Tables 3 and 4 of the paper.</small></figcaption>
</figure>

**Results.** With 40 demonstrations, SFT of $$\pi_{0.5}$$ reaches 77.1% on LIBERO. RL raises this to 98.3%, above SFT on the full dataset (96.9%). PPO also outperforms GRPO, a variant without a critic (97.9% against 91.5%, both with Flow-SDE).

**Limits.** The method needs a simulator, because on-policy RL uses each rollout only for the current update. Gains transfer to visual and execution changes, but the authors find no clear gain on unseen MetaWorld tasks. In the sim-to-real test, the RL policy reached 40%, while the SFT policy failed.

**Reading the table.** The paper lists OpenVLA-OFT at 91.0% on LIBERO, while the original paper reports 97.1%. Baseline numbers copied between papers can come from different settings.

## 3. RECAP: RL of the whole VLA on real robots {#recap-rl-of-the-whole-vla-on-real-robots}

**Source:** Physical Intelligence, *π<sup>*</sup><sub>0.6</sub>: a VLA That Learns From Experience*, 2025. [Paper](https://arxiv.org/abs/2511.14759)

RECAP is the training method, and $$\pi^*_{0.6}$$ is the resulting model.

**Problem.** Real robots collect rollouts too slowly for on-policy methods such as PPO. The data are also mixed: demonstrations, autonomous attempts of older policies, and human corrections.

**Method.** RECAP turns RL into supervised learning with one extra input. It repeats three steps.

1. **Collect.** Run the policy and label each episode as success or failure. An operator may intervene.
2. **Train a value function.** The reward is $$-1$$ per step, $$0$$ at a successful end, and a large penalty $$-C_{\text{fail}}$$ at a failed end. The value $$V(o_t,\ell)$$ is therefore the negative of the expected remaining steps, with a low value for failure. A separate VLM with 670M parameters predicts it as a distribution over 201 bins.
3. **Train the policy with an advantage label.** The advantage measures how much better the next $$N=50$$ steps went than expected:

$$
A_t = \sum_{t'=t}^{t+N-1} r_{t'} + V(o_{t+N},\ell) - V(o_t,\ell), \qquad I_t = \mathbb{1}[A_t > \epsilon_\ell].
$$

The label $$I_t$$ enters the policy as the text “Advantage: positive” or “Advantage: negative”. Training is imitation on **all** data, conditioned on this text:

$$
\min_\theta\; \mathbb{E}\big[-\log \pi_\theta(a_t \mid o_t, \ell) - \alpha \log \pi_\theta(a_t \mid I_t, o_t, \ell)\big].
$$

At test time, the policy is given “positive”. Human corrections are always labeled positive. No likelihood ratio is needed, so the method works with a flow-matching policy. The exact log-likelihood is replaced by the flow-matching loss.

**Results.** The tasks are laundry folding, espresso making, and box assembly. The paper compares the final model with the same model after offline RL pretraining and SFT:

| Measure | Reported change |
| --- | --- |
| Throughput (successes per hour), diverse laundry and espresso | More than doubled |
| Failure rate, diverse laundry and espresso | About halved |
| Final success rate | Above 90% on all tasks except diverse laundry |
| Strict T-shirt folding, two iterations of 600 trajectories | 97% success |

On the T-shirt and shorts task with the same data, RECAP had higher throughput than advantage-weighted regression and PPO. The exact bar heights appear only in the paper’s figures, so I do not list them.

**Limits.** People label the outcomes, intervene, and reset the scene. Data volume is large: box assembly used 600 autonomous and 360 corrected episodes per iteration. Training alternates between collection and offline updates and is not fully online.

## 4. RL Token: a small actor on a frozen VLA {#rl-token-a-small-actor-on-a-frozen-vla}

**Source:** Xu et al., *RL Token: Bootstrapping Online RL with Vision-Language-Action Models*, 2026. [Paper](https://arxiv.org/abs/2604.23073) · [Project](https://pi.website/research/rlt) · [Third-party implementation (RLinf)](https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/rlt.html)

**Problem.** Updating billions of parameters after every few robot episodes is slow. Small networks learn quickly but normally lack the knowledge of the VLA.

**Method.** The method has two stages.

*Stage 1: compress the VLA features.* An encoder maps the final-layer embeddings $$z_{1:M}$$ of the VLA to one vector $$z_{\text{rl}}$$, the RL token. A decoder must reconstruct the embeddings from it, so the token keeps their information. The VLA is then frozen.

*Stage 2: online RL.* The state is $$x = (z_{\text{rl}}, s^p)$$, where $$s^p$$ is the robot state. A small actor receives $$x$$ and the chunk $$\tilde a$$ proposed by the VLA, and outputs the executed chunk $$a$$. A critic $$Q_\psi$$ is trained by temporal-difference learning on chunks. The actor minimizes

$$
\mathcal{L}_\pi(\theta) = \mathbb{E}\big[-Q_\psi(x, a) + \beta\,\lVert a - \tilde a \rVert_2^2\big].
$$

The first term improves the action. The second keeps it near the VLA proposal. RL is applied only to the **critical phase**, the 5 to 20 seconds that need the most precision. The VLA executes the rest.

**Results.** The base model is $$\pi_{0.6}$$, and each task uses 15 minutes to 5 hours of robot data. On screw installation, success in the critical phase rises from 20% to 65%. On Ethernet insertion, the median episode length falls from 228 to 66 time steps; for human teleoperation it is 146. Execution of the critical phase is up to 3 times faster.

**Limits.** During training, a person labels success, intervenes, and decides when control passes to the RL policy. The deployed system contains two controllers.

**Reproducibility.** [ARISE](https://arxiv.org/abs/2612.05720) (abstract only) reports that the RLinf implementation can fail to learn at all in its experiments, and proposes changes such as layer normalization in the critic. This concerns the third-party code, not the authors’ own system.

## 5. EXPO-FT: updating the VLA online in minutes {#expo-ft-updating-the-vla-online-in-minutes}

**Source:** Dong et al., *EXPO-FT: Sample-Efficient Reinforcement Learning Finetuning for Vision-Language-Action Models*, 2026. [Paper](https://arxiv.org/abs/2605.25477) · [Code](https://github.com/pd-perry/expo-ft) · [Project](https://pd-perry.github.io/expo-ft/)

**Problem.** Sending the gradient of a critic through all denoising steps of a flow-matching policy is costly and can be unstable. Freezing the VLA avoids this but leaves the VLA itself unchanged.

**Method.** EXPO-FT separates improvement from imitation.

- The **VLA** ($$\pi_{0.5}$$) keeps its original supervised loss. It is trained on the replay buffer, whose actions improve over time.
- A small **edit policy** outputs a bounded correction $$\hat a \in [-\beta, \beta]$$ to a VLA chunk $$a$$ and maximizes the critic. $$\alpha$$ weights an entropy bonus that keeps the edits varied:

$$
\mathcal{L}(\pi_{\text{edit}}) = -\,\mathbb{E}\big[Q_\phi(s, a + \hat a) - \alpha \log \pi_{\text{edit}}(\hat a \mid s, a)\big].
$$

- **Selection by value.** The VLA proposes 8 chunks, and the edit policy modifies each one. The robot executes the candidate with the highest $$Q_\phi$$ among these 16.

Before RL, SFT on 10 to 40 demonstrations brings the policy to a success rate of roughly 40% or more. During RL, a person can correct the robot, and the corrections enter the replay buffer.

<figure style="margin: 24px 0;" id="figure-5">
  <img src="{{ '/assets/images/research-notes/vlaft-expo.webp' | relative_url }}" alt="Successes out of 30 for SFT, HG-DAgger, and EXPO-FT on eight real tasks, and minutes of online data per task.">
  <figcaption><small><strong>Figure 5.</strong> EXPO-FT on eight real tasks. (a) Successes in 30 trials; the axis starts at 10. HG-DAgger is SFT on human corrections collected during rollouts. (b) Online robot data per task. Data from Table 2 of the paper.</small></figcaption>
</figure>

**Results.** EXPO-FT succeeds in 30 of 30 trials on all eight tasks. The averages are 20.5 for SFT and 22.1 for HG-DAgger. The mean online robot data is 19.1 minutes. This excludes demonstrations, and it is not the total time of the experiment.

With 30 successes in 30 trials, the 95% confidence interval for the true success rate is 88% to 100% (my calculation, exact binomial). The result is strong, but it does not show a failure rate near zero.

**Limits.** People reset the scene for some tasks, each task needs a success detector, and training used two H200 GPUs. The paper compares with DSRL and HIL-SERL, but not with RL Token or RECAP.

**Follow-up.** [Jia et al., 2026](https://arxiv.org/abs/2611.37735) update one of the 18 layers of the action expert within EXPO-FT. This matches the full update on three real tasks (30/30 each) and is comparable on five LIBERO tasks. Most of the VLA may therefore not need training.

## Comparison in later papers {#later-papers}

RL Token and EXPO-FT do not compare with each other. Two papers from November 2026 run both, and **they reach opposite rankings**.

<figure style="margin: 24px 0;" id="figure-6">
  <img src="{{ '/assets/images/research-notes/vlaft-rankings.webp' | relative_url }}" alt="Success rates of the same methods in two later papers: EXPO-FT is best in the first, RL Token in the second.">
  <figcaption><small><strong>Figure 6.</strong> The same methods in two later papers, all with π<sub>0.5</sub> as the base model. Peg 1 and Peg 2 are peg insertion with one and two arms. DSRL trains a small policy that selects the input noise of the frozen VLA. Data from Table 1 of each paper. The tasks differ, so compare rows within a panel only.</small></figcaption>
</figure>

| | [Jia et al., 2026](https://arxiv.org/abs/2611.37735) | [Jiang et al., 2026 (REPAIR)](https://arxiv.org/abs/2611.02777) |
| --- | --- | --- |
| Tasks | 3 precision tasks | 2 short and 4 long-horizon tasks |
| EXPO-FT | 100% on all three | 80% and 93% on short tasks; 33%, 0%, 0%, 0% on long tasks |
| RL Token | 82% on average | 100% on all six |
| Online budget | Up to about 30 minutes per task, read from its Figure 8 | 50 trajectories per task |
| Relation to the methods | Shares three authors with EXPO-FT | Uses RL Token to train its own teacher policies |

Three points may explain part of the gap. This is my inference; neither paper tests it.

- **Horizon.** With a reward only at the end, a long task makes it hard to assign credit to early actions. RL Token learns only the critical phases, so its horizon stays short. It also receives phase annotations as extra information.
- **Budget.** 50 trajectories may be too few for EXPO-FT on long tasks.
- **Implementation.** Each group tunes its own method best. Neither paper is independent of both methods.

REPAIR also shows that success rate alone is incomplete. RL Token succeeds everywhere, but its motion is jerky. REPAIR distills the small policies back into one VLA, keeps 100% success on the six tasks, and lowers mean jerk by 29.8% to 67.5%.

## Comparison {#comparison}

| | OpenVLA-OFT | $$\pi_{\text{RL}}$$ | RECAP | RL Token | EXPO-FT |
| --- | --- | --- | --- | --- | --- |
| Learning signal | Expert action | Reward, on-policy | Reward, offline | Reward, off-policy | Reward, off-policy |
| How the policy improves | It does not exceed the data by design | PPO on denoising steps | Conditioning on advantage | Critic gradient on a small actor | Edits and selection by $$Q$$ |
| Task data | 500 demos per LIBERO suite | 40 demos and simulation ($$\pi_{0.5}$$, LIBERO) | Demos and hundreds of real episodes per iteration | 1 to 10 h of demos, 15 min to 5 h online | 10 to 40 demos, 14 to 35 min online |
| Human role in RL | None | None | Labels, corrections, resets | Labels, corrections, switching | Corrections, resets |
| Base model | OpenVLA | $$\pi_0$$, $$\pi_{0.5}$$ | $$\pi_{0.6}$$ | $$\pi_{0.6}$$ | $$\pi_{0.5}$$ |

The “hours” and “minutes” are not directly comparable. RL Token counts data after excluding resets and overhead, and its tasks and control rates differ from those of EXPO-FT.

## Choosing a method {#choosing-a-method}

| Situation | Starting point |
| --- | --- |
| Good demonstrations, no reward or robot time for RL | SFT: OpenVLA-OFT, or the original loss of the base model |
| A simulator of the task exists | $$\pi_{\text{RL}}$$ |
| One short, precise step fails or is slow | RL Token |
| A short task must become reliable, and GPUs can update the VLA | EXPO-FT, possibly with one trained layer |
| A fleet of robots runs long tasks and produces much data | RECAP |

These are recommendations from the reported settings, not from my own experiments.

**When reading or reporting results**

1. State what the SFT baseline used: number of demonstrations, inputs, and training steps.
2. Separate demonstrations, online robot data, and total time.
3. Report whether evaluation covers the critical phase or the full task.
4. Report speed and smoothness as well as success.
5. Give the number of trials and an interval. Even 30 of 30 is compatible with a true rate of 88%.

## Open problems {#open-problems}

- **Long tasks with sparse reward.** The REPAIR comparison suggests that full-task online RL can fail within a small budget.
- **Less human work.** All three real-robot RL methods here use human corrections in at least some experiments, and people also label or reset.
- **Forgetting.** None of the five papers centers on what the policy loses on other tasks.
- **A shared real-robot benchmark.** Without one, claims of state of the art remain local to each paper.

## References and reproducibility {#references-and-reproducibility}

- I read the methods and main results of the five papers and of [Jia et al.](https://arxiv.org/abs/2611.37735) and [REPAIR](https://arxiv.org/abs/2611.02777) in full text. NF-VLA, RETAIN, ConSFT, and ARISE are cited from abstracts or excerpts and are marked in the text.
- I did not run any of the code. Figures 3 to 6 are redrawn from the papers’ tables, and I checked their averages against the reported ones.
- Work from the last weeks of 2026 may be missing.
- Related work not covered: [SimpleVLA-RL](https://arxiv.org/abs/2509.09674), [RIPT-VLA](https://arxiv.org/abs/2505.17016), [RLinf-VLA](https://arxiv.org/abs/2510.06710), [ConRFT](https://arxiv.org/abs/2502.05450), [DSRL](https://arxiv.org/abs/2506.15799), [HIL-SERL](https://arxiv.org/abs/2410.21845), and [Real-Time EXPO-FT](https://arxiv.org/abs/2609.18207).
- Plot style and palette: [figures4papers](https://github.com/ChenLiu-1996/figures4papers) (CC BY-NC 4.0). The drawing code is new.
