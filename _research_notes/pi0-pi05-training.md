---
layout: research-notes
title: "How π₀ and π₀.₅ Are Trained: Pre-training, Post-training, and RL"
math_title: 'How $\pi_0$ and $\pi_{0.5}$ Are Trained: Pre-training, Post-training, and RL'
subtitle: "Data, batches, losses, and trained parameters in each stage, and what RL adds after SFT"
note_authors:
  - name: "Jeonghyeon Kim"
    url: "https://ma-kjh.github.io/"
date: 2026-12-27
kind: "Research Note"
topic: "VLA"
math: true
summary: "What each training stage of both models uses and optimizes, how a batch is built, and eight ways to improve a fine-tuned policy with RL."
tags: ["VLA", "Flow Matching", "Pre-training", "Post-training", "Reinforcement Learning"]
permalink: /notes/pi0-pi05-training/
---

$$\pi_0$$ and $$\pi_{0.5}$$ are vision-language-action (VLA) policies. They take camera images, a robot state, and a language instruction as input and output a chunk of $$H$$ robot actions:

$$
a_{t:t+H-1} \sim \pi_\theta(\,\cdot \mid o_t, \ell\,), \qquad o_t = (I_t,\, q_t).
$$

- $$I_t$$: camera images; $$q_t$$: robot state; $$\ell$$: instruction
- $$a_{t:t+H-1}$$: action chunk
- $$\theta$$: weights of a vision-language model (VLM) and of a smaller action expert

This note describes how $$\theta$$ is obtained. [The companion note](/notes/pi0-pi05-openpi/) covers the architecture, inference, and the OpenPI code. I separate what the papers report, what the code does, what I measured, and what I infer.

**The two papers use "post-training" for different things.** In the $$\pi_0$$ paper it means fine-tuning on one downstream task. In the $$\pi_{0.5}$$ paper it means a second general stage, which also adds the action expert. Fine-tuning on your own task comes after that. Neither paper uses reinforcement learning (RL).

## Overview

<figure style="margin: 24px 0;" id="figure-1">
  <img src="{{ '/assets/images/research-notes/pitrain-pipeline.webp' | relative_url }}" alt="Pre-training and post-training of pi0 and pi0.5, followed by optional RL.">
  <figcaption><small><strong>Figure 1.</strong> Training stages. The first two columns follow the papers. The third column summarizes later work on RL for these models.</small></figcaption>
</figure>

| | $$\pi_0$$ pre-training | $$\pi_0$$ post-training | $$\pi_{0.5}$$ pre-training | $$\pi_{0.5}$$ post-training |
| --- | --- | --- | --- | --- |
| Starts from | PaliGemma VLM, random expert | Pre-trained $$\pi_0$$ | PaliGemma VLM | Pre-trained VLM, random expert |
| Steps | 700k | Not reported | 280k | 80k |
| Data | Many robots and tasks | One downstream task | Robots, subtasks, web | Home robots, subtasks, web, verbal instructions |
| Loss | Flow matching | Flow matching | Next-token prediction | Next-token prediction and flow matching |
| Action format | Continuous | Continuous | FAST tokens | FAST tokens and continuous |
| Purpose | Broad physical skills | Fluent execution of one task | Broad skills and semantics | Specialize to homes, fast continuous actions |

FAST is a tokenizer that converts an action chunk into discrete tokens. It applies a discrete cosine transform, quantization, and byte-pair encoding ([Pertsch et al., 2025](https://arxiv.org/abs/2501.09747)).

## What is trained in each stage

Both models have the same two transformers: a VLM with width 2048 and an action expert with width 1024 and about 300M parameters, both 18 layers deep. The stages differ in which part exists and which loss reaches it.

<figure style="margin: 24px 0;" id="figure-2">
  <img src="{{ '/assets/images/research-notes/pitrain-grad.webp' | relative_url }}" alt="Loss and gradient paths of pi0, pi0.5 post-training and knowledge insulation.">
  <figcaption><small><strong>Figure 2.</strong> Losses and gradients. Black arrows: the expert reads the VLM's keys and values. Red and green arrows: gradients. The $\pi_{0.5}$ paper does not mention a stop-gradient, so the middle panel shows the flow loss reaching the VLM.</small></figcaption>
</figure>

- **$$\pi_0$$.** Only the flow matching loss exists. It updates the expert directly and the VLM through the attention layers.
- **$$\pi_{0.5}$$ pre-training.** The model is a plain autoregressive VLM. Actions are text-like tokens, so one cross-entropy loss covers everything.
- **$$\pi_{0.5}$$ post-training.** The expert is added with random weights. Attention masks keep the two action formats apart: the expert sees images, prompt, and state, but not the FAST tokens. This prevents it from reading the answer.
- **Knowledge insulation (KI).** Gradients from the expert are blocked before the VLM. The VLM still learns about actions through the FAST loss.

### Knowledge insulation

**Source:** Driess et al., *Knowledge Insulating Vision-Language-Action Models: Train Fast, Run Fast, Generalize Better*, 2025. [Paper](https://arxiv.org/abs/2505.23705)

KI merges the two stages of $$\pi_{0.5}$$ into one. According to the OpenPI README, the released $$\pi_{0.5}$$ checkpoints were trained with it, so they do not follow the 280k + 80k recipe of the paper exactly. The paper reports three relevant findings:

- $$\pi_0$$, trained with flow matching only, needs 7.5 times as many steps to reach a similar performance on table bussing.
- Gradients from a new, random expert harm instruction following. The stop-gradient improves it.
- Freezing the VLM completely does not work (0% in the shirt-folding test), because its features were never trained on robot data.

## Pre-training

### $$\boldsymbol{\pi_0}$$ {#pi0-pre}

**Source:** Black et al., $$\pi_0$$: *A Vision-Language-Action Flow Model for General Robot Control*, 2024. [Paper](https://arxiv.org/abs/2410.24164) · [Code](https://github.com/Physical-Intelligence/openpi)

**One training example is one time step**, not one episode: the pair $$(o_t, A_t)$$ with $$A_t = a_{t:t+H-1}$$ and $$H = 50$$.

**Data.** 903M time steps of the authors' own data (106M single-arm, 797M dual-arm) and open datasets (OXE, Bridge v2, DROID), which make up 9.1% of the mixture. The own data has 68 tasks. A task is broad: "bussing" covers many dishes, cups, and kinds of trash.

| Robot | Cameras | State dim. | Action dim. |
| --- | ---: | ---: | ---: |
| UR5e | 2 | 7 | 7 |
| Bimanual UR5e | 3 | 14 | 14 |
| Franka | 2 | 8 | 8 |
| Bimanual Trossen | 3 | 14 | 14 |
| Bimanual ARX and AgileX | 3 | 14 | 14 |
| Mobile Trossen and ARX | 3 | 14 | 16 |
| Mobile Fibocom | 3 | 14 | 17 |

**Loss.** With noise $$\epsilon \sim \mathcal{N}(0, I)$$ and flow time $$\tau$$:

$$
\mathcal{L}_{\text{flow}} = \mathbb{E}\,\big\| v_\theta(\tau A_t + (1-\tau)\epsilon,\ \tau,\ o_t, \ell) - (A_t - \epsilon) \big\|^2 .
$$

$$\tau$$ is drawn from a Beta distribution that favors small $$\tau$$, that is, high noise.

**Why diverse data.** The paper states that pre-training data should cover many tasks and many behaviors per task, even at lower quality. The model then learns to recover from mistakes, which clean demonstrations rarely show.

### $$\boldsymbol{\pi_{0.5}}$$ {#pi05-pre}

**Source:** Physical Intelligence et al., $$\pi_{0.5}$$: *a Vision-Language-Action Model with Open-World Generalization*, 2025. [Paper](https://arxiv.org/abs/2504.16054) · [Code](https://github.com/Physical-Intelligence/openpi)

The goal is to work in homes that are not in the data. The paper trains on several kinds of data at once:

| <span style="white-space:nowrap">Data</span> | Content | Target | <span style="white-space:nowrap">Pre</span> | <span style="white-space:nowrap">Post</span> |
| --- | --- | --- | :---: | :---: |
| MM | Mobile manipulators, about 400 hours in about 100 homes | Actions | ✓ | ✓ |
| ME | Non-mobile arms in many homes | Actions | ✓ | ✓ |
| CE | Many robot types in the laboratory, and OXE | Actions | ✓ | |
| HL | Subtask labels and bounding boxes on robot data | Text | ✓ | Multi-environment part |
| WD | Web data: captions, question answering, object localization | Text | ✓ | ✓ |
| VI | A person commands the robot step by step in words | Text (subtask) | | ✓ |

In pre-training, 97.6% of the examples do not come from mobile manipulators doing household tasks. The target robot is a small part of the data.

**Loss.** Cross-entropy on the next token, for words, box coordinates, and FAST action tokens alike. There is no flow matching and no action expert.

**Prompt.** The state is written as text. The prompt also says whether the target is a joint pose or an end-effector pose, so both kinds of action data fit in one model.

## Post-training

### $$\boldsymbol{\pi_0}$$: fine-tuning on one task {#pi0-post}

The pre-trained model is fine-tuned on a smaller dataset of the target task. The simplest tasks need about 5 hours of data, the most complex ones 100 hours or more. The data should show one consistent and fluent strategy.

This is supervised fine-tuning (SFT). The loss stays the same; only the data distribution changes from broad to narrow. The paper reports that fine-tuning the pre-trained model is often better than training from scratch, sometimes by as much as 2 times.

### $$\boldsymbol{\pi_{0.5}}$$: a second general stage {#pi05-post}

The loss combines both action formats:

$$
\mathcal{L} = \mathcal{L}_{\text{text}} + \alpha\, \mathcal{L}_{\text{flow}}, \qquad \alpha = 10,
$$

where $$\mathcal{L}_{\text{text}}$$ includes the FAST tokens. Four things change compared with pre-training:

1. **The action expert is added.** Decoding FAST tokens one by one is slow. The expert outputs the whole chunk in 10 flow steps.
2. **Laboratory data (CE) is dropped**, to focus on homes and mobile robots.
3. **Robot data is filtered** to successful episodes below a length limit.
4. **Verbal instructions (VI) are added.** They teach the model which subtask to choose next. They are about 11% of the high-level mobile manipulation examples.

Web data stays in, so that the model keeps its semantic knowledge.

### Fine-tuning on your own task {#downstream}

OpenPI then runs SFT with the flow matching loss only. `pi05_libero` starts from `pi05_base` and trains all weights for 30,000 steps with batch size 256. `pi0_libero` uses the default batch size of 32. [A separate note](/notes/pi05-libero-sft/) describes the LIBERO recipe.

## How a batch is built

**What is not reported.** Neither paper gives the batch size, the learning rate, or the exact share of each data source in a batch. $$\pi_0$$ gives a weighting rule. $$\pi_{0.5}$$ gives only the 97.6% above. The rest of this section combines the losses in the papers with the OpenPI code.

### Different tasks in one batch

A batch does not need a separate branch per task. Every example has the same layout, and masks decide which loss applies. The KI paper writes this explicitly:

$$
\mathcal{L} = -\sum_{j} M^{\ell}_j \log p_\theta(x_{j+1} \mid x_{1:j}) \;+\; \alpha\, M^{\text{act}}\, \big\| \omega - a_{1:H} - f_\theta(a^{\tau}_{1:H}) \big\|^2 .
$$

- $$M^{\ell}_j$$: 1 if token $$j+1$$ is a target, 0 if it is part of the input
- $$M^{\text{act}}$$: 1 if the example has actions
- $$\omega$$: noise. The sign convention differs from $$\pi_0$$, but the model is the same

<figure style="margin: 24px 0;" id="figure-3">
  <img src="{{ '/assets/images/research-notes/pitrain-batch.webp' | relative_url }}" alt="Four example types of a mixed batch with their inputs and targets.">
  <figcaption><small><strong>Figure 3.</strong> Example types and the loss that each one receives. The drawing is mine, based on the paper's text; the paper does not show a batch. Rows can be combined: when an episode has subtask labels, the model predicts the subtask from the command and the actions from the subtask. The robot images are from LIBERO, as stand-ins.</small></figcaption>
</figure>

Three rules make the examples fit together:

- **Images:** missing cameras are masked out.
- **Actions and states:** smaller robots are zero-padded, to 18 dimensions in the $$\pi_0$$ paper and 32 in OpenPI.
- **Normalization:** $$\pi_{0.5}$$ scales each action dimension of each dataset to $$[-1, 1]$$ with its 1% and 99% quantiles, so robots with different ranges are comparable.

### How often each task appears

$$\pi_0$$ weights each task-robot combination with $$n$$ samples by $$n^{0.43}$$. Uniform sampling over time steps would be $$n^{1}$$, and equal task shares would be $$n^{0}$$. With 0.43, a task with 100 times more data appears only $$100^{0.43} \approx 7$$ times as often.

**OpenPI does not do this for LIBERO.** Its data loader shuffles all time steps and cuts them into batches. Long episodes therefore get more weight. I computed the result from the dataset's metadata and ran the tokenizers on real samples:

<figure style="margin: 24px 0;" id="figure-4">
  <img src="{{ '/assets/images/research-notes/pitrain-libero.webp' | relative_url }}" alt="Expected samples per LIBERO task in a batch of 256, and token counts of prompts and FAST action tokens.">
  <figcaption><small><strong>Figure 4.</strong> (a) Expected number of samples per task in a batch of 256, from all 273,465 time steps of the OpenPI LIBERO dataset. Each bar is one of 40 tasks; numbers below are totals per suite. (b) Token counts for 400 samples, 10 from one episode of each task. FAST: chunks of 10 and 50 steps, without the delta transform. Boxes: median and interquartile range; whiskers: minimum and maximum.</small></figcaption>
</figure>

- **LIBERO-10 (Long) takes 37% of each batch**, with 10 of the 40 tasks. A single task gets 3.9 to 11.9 samples on average.
- With the $$n^{0.43}$$ rule, the share of LIBERO-10 would be 30%. Equal weights would give 25%.
- 30,000 steps with batch size 256 are about 28 passes over the dataset.
- **Chunks that pass the end of an episode** repeat its last action, and the loss does not mask them. This affects 5.6% of the samples for $$H = 10$$ and 30% for $$H = 50$$.
- FAST needs a median of 15 tokens for a chunk of $$10 \times 7 = 70$$ values, and 85 tokens for 350 values.

### One example as tokens

The FAST tokenizer in OpenPI shows how input and target share one sequence:

```python
# src/openpi/models/tokenizer.py, FASTTokenizer.tokenize (shortened)
prefix  = f"Task: {text}, State: {state_bins};\n"       # input
postfix = "Action: " + fast_tokens + "|"                # target
ar_mask   = [0] * len(prefix) + [1] * len(postfix)      # 1: causal attention
loss_mask = [False] * len(prefix) + [True] * len(postfix)
```

OpenPI has this path for $$\pi_0$$-FAST only. For $$\pi_{0.5}$$ it implements only the flow matching loss.

## What each ingredient changes

These are findings of the papers. Most values appear only in bar charts, so I give the direction.

| Ingredient | Effect reported |
| --- | --- |
| ME and CE data ($$\pi_{0.5}$$) | Removing either clearly lowers performance in unseen homes; removing both is worse |
| Web data ($$\pi_{0.5}$$) | No significant change in overall task score, but clearly worse with objects of unseen categories when removed, and worse subtask prediction |
| Subtask prediction, HL ($$\pi_{0.5}$$) | Significantly worse without it |
| Verbal instructions, VI ($$\pi_{0.5}$$) | Significantly weaker high-level policy without it |
| More training homes, 3 to 104 ($$\pi_{0.5}$$) | Performance rises; at 104 it is similar to a model trained in the test homes |
| FAST tokens in training | Faster training than flow matching alone |
| Stop-gradient (KI) | Better instruction following |
| Pre-training ($$\pi_0$$) | Higher performance after fine-tuning, especially with little data |

## After SFT: reinforcement learning

### Why SFT is not enough

SFT imitates the demonstrations. This leaves three gaps:

- **It does not optimize success.** The loss treats an unimportant time step and the moment of insertion alike.
- **It does not learn from failures.** Small errors lead to states that the demonstrations do not contain.
- **Its speed is limited by the demonstrator.**

RL maximizes the expected return instead:

$$
J(\theta) = \mathbb{E}_{\pi_\theta}\Big[\textstyle\sum_t \gamma^t r_t\Big].
$$

The reward $$r_t$$ is usually sparse: 1 for success and 0 otherwise, or a cost of 1 per step until success. **SFT still comes first.** If the policy never succeeds, a sparse reward gives no signal. $$\pi_{\mathrm{RL}}$$ uses at least 40 demonstrations in LIBERO, so that every task has a nonzero success rate. EXPO-FT fine-tunes until about 40% success before RL starts.

### Why flow matching makes RL harder

Policy gradient methods such as PPO need the probability $$\log \pi_\theta(a \mid o)$$. A flow policy outputs an action by integrating a velocity over several steps, and this probability is not available in closed form at reasonable cost. Backpropagating a critic through all flow steps is expensive and can be unstable. The methods below avoid the problem in different places.

<figure style="margin: 24px 0;" id="figure-5">
  <img src="{{ '/assets/images/research-notes/pitrain-rlmap.webp' | relative_url }}" alt="Five places where RL can act: condition, weights, starting noise, output and training data.">
  <figcaption><small><strong>Figure 5.</strong> Five places where RL can change the behavior of a flow matching VLA, with the methods in this note.</small></figcaption>
</figure>

### 1. $$\boldsymbol{\pi_{\mathrm{RL}}}$$: make each flow step random {#pirl}

**Source:** Chen et al., $$\pi_{\mathrm{RL}}$$: *Online RL Fine-tuning for Flow-based Vision-Language-Action Models*, 2025. [Paper](https://arxiv.org/abs/2510.25889) · [Docs and code](https://rlinf.readthedocs.io/en/latest/rst_source/resources/publications/pi_rl.html)

Details: [PPO for VLA Policies](/notes/ppo-vla-pi0/).

- **Idea.** Add Gaussian noise to the flow steps. Each step then has a known density, and PPO can use it. In the Flow-Noise variant, with step size $$\delta$$ and a learned noise scale $$\sigma$$:

$$
A^{\tau+\delta} \sim \mathcal{N}\big(A^\tau + \delta\, v_\theta(A^\tau, \tau, o),\ \sigma^2(A^\tau, o)\big).
$$

- The Flow-SDE variant uses a fixed noise schedule and corrects the drift, so that the action distribution stays the same.
- **Trained:** the action expert (300M). The VLM is frozen, which works here probably because SFT has already adapted it to robot data. A critic estimates $$V(o)$$, from the VLM output for $$\pi_{0.5}$$ and from the expert for $$\pi_0$$.
- **Batch:** on-policy rollouts from 64 parallel simulators, minibatches of 2048 chunks. The reward of a chunk is the sum of its step rewards.
- **Effect:** large gains when SFT data is scarce (Figure 6). PPO is better than GRPO on LIBERO: 97.9% against 91.5% for $$\pi_{0.5}$$.

### 2. FPO: use the flow loss as a likelihood {#fpo}

**Source:** Lyu et al., *Reinforcement Fine-Tuning of Flow-Matching Policies for Vision-Language-Action Models*, 2025. [Paper](https://arxiv.org/abs/2510.09976)

- **Idea.** If the flow loss of an action falls, the action has become more likely. The loss difference between the old and new policy, standardized to $$z_t$$, replaces the PPO probability ratio: $$\rho_t = \exp(\beta z_t)$$.
- **Effect:** 87.2% on LIBERO on average with $$\pi_0$$. The paper's other baselines, except $$\pi_0$$-FAST (85.5%), reach at most 81.0%. The setup differs from $$\pi_{\mathrm{RL}}$$, so the numbers are not comparable.

### 3. Q-VGM: follow the critic's gradient locally {#qvgm}

**Source:** Wang et al., *Q-VGM: Q-Guided Value-Gradient Matching for Offline-to-Online RL of Flow-Matching VLA Policies*, 2026. [Paper](https://arxiv.org/abs/2606.08015)

- **Idea.** A critic $$Q(s, A)$$ scores a chunk. Its gradient with respect to the action gives a slightly better chunk. The expert learns a corrected velocity toward it, only at late flow steps and without backpropagation through the whole flow.
- **Trained:** the action expert of $$\pi_{0.5}$$, and a critic. It works offline on stored rollouts first, then online.
- **Effect:** LIBERO average from 84.6% to 90.7% offline (150 rollouts per suite) and 98.4% online. It needs 5.3 times fewer episodes than on-policy RL to reach 95%.

### 4. RECAP: tell the policy which actions were good {#recap}

**Source:** Physical Intelligence et al., $$\pi^*_{0.6}$$: *a VLA That Learns From Experience*, 2025. [Paper](https://arxiv.org/abs/2511.14759)

- **Idea.** Train a value function on all data. Compute the advantage of each chunk, with $$N = 50$$ steps of lookahead:

$$
A(o_t, a_t) = \sum_{t'=t}^{t+N-1} r_{t'} + V(o_{t+N}) - V(o_t).
$$

- If it exceeds a task threshold, the text "Advantage: positive" is added to the input, otherwise "Advantage: negative". The policy is trained by ordinary supervised learning on good and bad data. At test time the input is always "positive".
- **Trained:** the whole model ($$\pi_{0.6}$$, the successor of $$\pi_{0.5}$$). RECAP applies this **already in pre-training**, so it is offline RL from the first stage on.
- **Batch:** demonstrations, autonomous rollouts, and human corrections, all kept from every iteration. Corrections always count as positive. In fine-tuning, about 40% of the rollout data is labeled positive. The label is dropped for 30% of the examples. Each iteration restarts from the pre-trained checkpoint, to avoid drift.
- **Effect:** more than twice the throughput on diverse laundry and espresso, and about half the failures, compared with offline RL plus SFT. AWR and PPO on the same data were clearly worse in the paper's test.

### 5. DSRL: choose the starting noise {#dsrl}

**Source:** Wagenmaker et al., *Steering Your Diffusion Policy with Latent Space Reinforcement Learning*, 2025. [Paper](https://arxiv.org/abs/2506.15799) · [Code](https://github.com/ajwagen/dsrl)

- **Idea.** With a fixed network, the starting noise determines the action. A small actor learns which noise leads to success.
- **Trained:** only the small actor and critics. The VLA is a black box.
- **Effect on a real robot with $$\pi_0$$:** turning on a toaster from 5/20 to 18/20 after 80 episodes; putting a spoon on a plate from 15/20 to 19/20 after 65 episodes.
- **Limit:** it mostly selects among actions that the policy can already produce.

### 6. RL Token: a small actor on a compact feature {#rlt}

**Source:** Xu et al., *RL Token: Bootstrapping Online RL with Vision-Language-Action Models*, 2026. [Paper](https://arxiv.org/abs/2604.23073) · [Project](https://pi.website/research/rlt)

- **Idea.** An encoder compresses the VLA's features into one vector $$z_{rl}$$. A small actor receives $$z_{rl}$$, the state, and the chunk $$\tilde a$$ proposed by the VLA, and outputs a refined chunk. Its loss keeps it near the proposal:

$$
\mathcal{L}_\pi = \mathbb{E}\big[-Q(x, a) + \beta\, \| a - \tilde a \|^2\big].
$$

- **Trained:** two small networks with 2 or 3 layers. The VLA ($$\pi_{0.6}$$) is frozen.
- **Batch:** a replay buffer with VLA warm-up data, online rollouts, and optional human corrections.
- **Effect:** up to 3 times faster in the precise phase of four insertion and fastening tasks, with 15 minutes to 5 hours of robot data. One screw task improves from 20% to 65%.

### 7. EXPO-FT: edit, then pick the best {#expo}

**Source:** Dong et al., *EXPO-FT: Sample-Efficient Reinforcement Learning Finetuning for Vision-Language-Action Models*, 2026. [Paper](https://arxiv.org/abs/2605.25477) · [Project](https://pd-perry.github.io/expo-ft/)

- **Idea.** The VLA proposes $$N$$ chunks. A small policy adds a bounded edit $$\hat a$$ to each. The critic picks the best of all original and edited chunks.
- **Trained:** the edit policy and critic by RL. The VLA ($$\pi_{0.5}$$) is also updated, but only with a supervised loss, so no critic gradient passes through the flow.
- **Effect:** 30/30 on 8 real tasks after 19.1 minutes of online robot data on average. SFT alone reaches 20.5/30.

### 8. PLD: turn RL into better SFT data {#pld}

**Source:** Xiao et al., *Self-Improving Vision-Language-Action Models with Data Generation via Residual RL*, 2025. [Paper](https://arxiv.org/abs/2511.00091)

- **Idea.** Three steps. First, freeze the VLA and train a small residual policy per task with off-policy RL. Second, let the VLA start each episode and the RL expert take over, which records recoveries from states that the VLA really visits. Third, fine-tune the VLA on these episodes with SFT.
- **Trained:** in the end the VLA itself, with a plain supervised loss.
- **Effect:** $$\pi_0$$ on three LIBERO suites from 93.4% to 97.2%, without new human demonstrations. In a real cube task, the policy trained on this data succeeds in 30/30 trials, against 10/30 with the same number of human demonstrations.

### Other options

| Option | How it works | Evidence for $$\pi$$ models |
| --- | --- | --- |
| Filtered SFT | Keep only successful rollouts and repeat SFT | LIBERO, $$\pi_{0.5}$$: 84.6% to 85.1% offline, 90.3% online (Q-VGM paper) |
| Best-of-$$N$$ | Sample $$N$$ chunks, execute the one with the highest $$Q$$; no policy update | 84.6% to 86.5% (Q-VGM paper) |
| Interactive corrections (HG-DAgger) | A person takes over; SFT on the corrections | 22.1/30 against 20.5/30 for SFT (EXPO-FT paper) |
| Stronger conditioning (CFG) | Amplify "Advantage: positive" at test time | Used in RECAP with moderate strength, 1.5 to 2.5; higher values gave aggressive motion |
| RL in a world model | Rollouts in a learned video model instead of a robot ([WMPO](https://arxiv.org/abs/2511.09515)) | Tested on OpenVLA-OFT, not on a flow policy |
| RL on the text outputs | Subtask text and FAST tokens have exact probabilities, so PPO or GRPO applies directly | My inference; I did not find a test on $$\pi_{0.5}$$ |

## What RL improves, and what it does not

<figure style="margin: 24px 0;" id="figure-6">
  <img src="{{ '/assets/images/research-notes/pitrain-rlresults.webp' | relative_url }}" alt="Success rates of pi0.5 before and after RL on LIBERO and ManiSkill.">
  <figcaption><small><strong>Figure 6.</strong> $\pi_{0.5}$ before and after RL, from Tables 3 and 4 of the $\pi_{\mathrm{RL}}$ paper. LIBERO: 500 evaluation episodes per suite; the few-shot SFT policy saw 40 demonstrations. The paper's tables give no error bars.</small></figcaption>
</figure>

| Effect | Evidence |
| --- | --- |
| **Fewer demonstrations** | 40 demonstrations plus RL reach 98.3% on LIBERO, SFT on all demonstrations 96.9% |
| **Long tasks** | LIBERO-10 from 43.9% to 94.0% |
| **Precision and speed** | RL Token: up to 3 times faster. RECAP: throughput rises even where success was already near its maximum |
| **Recovery** | PLD and RECAP train on states that the policy reaches after its own mistakes |
| **Removing one failure** | RECAP: 97% success under a strict criterion that the SFT policy often failed |
| **Robustness** | ManiSkill, out of distribution: visual 40.2% to 69.9%, execution 22.4% to 54.9% |

**Limits.**

- **New goals stay hard.** Under semantic changes, success rises only to 35.5%. The $$\pi_{\mathrm{RL}}$$ authors conclude that RL does not generalize well to new task goals. That ability probably has to come from pre-training.
- **Small gains at the top.** Where SFT with full data already succeeds, as on LIBERO-Object (98.2%), little is left to gain.
- **On-policy RL needs many episodes.** This is acceptable in simulation. On a robot, off-policy methods with a small trained part are more practical.
- **Real robots need rewards, resets, and supervision.** RECAP, RL Token, and EXPO-FT all rely on people for part of this.
- **Other tasks can get worse.** RL on one task changes the shared weights. Most papers here do not measure the loss on other tasks.

## Which method for which situation

This is my recommendation from the results above, not a tested comparison.

| Situation | First choice |
| --- | --- |
| Simulator available, many parallel environments | $$\pi_{\mathrm{RL}}$$ with PPO; Q-VGM if episodes are expensive |
| Only stored rollouts, no new interaction | Q-VGM offline or RECAP-style conditioning |
| Real robot, precise and short task | RL Token or EXPO-FT |
| Real robot, long task, large team | RECAP |
| No access to the VLA weights | DSRL |
| One policy for many tasks | PLD: train experts, then distill |

A practical order for one task:

1. Run SFT until the policy sometimes succeeds. Record the success rate over enough episodes.
2. Collect rollouts and label them. Check whether failures come from precision, speed, or a wrong goal. RL helps with the first two.
3. Try the inexpensive options first: filtered SFT and best-of-$$N$$. They also test whether the critic is useful.
4. Run RL with a limit on how far the policy may move from the SFT policy.
5. Evaluate on fixed initial states, on shifted conditions, and on tasks that were not trained with RL.

## What this note did not check

- I did not run any training or evaluation. All success rates come from the papers, and setups differ between papers.
- Batch composition of the original $$\pi_0$$ and $$\pi_{0.5}$$ training is not public.
- The token counts use one episode per LIBERO task.
- The RL field moves fast. The list covers methods tested on $$\pi_0$$, $$\pi_{0.5}$$, or $$\pi_{0.6}$$ that I read, and it is not complete.

## References and reproducibility

- Papers and code: see the source line of each item. FAST: [Pertsch et al., 2025](https://arxiv.org/abs/2501.09747). WMPO: [Zhu et al., 2025](https://arxiv.org/abs/2511.09515).
- OpenPI commit `215abfb217dbac7d5f1273282331b9b1866c0479`: [`config.py`](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/training/config.py), [`data_loader.py`](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/training/data_loader.py), [`tokenizer.py`](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/tokenizer.py), [`pi0.py`](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/pi0.py)
- Data for Figure 4: [`physical-intelligence/libero`](https://huggingface.co/datasets/physical-intelligence/libero) (1,693 episodes), the [FAST tokenizer](https://huggingface.co/physical-intelligence/fast), and the normalization statistics of `pi05_libero`.
- RECAP threshold: Appendix F says that about 30% of the demonstration data is positive in pre-training. The main text describes the threshold as the 30th percentile of the values. This note uses only the fine-tuning number.
- Plot style and palette: [figures4papers](https://github.com/ChenLiu-1996/figures4papers) (CC BY-NC 4.0). The drawing code is new. Lettering: Nanum Pen for schematics, NanumSquare for plots, LaTeX for symbols.
