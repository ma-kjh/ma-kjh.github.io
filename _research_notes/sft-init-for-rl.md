---
layout: research-notes
title: "SFT Policies as Initializations for RL"
subtitle: "Success rate, action coverage, and how to choose a checkpoint"
note_authors:
  - name: "Jeonghyeon Kim"
    url: "https://ma-kjh.github.io/"
date: 2026-12-27
kind: "Research Note"
topic: "VLA"
math: true
summary: "What makes a supervised policy a good initialization for reinforcement learning: evidence from robot policies and language models, metrics, and an open experiment for VLA policies."
tags: ["VLA", "SFT", "Reinforcement Learning", "Initialization", "Exploration"]
permalink: /notes/sft-init-for-rl/
---

A vision-language-action (VLA) policy takes camera images, a robot state, and a language instruction as input and outputs robot actions. It is usually adapted to a task in two stages. Supervised fine-tuning (SFT), also called behavioral cloning (BC), produces a policy $$\pi_{\text{SFT}}$$ from demonstrations. Reinforcement learning (RL) then starts from it and produces $$\pi_{\text{RL}}$$.

This note asks which $$\pi_{\text{SFT}}$$ gives the best result **after** RL. For a policy $$\pi$$, let $$J(\pi)$$ be its success rate. Two quantities are easy to confuse:

- **Performance before RL:** $$J(\pi_{\text{SFT}})$$. SFT checkpoints are normally selected by this value.
- **Value as an initialization:** $$J(\pi_{\text{RL}})$$ after a fixed RL budget, starting from $$\pi_{\text{SFT}}$$.

**Short answer.** The success rate before RL is not a sufficient criterion. The studies below point to three conditions:

1. The policy sometimes succeeds, so that the reward carries a signal.
2. It gives some probability to good actions beyond its most frequent one. This is called **coverage**.
3. Its failures are not too varied. Random noise adds coverage but also adds new failures.

<figure style="margin: 24px 0;" id="figure-1">
  <img src="{{ '/assets/images/research-notes/sftinit-concept.webp' | relative_url }}" alt="Three action distributions: too narrow, useful spread that covers high-value actions, and noise everywhere.">
  <figcaption><small><strong>Figure 1.</strong> Three possible action distributions of an SFT policy in one state. This is an illustration, not data. The green band marks the actions that lead to success.</small></figcaption>
</figure>

## The studies {#the-studies}

| Study | Domain | What it contributes |
| --- | --- | --- |
| PostBC (Dec 2025, ICML 2026) | Robot policies | Theory of coverage, and an SFT method that adds it |
| TMRL (May 2026) | Robot policies, including the VLA $$\pi_0$$ | Coverage from noisy inputs, controlled by the RL policy |
| DICE-RL (Mar 2026) | Robot policies | Metrics that compare SFT checkpoints |
| Quagmires (Oct 2025, ICLR 2026) | Language models | Predictors of the result after RL |
| SFT Overtraining (Jun 2026, workshop) | Language models | A mechanism, and a case where it does not apply |

I chose studies that vary the SFT stage and measure the result after RL. There are only a few for robots, so I include language models, where the question has been tested at larger scale. Whether those results transfer to continuous robot actions is not established.

## 1. PostBC: SFT can remove the actions that RL needs {#postbc-sft-can-remove-the-actions-that-rl-needs}

**Source:** Wagenmaker et al., *Posterior Behavioral Cloning: Pretraining BC Policies for Efficient RL Finetuning*, 2025. [Paper](https://arxiv.org/abs/2512.16911) · [ICML 2026](https://icml.cc/virtual/2026/poster/65049)

**Problem.** Most RL fine-tuning methods collect data by running the current policy. An action that the policy never samples is never evaluated. The paper defines **demonstrator action coverage** with parameter $$\gamma > 0$$ as

$$
\pi(a \mid s) \ge \gamma\, \pi^{\beta}(a \mid s) \quad \text{for all } s, a,
$$

where $$\pi^\beta$$ is the demonstrator. With a small $$\gamma$$, about $$1/\gamma$$ times more samples are needed to see an action of the demonstrator. For small datasets, the authors prove that standard BC can fail to cover these actions. In some problems, no amount of rollouts from that policy then recovers the demonstrator’s performance.

**Method.** Uniform noise gives coverage but lowers performance. PostBC adds noise only where the data leave the action uncertain:

1. Train an ensemble of action predictors on resampled versions of the dataset.
2. Compute the covariance $$\mathrm{cov}(s)$$ of their predictions in each state.
3. Train the generative policy on perturbed targets, $$a + \alpha w$$ with $$w \sim \mathcal{N}(0, \mathrm{cov}(s))$$.

This is still supervised learning. It needs no reward.

<figure style="margin: 24px 0;" id="figure-2">
  <img src="{{ '/assets/images/research-notes/sftinit-postbc.webp' | relative_url }}" alt="Success rates before and after RL for BC, BC with uniform noise, and PostBC on three Robomimic tasks and LIBERO.">
  <figcaption><small><strong>Figure 2.</strong> Similar policies before RL, different results after it. Best-of-N learns a value function from 2,000 rollouts and executes the best of N sampled actions. LIBERO is the mean of 16 tasks. Error bars show one standard error. Data from Tables 1 and 2 of the paper.</small></figcaption>
</figure>

**Results.** On LIBERO, BC and PostBC start at 22.2% and 23.5%. After Best-of-N, they reach 36.3% and 63.4%. The effect depends on the task: on Square, the difference is small (54.4% against 56.8%). PostBC also needs about half as many samples as BC to reach 75% success in some Robomimic settings with DSRL and DPPO, two other RL methods. On a real robot with 10 demonstrations, “put corn in pot” improves from 3 to 5 of 20 with BC and from 7 to 13 of 20 with PostBC.

**Where the benefit comes from.** On the Lift task, the authors exchanged the policies used for collecting data and for acting at test time. Acting with PostBC mattered (82.7% with BC data), and collecting with PostBC did not help by itself (29.4% with BC at test time). In this experiment, the benefit is a wider choice of actions for the value function, not better exploration data.

**Limits.** Coverage is necessary in some problems but does not guarantee efficient RL. The policies are diffusion policies trained by the authors, not large pretrained VLAs.

## 2. TMRL: coverage from noisy inputs {#tmrl-coverage-from-noisy-inputs}

**Source:** Hong et al., *TMRL: Diffusion Timestep-Modulated Pretraining Enables Exploration for Efficient Policy Finetuning*, 2026. [Paper](https://arxiv.org/abs/2605.12236) · [Project](https://weirdlabuw.github.io/tmrl/)

**Problem.** Independent noise on actions can make the motion incoherent. A fixed amount of noise is also unsuitable for a whole episode: a wide search helps when approaching an object, and precision is needed later.

**Method.** The noise is added to the policy input $$c$$, called the context, during SFT:

$$
\tilde c \sim q_\sigma(\tilde c \mid c), \qquad \min_\theta\; \mathbb{E}\big[\ell(\theta;\, a, \tilde c, \sigma)\big].
$$

The policy also receives the noise level $$\sigma$$. With $$\sigma = 0$$ it is an ordinary conditional policy $$p(a \mid c)$$. With large $$\sigma$$ it approaches $$p(a)$$, the actions that occur anywhere in the dataset. It can therefore reuse complete, coherent action sequences from other situations. During RL, a small policy chooses $$\sigma$$ in every step, together with the initial noise of the generative policy. For $$\pi_0$$, the noise is added to the VLM embeddings.

**Results.** The tests use tasks outside the training data. On a cube manipulation task in simulation, BC and PostBC never succeed in any of the $$K$$ attempts, while the TMRL pretraining does. The paper reports near-perfect success after RL on three real tasks with $$\pi_0$$, within about one hour of experiment time, while DSRL fails to learn them.

**Relation to PostBC.** The authors find that PostBC performs very similarly to DSRL on standard BC in their two OGBench tasks. This does not contradict the PostBC paper, which mainly tests tasks from the training data. It suggests that coverage of the demonstrator is not enough when the new task needs actions from other situations.

**Limits.** A wider distribution can produce unsafe motions. The authors recommend a safety filter or a world model.

## 3. DICE-RL: measuring a checkpoint before RL {#dice-rl-measuring-a-checkpoint-before-rl}

**Source:** Sun and Song, *From Prior to Pro: Efficient Skill Mastery via Distribution Contractive RL Finetuning*, 2026. [Paper](https://arxiv.org/abs/2603.10263) · [Project](https://zhanyisun.github.io/dice.rl.2026/)

**View of RL.** The paper describes RL as contraction: SFT provides a broad distribution, and RL moves probability to the actions with high value. A frozen SFT policy proposes actions, and a small residual network corrects them.

**Metrics.** For states $$s$$ from the demonstrations, sample actions from the SFT policy and evaluate them with a critic $$Q$$. An action is good if $$Q(s,a) \ge \alpha\, \hat G(s)$$, where $$\hat G(s)$$ is the return of the demonstration from that state.

- **GoodCov:** the fraction of sampled actions that are good. Higher is better.
- **BadEnt:** the entropy of the bad actions. Lower is better, because similar failures can be corrected by one small change.

<figure style="margin: 24px 0;" id="figure-3">
  <img src="{{ '/assets/images/research-notes/sftinit-dicerl.webp' | relative_url }}" alt="GoodCov peaks at an intermediate number of SFT epochs, and BadEnt decreases with more epochs.">
  <figcaption><small><strong>Figure 3.</strong> Five SFT checkpoints on the Tool Hang task. The shaded checkpoints had the best final success after RL, which I read from the curves in Figure 4 of the paper. The vertical axes do not start at zero. Data from the table in that figure.</small></figcaption>
</figure>

**Results.**

- **Training length:** intermediate checkpoints are best. Longer SFT lowers BadEnt but also removes good actions.
- **Demonstration quality:** on the Transport task, data from several operators of mixed skill give a better policy before RL than data from skilled operators, about 43% against 30%. After RL the order is reversed, about 80% against 90% (my reading of Figure 3 in the paper). The mixed data have higher GoodCov (0.248 against 0.217) but also higher BadEnt (0.279 against 0.244).
- **Number of demonstrations:** from 50 to 150 demonstrations on Transport, more data improve RL.

**Limits.** The metrics need a critic, so they are not free. They are compared with the outcome on a few checkpoints and tasks, without a statistical test. The metrics can also conflict, and the paper gives no rule for combining them.

## 4. Language models: the best SFT score can mislead {#language-models-the-best-sft-score-can-mislead}

**Source:** Kang et al., *Quagmires in SFT-RL Post-Training: When High SFT Scores Mislead and What to Use Instead*, 2025 (ICLR 2026). [Paper](https://arxiv.org/abs/2510.01624) · [OpenReview](https://openreview.net/forum?id=uLM3BfKo19)

**Source:** Aphale and Liu, *SFT Overtraining Predicts Rank Inversion via Entropy Collapse Under RLVR*, 2026 (ICML 2026 workshop). [Paper](https://arxiv.org/abs/2606.18487) · [Code](https://github.com/siddharthaphale/entropy-collapse-rlvr)

**pass@k** is the probability that at least one of $$k$$ sampled answers is correct. pass@1 is the ordinary success rate.

<figure style="margin: 24px 0;" id="figure-4">
  <img src="{{ '/assets/images/research-notes/sftinit-llm.webp' | relative_url }}" alt="With more SFT, pass at 1 rises for two models, but the result after RL falls for Qwen and stays flat for DeepSeek; rank correlations of three predictors.">
  <figcaption><small><strong>Figure 4.</strong> (a, b) More SFT raises pass@1 before RL in both models. After RL, the result falls for Qwen 3B and changes little for DeepSeek 6.7B. Means of three seeds; the axis of (b) starts at 0.4. Data from Table 1 of Aphale and Liu. (c) Spearman correlation between each predictor and the result after RL. Data from Table 1 of Kang et al.</small></figcaption>
</figure>

**Predictors.** Kang et al. compare SFT runs that differ in data size and epochs. pass@64 and the loss on held-out examples predict the order after RL better than pass@1 (0.90 to 0.95 against 0.75 and 0.78). pass@1 is still positively correlated. It is an incomplete criterion, not a useless one. The second study limits this result: its Qwen checkpoints had almost the same pass@64 before RL (0.897 to 0.932) but very different results after it. A very large $$k$$ measures whether a solution exists at all, not how often it is sampled.

**Mechanism.** GRPO, an RL algorithm without a critic, compares $$g$$ answers to the same question. With a binary reward and success probability $$p$$, the expected variance of the advantage within a group is

$$
\mathbb{E}[\sigma^2] = p(1-p)\,\frac{g-1}{g}.
$$

If all answers in a group are wrong, or all are correct, the group gives no learning signal. For $$g = 8$$, more than half of the groups are of this kind when $$p$$ is below 0.083. In the Qwen model, long SFT reduces the entropy of the answers, and $$p$$ falls below this value early in RL. DeepSeek starts far above it, and no inversion occurs.

**An important negative result.** Adding entropy afterwards did not help. SFT with label smoothing raised pass@1 to 0.600 but gave the worst result after RL (0.214, one seed). High entropy alone is therefore not the goal.

## What RL does to diversity {#what-rl-does-to-diversity}

**Source:** Li et al., *Many Ways to Succeed: Diversity-Driven RL Fine-Tuning for VLA Generalization*, 2026. [Paper](https://arxiv.org/abs/2610.09943)

This study measures $$\pi_0$$ and $$\pi_{0.5}$$ during RL. It does not compare SFT initializations, but it provides two relevant observations.

- Over all rollouts, trajectories become more similar during RL. Among **successful** rollouts, they become more different. Diversity must therefore be measured separately for successes.
- With one attempt, the SFT policy succeeds far less often than the RL policy. With many attempts, the gap narrows. Many solutions are already present in the SFT policy but are rarely sampled.

The authors add a reward for diverse successes. The average success rate under changed conditions rises from 48.1% to 53.4% for $$\pi_0$$ and from 71.1% to 73.1% for $$\pi_{0.5}$$.

## Success rate and diversity {#success-rate-and-diversity}

The studies do not support choosing one over the other.

| Claim | Evidence | Strength |
| --- | --- | --- |
| Equal success before RL can lead to different results after RL | PostBC | Controlled comparison, several seeds, three RL methods |
| A higher success rate before RL can lead to a worse result | DICE-RL (Transport), both language-model studies | Shown in several settings, but not in all |
| Longer SFT eventually harms RL | DICE-RL (one task), both language-model studies | Consistent direction; DeepSeek is an exception |
| Uniform noise is a weaker solution | PostBC, and the label-smoothing test | Moderate. Uniform noise still improved on BC in some tasks |
| Varied failures harm RL | DICE-RL | Correlation on few cases |

My reading: the useful quantity is **diversity among good actions**, not total entropy. pass@k captures part of it, because a policy that repeats the same failure does not gain from more attempts. It does not show how different the successes are.

## Practical recommendations {#practical-recommendations}

These follow from the results above. I have not tested them on a VLA.

1. **Save several SFT checkpoints**, not only the last one or the one with the best success rate.
2. **Run each checkpoint $$n$$ times from the same initial state**, with sampling enabled, and compute pass@k. With $$c$$ successes in $$n$$ trials,
   
   $$
   \text{pass@}k = 1 - \binom{n-c}{k}\Big/\binom{n}{k}.
   $$
3. **Compare the whole curve of pass@k**, for example for $$k = 1, 4, 8$$, among checkpoints with a nonzero success rate. A single large $$k$$ can hide differences. Use the held-out action loss as an inexpensive second check.
4. **Inspect the failures.** Few recurring failure types are easier for RL than many unrelated ones.
5. **Compare with a deterministic policy.** A policy with L1 regression, such as OpenVLA-OFT, outputs one action per observation. For such a policy, repeated trials from one state vary only through the environment, so RL needs an added source of variation.

In simulation this is cheap. On a real robot, 5 checkpoints × 10 initial states × 8 trials are already 400 episodes, more than the online data of some RL methods. A cheaper predictor for real robots is missing.

## An open experiment for VLA policies {#an-open-experiment-for-vla-policies}

I did not find a study that varies the diversity of a large pretrained VLA while holding its success rate before RL constant. My search was not exhaustive. A direct test could look like this:

| Element | Proposal |
| --- | --- |
| Base model | $$\pi_{0.5}$$, one simulator with a success signal, such as LIBERO |
| Initial policies | SFT with different epochs, numbers of demonstrations, operators, and with PostBC or input noise |
| Matching | Pairs with equal success rate before RL and different pass@k |
| RL methods | One that updates the VLA ($$\pi_{\text{RL}}$$ or EXPO-FT) and one that keeps it frozen (DSRL or RL Token) |
| Outcome | Success after a fixed budget, samples needed to reach a threshold, and success under changed conditions |
| Prediction to test | Diversity matters more when the VLA is frozen, because RL can then choose only near or within its proposals |

The last row is my hypothesis. The main risk is confounding: epochs and datasets change several properties of a policy at once. PostBC is useful here because it changes the spread with little effect on the success rate.

## References and reproducibility {#references-and-reproducibility}

- I read the methods and main results of PostBC, TMRL, DICE-RL, Quagmires, SFT Overtraining, and DRIVE in the arXiv full texts.
- Figures 2 to 4 are redrawn from tables. Values marked as my reading come from plots and are approximate. I did not run any code.
- Related, abstract only: [PEAR](https://arxiv.org/abs/2602.01058) reweights the SFT loss of language models to prepare them for RL, and also reports that stronger SFT checkpoints can end up weaker.
- RL methods mentioned: [$$\pi_{\text{RL}}$$](https://arxiv.org/abs/2510.25889), [EXPO-FT](https://arxiv.org/abs/2605.25477), [RL Token](https://arxiv.org/abs/2604.23073), and [DSRL](https://arxiv.org/abs/2506.15799).
- Work from the last weeks of 2026 may be missing.
- Plot style and palette: [figures4papers](https://github.com/ChenLiu-1996/figures4papers) (CC BY-NC 4.0). The drawing code is new.
