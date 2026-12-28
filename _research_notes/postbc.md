---
layout: research-notes
title: "PostBC: Behavioral Cloning That Keeps Its Uncertainty"
subtitle: "Posterior Behavioral Cloning: Pretraining BC Policies for Efficient RL Finetuning"
note_authors:
  - name: "Jeonghyeon Kim"
    url: "https://ma-kjh.github.io/"
date: 2026-12-28
kind: "Research Note"
topic: "VLA"
math: true
summary: "PostBC adds noise to demonstrated actions only where the data leave the demonstrator uncertain. The theory of action coverage, the algorithm, the results after RL, and what the experiments do not show."
tags: ["VLA", "SFT", "Behavioral Cloning", "Reinforcement Learning", "Exploration"]
permalink: /notes/postbc/
---

A robot policy $$\pi(a \mid s)$$ takes a state or observation $$s$$ as input and outputs a distribution over actions $$a$$. **Behavioral cloning (BC)** trains it by supervised learning on demonstrations, so that it reproduces the demonstrated actions. For large models, the same step is called supervised fine-tuning (SFT). Reinforcement learning (RL) can then improve the policy with a success reward.

**PostBC** (posterior behavioral cloning) changes only the first step. It does not reproduce the observed actions exactly. It models what the demonstrator **might** do, given limited data. The result is a wide action distribution where data are scarce and a narrow one where data are plentiful.

**Main result.** On 16 LIBERO tasks, BC and PostBC start at similar success rates, 22.2% and 23.5%. After the same RL method, they reach 36.3% and 63.4%.

**Source:** Wagenmaker, Dong, Tsao, Finn, Levine, *Posterior Behavioral Cloning: Pretraining BC Policies for Efficient RL Finetuning*, ICML 2026. [Paper](https://arxiv.org/abs/2512.16911) · [Proceedings](https://proceedings.mlr.press/v306/wagenmaker26a.html). I found no code release (checked on 28 December 2026).

**Relation to another note.** [SFT Policies as Initializations for RL](/notes/sft-init-for-rl/) compares PostBC with other studies in one section. This note covers the paper itself.

## The problem {#the-problem}

### Demonstrator action coverage {#demonstrator-action-coverage}

Most RL methods for fine-tuning collect data by running the current policy. An action that the policy never samples is never tried, so RL cannot learn that it is good. The paper turns this into a definition. Let $$\pi^\beta$$ be the demonstrator. A policy $$\pi$$ has **demonstrator action coverage** with parameter $$\gamma > 0$$ if

$$
\pi(a \mid s) \ge \gamma\, \pi^\beta(a \mid s) \quad \text{for all } s, a.
$$

The parameter has a direct meaning. The policy needs about $$1/\gamma$$ times more samples than the demonstrator to produce a given action of the demonstrator.

### An example with one state {#an-example-with-one-state}

Take one state and three actions. The demonstrator chooses them with probabilities 0.8, 0.2, and 0. With only two demonstrations, both show action 1 in 64% of the cases ($$0.8^2 = 0.64$$). BC then gives action 2 a probability of exactly 0.

<figure style="margin: 24px 0;" id="figure-1">
  <img src="{{ '/assets/images/research-notes/postbc-tabular.webp' | relative_url }}" alt="Action probabilities of BC, BC with uniform noise, and the posterior policy with 2 and with 100 observations.">
  <figcaption><small><strong>Figure 1.</strong> Action probabilities in an invented example, computed with the formulas below. (a) Two observations, both of action 1. (b) 100 observations with counts 80, 20, and 0. Uniform noise replaces 10% of the actions by random ones.</small></figcaption>
</figure>

- **BC** loses action 2 when data are scarce.
- **Uniform noise** keeps action 2, but with a probability of only 0.03. It also adds the same noise when 100 observations have made it unnecessary.
- **The posterior** gives action 2 a probability of 0.20 with two observations and is close to BC with 100. The price is visible too: with two observations, it also gives 0.20 to action 3, which the demonstrator never uses.

## Theory {#theory}

The theory assumes finite sets of $$S$$ states and $$A$$ actions, episodes of $$H$$ steps, and $$T$$ demonstrations. Let $$T(s,a)$$ be how often action $$a$$ was demonstrated in state $$s$$, and $$T(s)$$ how often the state occurs. I omit the time step of the paper's notation.

**BC** uses the observed frequencies. The **posterior demonstrator policy** averages over all demonstrators that are consistent with the data, starting from a uniform prior:

$$
\pi_{\text{BC}}(a \mid s) = \frac{T(s,a)}{T(s)}, \qquad \pi_{\text{post}}(a \mid s) = \frac{T(s,a) + 1}{T(s) + A}.
$$

In states without data, both are uniform. The theoretical version of PostBC is a mixture of the two, $$(1-\alpha)\,\pi_{\text{BC}} + \alpha\,\pi_{\text{post}}$$, with a small $$\alpha$$ and slight regularization.

| Policy | Performance before RL | Coverage $$\gamma$$ |
| --- | --- | --- |
| BC | Optimal up to logarithmic factors | Can be 0 |
| BC with uniform noise | Same rate only if the noise is very small | About $$\tfrac{1}{A} \cdot \tfrac{H^2 S \log T}{T}$$, which shrinks as $$T$$ grows |
| PostBC mixture | Same rate as BC | About $$\tfrac{1}{A+H}$$ for the less likely actions |

- **BC can fail completely** (Proposition 2). There are problems in which, with probability at least 1/2, no number of rollouts of the BC policy recovers the demonstrator's performance.
- **PostBC is close to the best possible** (Theorem 2). No method that keeps the performance of BC can guarantee a $$\gamma$$ much larger than $$1/A$$.

**Why the added noise costs little.** Where data are scarce, the BC policy may already be wrong, so extra variety hardly makes it worse. Where data are plentiful, the posterior adds almost no noise.

**What the theory does not say.** Coverage is necessary in some problems. It is not sufficient for efficient RL, and the authors list this as an open question.

## Method for continuous actions {#method-for-continuous-actions}

Robot actions are continuous, and a state is rarely seen twice, so counting is impossible. The paper replaces counts by the disagreement of an ensemble.

### Where the idea comes from {#where-the-idea-comes-from}

Suppose the demonstrator is Gaussian with unknown mean, known variance $$\sigma^2$$, and a standard normal prior on the mean. After $$T$$ observations of the same state, sampling from the posterior policy means sampling from the BC policy and adding noise with variance

$$
\frac{\sigma^2}{\sigma^2 + T}.
$$

With $$\sigma^2 = 1$$, this is 0.5 after one observation, 0.09 after ten, and 0.01 after one hundred. The authors also prove that, in this setting, fitting predictors to randomly perturbed copies of the data gives samples from the posterior of the mean. The ensemble generalizes this step.

### Algorithm {#algorithm}

<figure style="margin: 24px 0;" id="figure-2">
  <img src="{{ '/assets/images/research-notes/postbc-method.webp' | relative_url }}" alt="Demonstrations train an ensemble; its disagreement sets the noise added to the action targets of the policy.">
  <figcaption><small><strong>Figure 2.</strong> PostBC for continuous actions. Points, arrows, and curves are illustrations, not data.</small></figcaption>
</figure>

1. **Resample.** Create $$K$$ versions of the dataset by drawing with replacement (bootstrap), from whole trajectories or from single state-action pairs.
2. **Train an ensemble.** Fit one simple action predictor $$f_\ell$$ to each version by regression.
3. **Measure disagreement.** Compute the covariance $$\mathrm{cov}(s)$$ of the $$K$$ predictions in each state.
4. **Train the policy.** For each training pair $$(s,a)$$, draw $$w \sim \mathcal{N}(0, \mathrm{cov}(s))$$ and train the generative policy on the target $$a + \alpha w$$.
5. **Run RL** from this policy with any method.

Steps 1 to 4 are supervised learning. They need no reward and no robot rollouts. The noise is part of the training targets, so the final policy runs like a normal BC policy and does not need the ensemble.

Two details matter for an implementation:

- **The two uses of $$\alpha$$ differ.** In the theory, $$\alpha$$ is a mixture probability below 1. In the algorithm, it scales the noise, with values from 0.25 to 4 in the experiments. The authors treat the second as a practical counterpart of the first.
- **The scale of the covariance.** Algorithm 1 is printed with a sum over the ensemble and no division by $$K$$. Read literally, the noise would grow with the ensemble size. A reimplementation should fix the convention first and then tune $$\alpha$$.

## Experiments {#experiments}

### Setup {#setup}

| | Robomimic | LIBERO | Real robot |
| --- | --- | --- | --- |
| Tasks | Lift, Can, Square | 16 tasks from 3 kitchen scenes | 2 tasks on a WidowX arm |
| Input | State | Images and language | Images |
| Policy | One per task | One for all tasks | One, trained on 1 task |
| Demonstrations | 5 to 300 per task | 25 per task | 10 |
| Ensemble size $$K$$ | 10 or 100 | 5 | 10 |

All policies are diffusion policies trained by the authors. The number of demonstrations was limited on purpose, to leave room for improvement by RL.

**RL methods.** DSRL learns which input noise to feed into a frozen diffusion policy. DPPO updates the weights of the policy with PPO. **Best-of-N** runs the initial policy, learns a value function from these rollouts, and then executes the best of $$N$$ sampled actions.

**Baselines.** Standard BC, and **σ-BC**, which adds the same amount of noise in every state.

### Before and after RL {#before-and-after-rl}

<figure style="margin: 24px 0;" id="figure-3">
  <img src="{{ '/assets/images/research-notes/postbc-results.webp' | relative_url }}" alt="Success rates before RL and after Best-of-N for three training methods, and an exchange of policies on the Lift task.">
  <figcaption><small><strong>Figure 3.</strong> (a) Success rates before RL. (b) After Best-of-N with 2,000 rollouts. LIBERO is the mean of 16 tasks. (c) Best-of-N on Lift with different policies for collecting data and for acting at test time. Error bars show one standard error. Data from Tables 1, 2, and 4 of the paper.</small></figcaption>
</figure>

- **Before RL, the three methods are similar** (Figure 3a). The noise of PostBC does not lower the success rate.
- **The gain after RL is largest on LIBERO:** 63.4% against 36.3% with BC and 47.6% with σ-BC.
- **The gain can be small.** On Square, PostBC reaches 56.8% and BC 54.4%, within the error bars. These Can and Square policies were trained on 300 demonstrations.
- **σ-BC is a useful baseline.** It is better than BC on Lift, Can, and LIBERO, although it ignores the state.

### Other RL methods {#other-rl-methods}

The paper shows these results as learning curves only, so I give the direction.

- **DSRL on Robomimic** (5, 10, and 30 demonstrations). Large gain on Square. On Lift and Can, all methods reach a similar level in the end, and PostBC needs about half as many samples as BC to reach 75%.
- **DSRL on LIBERO.** PostBC is best on six of the seven tasks. On task 15 it stays near zero, while BC reaches a low but higher success rate.
- **DPPO.** About half as many samples on Square, almost no difference on Lift and Can.

### More data removes the advantage {#more-data-removes-the-advantage}

With DSRL on Square, the authors vary the number of demonstrations. PostBC is much better with 30. With 50, BC and σ-BC perform as well as PostBC. This fits the theory: with enough data the uncertainty is small, and PostBC becomes BC.

### Real robot {#real-robot}

Best-of-N with 100 rollouts, 20 test trials for each entry:

| Task | BC before | PostBC before | BC after | PostBC after |
| --- | ---: | ---: | ---: | ---: |
| Put corn in pot | 3/20 | 7/20 | 5/20 | **13/20** |
| Pick up banana (not demonstrated) | 2/20 | 4/20 | 10/20 | **16/20** |

I compared BC and PostBC after RL with Fisher's exact test: $$p = 0.03$$ for the corn task and $$p = 0.10$$ for the banana task. The direction is consistent, but 20 trials are few.

### Where the benefit comes from {#where-the-benefit-comes-from}

PostBC could help in two ways: it could collect better data, or it could offer better actions to choose from. For Best-of-N on Lift, the authors separate the two by exchanging policies (Figure 3c).

- **Acting with PostBC is what helps.** The success rate is 82.7% with data collected by BC and 81.3% with data collected by PostBC.
- **Collecting with PostBC does not help by itself.** With BC at test time, it gives only 29.4%, less than half of the 68.1% with BC data.

One possible reason is that the value function was learned on a different action distribution from the one it has to judge. This is my interpretation; the paper does not test it. The result holds for one task and one RL method. In DSRL and DPPO, the same policy collects data and acts, so the two effects cannot be separated.

### Hyperparameters {#hyperparameters}

On Lift with DSRL, an ensemble of 100 works best, and other sizes work as long as they are not very small or very large. A noise weight $$\alpha$$ that is too large lowers the success rate both before and after RL. The authors recommend $$\alpha = 1$$ as a start.

## Limits of the evidence {#limits-of-the-evidence}

1. **The setting has little data by design.** The experiments use 5 to 30 demonstrations per task, except for Best-of-N on Robomimic with 20 to 300. The advantage disappears with 50 demonstrations on Square.
2. **Best-of-N can be worse than no RL.** On Lift, BC falls from 71.0% before RL to 68.1% after it. Part of the gap between BC and PostBC there comes from this drop.
3. **Settings are tuned for each method.** The paper reports the best result of a sweep for each method. For Lift, PostBC uses different $$K$$ and $$\alpha$$ for 1,000 and 2,000 rollouts. On a new task without such a sweep, the gain may be smaller.
4. **The number of runs is unclear for LIBERO.** The main text says 3 seeds; the appendix says 2 pretraining runs for Best-of-N.
5. **Disagreement is only an approximation of the posterior.** The proof covers the Gaussian case. Whether an ensemble of 5 image networks estimates the uncertainty well is not measured.
6. **No test on large pretrained models.** The policies are small and trained by the authors from the demonstrations.

## What this means for VLA policies {#what-this-means-for-vla-policies}

This section is my inference. The paper does not test a vision-language-action (VLA) model.

- **The change to the training is small.** A flow matching VLA is trained on action targets, so targets of the form $$a + \alpha w$$ can be used without a new loss.
- **The ensemble is the difficult part.** Training several large models is too expensive. Small prediction heads on frozen VLA features are an option. The LIBERO experiment used 3-layer heads with the same type of image encoder as the policy.
- **Noise on action chunks needs care.** Independent noise at each step of a chunk gives jerky motion. Noise that uses the full covariance over the chunk keeps the steps consistent.
- **It covers uncertainty, not new skills.** The noise widens the distribution around demonstrated actions. It does not create a behavior such as a second grasp after a miss. For that, the data must change; see [SCORE](/notes/score-demonstrations/).
- **Other work points in the opposite direction.** For language models, [PEAR](https://arxiv.org/abs/2602.01058) lowers the weight of data that the current model would not produce. PostBC widens the policy instead. Which is better probably depends on whether the initial policy is too narrow or its data are too different from it.

## Practical recommendations {#practical-recommendations}

The first three follow from the experiments. The others are my inference.

1. Consider PostBC when demonstrations are few and RL follows. With many demonstrations, expect little difference.
2. Include σ-BC as a baseline. It needs no ensemble and already improves on BC in several tasks.
3. Start with $$\alpha = 1$$ and check that the success rate before RL does not fall.
4. For Best-of-N, use the wider policy at test time, and learn the value function on data from a similar policy where possible.
5. Compare the success rate after RL with the one before it, not only the methods with each other.

## References and reproducibility {#references-and-reproducibility}

- All numbers come from arXiv version 1 (18 December 2025). I computed the example in Figure 1, the Gaussian variances, and the Fisher tests. I did not run the method and did not compare the arXiv version with the ICML version.
- I read the statements of the theorems, not the proofs.
- Learning curves were read by eye, so only their direction is reported.
- Plot style and palette: [figures4papers](https://github.com/ChenLiu-1996/figures4papers) (CC BY-NC 4.0). The drawing code is new.
