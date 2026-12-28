---
layout: research-notes
title: "Beyond Validation Loss: Coverage Decides What Comes after SFT"
subtitle: "Beyond Validation Loss: Coverage and Reliability Dynamics in Robot Policy Pretraining"
note_authors:
  - name: "Jeonghyeon Kim"
    url: "https://ma-kjh.github.io/"
date: 2026-12-28
kind: "Research Note"
topic: "VLA"
math: true
summary: "Long supervised training makes a robot policy more reliable on easy start states and loses the hard ones. How pass@k measures this, how to choose a checkpoint without rollouts, how data augmentation avoids the loss, and what was tested on a VLA."
tags: ["VLA", "SFT", "Reinforcement Learning", "Coverage", "Checkpoint Selection"]
permalink: /notes/beyond-validation-loss/
---

A robot policy $$\pi_\theta(a \mid o)$$ takes an observation $$o$$ as input and outputs a distribution over action chunks $$a$$. It is first trained on demonstrations by supervised learning and then improved by reinforcement learning (RL) or further supervised fine-tuning (SFT). Supervised training produces a series of **checkpoints**, and one of them must be chosen for the next step.

The usual choice is the last checkpoint or the one with the best validation loss or success rate. This paper shows that these criteria miss an important property: from how many start states can the policy succeed **at all**, if it may try several times? The paper calls this **coverage** and measures it with pass@k.

**Main result.** With more supervised training, coverage reaches its maximum early and then falls, while the success rate stays about the same or still rises. An earlier checkpoint with the same success rate but higher coverage gives better results after RL. On five simulated tasks, the gain is 6 to 12 percentage points over the last checkpoint.

**What was tested on a VLA.** The loss of coverage was also found when training $$\pi_{0.5}$$, a vision-language-action (VLA) model. The next step there was SFT, not RL. All RL experiments use smaller policies.

**Source:** Sun, Simchowitz, Song, *Beyond Validation Loss: Coverage and Reliability Dynamics in Robot Policy Pretraining*, 2026. [Paper](https://arxiv.org/abs/2611.01565) · [Project page](https://zhanyisun.github.io/robot-policy-learning-dynamics/) · [Code](https://github.com/real-stanford/policy-learning-dynamics) · [Data and checkpoints](https://huggingface.co/datasets/wintermelontree/robot_policy_overfitting_study)

**Relation to other notes.** [The Right Checkpoint](/notes/right-checkpoint/) also finds that long SFT harms later RL, but proposes no way to choose a checkpoint in advance. This paper proposes one. [PostBC](/notes/postbc/) is one of its baselines.

## Coverage and reliability {#coverage-and-reliability}

### Definition of pass@k {#definition-of-passk}

Fix a start state $$c$$, for example the positions of all objects. Let $$q(c)$$ be the probability that one rollout from $$c$$ succeeds. Then

$$
\text{pass@}k = \mathbb{E}_{c}\left[\,1 - (1 - q(c))^k\,\right].
$$

This is the probability that at least one of $$k$$ independent rollouts from the same start succeeds, averaged over start states.

- **pass@1** is the normal success rate. The paper calls it **reliability**.
- **pass@k with large k** measures **coverage**: the share of start states from which success is still possible.

### Why the success rate is not enough {#why-the-success-rate-is-not-enough}

<figure style="margin: 24px 0;" id="figure-1">
  <img src="{{ '/assets/images/research-notes/beyond-validation-loss-coverage.webp' | relative_url }}" alt="Two invented policies with five attempts from five start states; one solves every start once, the other solves one start always.">
  <figcaption><small><strong>Figure 1.</strong> Two invented policies with the same number of successes. Policy A solves every start in one of five attempts. Policy B solves one start always and the others never.</small></figcaption>
</figure>

Both policies have a success rate of 20%. For RL they are very different. RL needs successful rollouts to learn from. Policy A produces them for every start, policy B only for the start that it already solves.

## What happens during supervised training {#what-happens-during-supervised-training}

<figure style="margin: 24px 0;" id="figure-2">
  <img src="{{ '/assets/images/research-notes/beyond-validation-loss-dynamics.webp' | relative_url }}" alt="pass@k during training for the Threading task and for a VLA, and the two offline scores used to choose a checkpoint.">
  <figcaption><small><strong>Figure 2.</strong> (a) A diffusion policy trained on 200 demonstrations of one task. (b) π<sub>0.5</sub> trained on 65 tasks. (c) The offline scores explained below; lower is better. Dashed lines mark the checkpoint chosen by the paper's criterion. Values read from the curves in Figures 1 and 4 of the paper.</small></figcaption>
</figure>

- **The larger k, the earlier the maximum.** On Threading, pass@32 is highest at epoch 200 (0.94) and falls to 0.74 at epoch 800. pass@1 rises until about epoch 350 and then stays near 0.33.
- **Success becomes polarized.** Easy starts become more reliable, and hard starts lose their last chance of success. The average hides this. The paper confirms it by counting successes for each of 500 start states.
- **For $$\pi_{0.5}$$, the last checkpoint is worse in both respects.** pass@32 falls from 0.84 to 0.66. pass@1 also falls, from 0.43 at 30,000 steps to 0.40 at 100,000. So the pattern "reliability keeps improving" does not hold for the VLA in this experiment.

### The cause: overfitting at low noise {#the-cause-overfitting-at-low-noise}

A diffusion policy starts from noise and removes it step by step. The authors trace the loss of coverage to the last of these steps.

- **The policy moves toward its own training data.** Two policies trained on separate data sets first become more similar and later diverge.
- **The validation error rises only at low noise.** At high noise, long training still helps.
- **A direct test.** They run the last checkpoint but use the early weights for the final two of ten denoising steps. This restores most of the pass@10 of the early checkpoint. Replacing any other pair of steps has little effect.
- **The image encoder is not the main cause.** Coverage also falls with a frozen encoder and with state input.

With 500 demonstrations instead of 200, the loss is generally smaller, and in several cases it starts later.

## Choosing a checkpoint without rollouts {#choosing-a-checkpoint-without-rollouts}

Measuring pass@k needs many rollouts from the same start, which is impractical on a real robot. The paper replaces it by prediction errors on demonstrations that were not used for training.

1. Take many observations from the **held-out demonstrations**.
2. For each observation, sample 64 action chunks from the checkpoint and compute the squared error of each to the demonstrated chunk.
3. Sort the errors and take 19 percentiles, from 5% to 95%. Average each percentile over the observations to get $$\bar{Q}_\tau(u)$$ for checkpoint $$\tau$$ and percentile $$u$$.
4. Normalize the logarithm of each percentile over all checkpoints, so that 0 is the best and 1 the worst checkpoint.
5. Average the percentiles below 50% to get the **coverage risk** and the others to get the **reliability risk**.
6. Choose the checkpoint where the larger of the two is smallest:

$$
\tau^\star = \arg\min_\tau \max\{\, r_{\text{cov}}(\tau),\; r_{\text{rel}}(\tau) \,\}.
$$

**The meaning of the two risks.** Low percentiles ask whether **some** samples are close to the demonstration. High percentiles ask whether **nearly all** samples are close. Figure 2c shows that the first gets worse after epoch 200 while the second keeps improving. They cross at epoch 350, which is the choice.

**Why not take the best of 64 samples only?** This favors checkpoints that are too early. Such a policy has some very good samples but also many bad ones, and a rollout needs good actions at every step.

**Quality of the choice.** The authors compare it with an ideal choice based on the measured pass@k. The two agree or lie close together in most settings. The choice also stays stable when training continues to 1,600 epochs.

## Avoiding the loss: JointAug {#avoiding-the-loss-jointaug}

Choosing a checkpoint only finds a compromise within one training run. The second proposal changes the training so that coverage does not fall.

**JointAug** trains a generative model on pairs of observation and action, $$G(o, a)$$. The policy is then trained on half real and half generated pairs. Images and actions are generated together, so they fit each other. The generated pairs come from five checkpoints of the generator, around the point where it starts to move toward its training data.

**The variant for the VLA** is simpler, because generating images for 65 tasks is expensive. It takes the selected checkpoint, measures how much its sampled actions vary for each observation, and continues training with noise of this size added to the actions.

<figure style="margin: 24px 0;" id="figure-3">
  <img src="{{ '/assets/images/research-notes/beyond-validation-loss-augmentation.webp' | relative_url }}" alt="pass@10 and pass@1 during training for standard training, PostBC, and augmentation on two tasks and a VLA.">
  <figcaption><small><strong>Figure 3.</strong> pass@10 (solid) and pass@1 (dashed) during training. "Augmentation" is JointAug in (a) and (b) and the variant that changes only the actions in (c). Values read from Figure 5 of the paper.</small></figcaption>
</figure>

- **JointAug keeps coverage.** On 3-Piece Assembly, pass@10 reaches 0.86 at the end, against 0.59 with standard training. pass@1 also rises, from 0.33 to 0.50.
- **PostBC also keeps more coverage than standard training,** but its pass@1 is lower in some tasks (0.27 against 0.33 on Threading).
- **On the VLA,** the simple variant ends at a pass@10 of 0.75, PostBC at 0.71, and standard training at 0.60.

## What it brings for the next step {#what-it-brings-for-the-next-step}

### Residual RL {#residual-rl}

The RL method is DICE-RL. It keeps the policy frozen and learns a small correction that is added to its actions.

<figure style="margin: 24px 0;" id="figure-4">
  <img src="{{ '/assets/images/research-notes/beyond-validation-loss-rl.webp' | relative_url }}" alt="Bars of pass@10 before RL and success rate after RL for the last checkpoint, the selected checkpoint, and JointAug on five tasks.">
  <figcaption><small><strong>Figure 4.</strong> (a) pass@10 before RL. (b) Success rate at the end of the RL curves. The RL budget differs between tasks. Values read from Figures 5 and 6 of the paper; the paper gives no table.</small></figcaption>
</figure>

- **The selected checkpoint is better than the last one in all five tasks,** by 0.06 to 0.12.
- **JointAug is the best in all five,** and it uses the last checkpoint. No selection is needed.
- **pass@10 does not explain everything.** On Square, the selected and the last checkpoint have nearly the same pass@10 (0.40 and 0.39), but RL still reaches 0.73 and 0.67.

### An even earlier checkpoint {#an-even-earlier-checkpoint}

The authors also start RL from a checkpoint with more coverage and a lower success rate (epoch 100 or 200). At the end of RL, it is better than the selected one on Hammer Cleanup (0.90 against 0.81) and Mug Cleanup (0.98 against 0.92), but worse on Threading (0.90 against 0.97). On Threading and Mug Cleanup, it is slower at first. **The best start therefore depends on the RL budget,** and the criterion does not claim to find it.

### RL that updates the whole policy {#rl-that-updates-the-whole-policy}

Residual RL depends directly on the samples of the frozen policy. The authors therefore also test OGPO, which updates all weights with an objective similar to PPO. The selected checkpoint is better on four of five tasks. These policies are small, use the simulator state instead of images, and generate actions by flow matching.

### Other uses {#other-uses}

| Next step | Setting | Selected checkpoint | Last checkpoint |
| --- | --- | ---: | ---: |
| SFT of $$\pi_{0.5}$$ on 18 tasks, pass@1 | RoboCasa | 0.58 | 0.49 |
| SFT of $$\pi_{0.5}$$ on 18 tasks, pass@32 | RoboCasa | 0.90 | 0.81 |
| Retraining on own successes, pass@1 | Threading | 0.371 | 0.321 |
| Retraining on own successes, pass@1 | Mug Cleanup | 0.558 | 0.502 |
| Real robot without a next step, pass@1 | Push-T | 0.62 | 0.52 |
| Real robot without a next step, pass@5 | Push-T | 0.95 | 0.75 |

The real robot test uses 20 start states with five attempts each. The difference in pass@5 is 19 against 15 of 20 starts. With Fisher's exact test I get $$p = 0.18$$, so this result alone is weak.

## Limits of the evidence {#limits-of-the-evidence}

1. **No RL on a VLA.** For $$\pi_{0.5}$$, only SFT follows. Whether coverage also predicts the result of PPO on a VLA is open.
2. **The RL method may favor coverage.** During exploration, DICE-RL samples 16 actions from the frozen policy and takes the best one according to its critic. A policy with a few very good samples profits directly. This is my observation from the settings table. The OGPO experiment is therefore important, but its policies are small.
3. **Few numbers.** The RL results are shown as curves only. The paper uses three RL seeds. It does not say whether the supervised training was repeated.
4. **Coverage is not a general predictor.** The authors say this themselves. It helps when checkpoints have a similar success rate. For much earlier checkpoints, the order depends on the task and the budget.
5. **Held-out demonstrations are needed.** The released code uses 800 held-out demonstrations for a policy trained on 200. The real robot experiment used 60 of 740. With a few dozen demonstrations, this data is missing for training, and the estimate becomes less certain. The paper does not test how many are enough.
6. **Demonstrations in simulation are partly generated.** The MimicGen tasks use demonstrations that a program created from a few human ones. They may be more similar to each other than human data.

One detail in Figure 10 is not consistent. For Square, the selected checkpoint is labeled 0.5M steps in one panel and 0.6M in the next.

## What this means for SFT before RL {#what-this-means-for-sft-before-rl}

This section is my inference.

- **Coverage is a candidate for the missing criterion.** The Right Checkpoint finds that SFT success does not reliably predict the result after RL. This paper offers a measure that can be computed before RL. I found no study that tests it on a VLA with RL.
- **A direct experiment follows.** Fine-tune $$\pi_{0.5}$$, save 8 to 16 checkpoints, measure pass@1, pass@k, and the offline scores, and run the same RL from several of them. Then compare which measure predicts the order.
- **It also separates two reasons for failure.** A start with $$q(c) = 0$$ needs new data. A start with a small but positive $$q(c)$$ can improve through RL. pass@k for each start shows which case applies.
- **Coverage can be observed during RL.** The same measure can show whether RL itself loses start states. The paper does not study this.

## Practical recommendations {#practical-recommendations}

The first four follow from the experiments. The last one is the estimator of the paper.

1. Save checkpoints throughout SFT and do not take the last one by default.
2. Report pass@k for several k from fixed start states, not only the success rate.
3. Keep some demonstrations for validation and look at the whole error distribution, not only the mean.
4. If RL has a large budget, also try an earlier checkpoint than the selected one.
5. Compute pass@k from all $$K$$ rollouts of a start. With $$s$$ successes, use $$1 - \binom{K-s}{k} / \binom{K}{k}$$. It has less noise than using the first $$k$$ rollouts.

## References and reproducibility {#references-and-reproducibility}

- All results come from arXiv version 1 (1 November 2026). The paper gives few tables, so I read the curves from the vector graphics in the PDF. For four values that the text also states, the difference is at most 0.004.
- Figure 2c reproduces the paper's choice (epoch 350) from the extracted curves. The number of samples, percentiles, and held-out demonstrations comes from the released code. I did not run the code or train a policy.
- I calculated the Fisher test. The real robot numbers are also on the project page.
- Methods mentioned: [DICE-RL](https://arxiv.org/abs/2603.10263) and [PostBC](https://arxiv.org/abs/2512.16911). The appendix also compares with [TMRL](https://arxiv.org/abs/2605.12236), which kept less coverage than JointAug in this setting.
- Plot style and palette: [figures4papers](https://github.com/ChenLiu-1996/figures4papers) (CC BY-NC 4.0). The drawing code is new.
