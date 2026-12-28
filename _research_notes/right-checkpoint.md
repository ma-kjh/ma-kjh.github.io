---
layout: research-notes
title: "The Right Checkpoint: Fine-tuning a VLA for Later RL"
subtitle: "Finetuning VLAs for Dexterous Manipulation: The Right Checkpoint Is All You Need"
note_authors:
  - name: "Jeonghyeon Kim"
    url: "https://ma-kjh.github.io/"
date: 2026-12-28
kind: "Research Note"
topic: "VLA"
math: true
summary: "Five ways to fine-tune π0.5 are compared by the success rate after RL. Training only the action expert works best, and long SFT makes later RL harder. A check of the published table shows that one main claim holds on one task only."
tags: ["VLA", "SFT", "Reinforcement Learning", "DSRL", "Checkpoint Selection"]
permalink: /notes/right-checkpoint/
---

A vision-language-action (VLA) policy takes camera images, a language instruction, and the robot state as input and outputs a chunk of robot actions. **Supervised fine-tuning (SFT)** trains it on demonstrations of a new robot or task. Reinforcement learning (RL) can then improve it with a success reward.

This paper asks which SFT gives the best policy **after** RL. It varies two choices: which parts of the VLA are trained, and how long. The base model is $$\pi_{0.5}$$. The RL method is DSRL, which leaves the VLA frozen and learns only the noise that it receives as input.

**Main result.** Training only the action expert gives 95 to 100% success after RL on the training placements, at every checkpoint and in both tasks. On one task, the same policies succeed in only 20 to 32% of the episodes before RL, less than every policy of the other recipes. Selection by SFT success would reject them.

**One claim needs care.** The paper says that success before RL does not predict success after RL. I computed the correlations from its results table. For one of the two ways to measure success, the table shows a strong positive correlation on one task and a strong negative one on the other. See [the check](#does-sft-success-predict-the-result).

**Source:** Kuramshin, Cloutier, Przystupa, Ellis, Akhter, Berseth, *Finetuning VLAs for Dexterous Manipulation: The Right Checkpoint Is All You Need*, Workshop on Dexterous Manipulation at CoRL 2026. [Paper](https://arxiv.org/abs/2611.23676). I found no code release (checked on 28 December 2026).

**Relation to other notes.** [SCORE](/notes/score-demonstrations/) changes the demonstrations and [PostBC](/notes/postbc/) changes the action targets. This paper changes the trained parameters and the training length.

## The problem {#the-problem}

The usual practice is to test several SFT checkpoints and keep the one with the highest success rate. This is reasonable if the SFT policy is the final product. If RL follows, the SFT policy is only a starting point, and the best starting point may be a different one.

The paper studies a hard case for SFT. The new robot has a LEAP hand with 16 joints, and $$\pi_{0.5}$$ was not pretrained on this hand. Only 33 or 56 demonstrations are available for each task.

## Method {#method}

### Five SFT recipes {#five-sft-recipes}

$$\pi_{0.5}$$ has two parts. The **vision-language model (VLM)** consists of a vision encoder, a projector, and a language model (LM). The **action expert** is a smaller transformer that reads the features of the VLM and generates actions by flow matching. A **recipe** is a choice of the parts to train.

<figure style="margin: 24px 0;" id="figure-1">
  <img src="{{ '/assets/images/research-notes/right-checkpoint-recipes.webp' | relative_url }}" alt="Grid of five recipes and three model parts, showing which parts are frozen, trained with LoRA, or trained in full.">
  <figcaption><small><strong>Figure 1.</strong> Trained parts and number of trained parameters for each recipe. LoRA counts include the adapters and the parts trained in full. Data from Table 1 of the paper.</small></figcaption>
</figure>

**LoRA** keeps the original weights fixed and trains small low-rank matrices that are added to them. The rank is 32.

All recipes use the same data, 20,000 training steps, a batch size of 32, and a peak learning rate of $$2.5 \times 10^{-5}$$. LoRA parameters use a rate ten times higher. The training loss is the standard flow matching loss.

Some pairs of recipes differ in one part only:

| Comparison | What it isolates |
| --- | --- |
| Expert-only and Frozen-LM | Training the vision encoder and projector |
| Frozen-LM and LoRA-LM | Adding LoRA to the language model |
| Full-FT and LoRA-LM | Full training or LoRA for the language model |
| LoRA-LM and LoRA | Full training or LoRA for the action expert |

The last comparison is not completely clean. In LoRA, some normalization layers of the action expert, which receive the flow time, are frozen without adapters. In LoRA-LM they are trained.

### RL on the input noise {#rl-on-the-input-noise}

A flow matching policy starts from noise $$A_0$$ and transforms it into an action chunk:

$$
A_t = f_\theta(o_t, A_0), \qquad A_0 \sim \mathcal{N}(0, I).
$$

Here $$o_t$$ is the observation and $$\theta$$ are the weights. For a given observation, the noise alone determines the action. **DSRL** (diffusion steering RL) uses this. It freezes $$\theta$$ and learns an actor $$\pi_\phi(w \mid o_t)$$ that chooses the noise. RL can therefore only select among actions that the frozen policy already generates for some noise.

<figure style="margin: 24px 0;" id="figure-2">
  <img src="{{ '/assets/images/research-notes/right-checkpoint-steering.webp' | relative_url }}" alt="SFT uses 32 different noise columns; DSRL repeats one learned noise vector 32 times and keeps the policy frozen.">
  <figcaption><small><strong>Figure 2.</strong> The noise input in SFT and in DSRL. One column is the noise for one action step. The colors are illustrations, not data.</small></figcaption>
</figure>

An action chunk has 32 steps and 32 dimensions for each step. To keep the search small, the actor outputs one vector $$w \in [-1,1]^{32}$$, which is repeated for all steps. During SFT the noise is different for each step, so DSRL uses the policy with an input that it was not trained on.

The paper therefore reports two success rates before RL:

- **Independent noise:** the normal way to run the policy.
- **Repeated noise:** one random vector for all steps. This is the space that DSRL searches.

The actor is trained with SAC, an off-policy RL method, for 500,000 environment steps. The reward is $$-1$$ for each executed chunk until success. All RL settings are the same for all recipes.

## Experiments {#experiments}

### Setup {#setup}

| | ScrewLightbulb | CoffeePressButton |
| --- | --- | --- |
| Goal | Grasp a bulb and screw it into a lamp | Press the button of a coffee machine |
| Arm | xArm6 | Franka Panda |
| Demonstrations | 33 | 56 |
| Tested SFT steps | 2k, 4k, 8k, 16k | 4k, 8k, 14k, 18k |

Both tasks run in the RoboCasa simulator. Five recipes with four checkpoints give 20 configurations for each task. Each was trained with one SFT seed and three RL seeds.

In each task, one object changes its position along a line. RL trains on two positions, the **training placements**. Two more positions outside this range, the **extrapolation placements**, are used only for testing.

### Success after RL {#success-after-rl}

<figure style="margin: 24px 0;" id="figure-3">
  <img src="{{ '/assets/images/research-notes/right-checkpoint-results.webp' | relative_url }}" alt="Success rate after DSRL against the number of SFT steps for five recipes, two tasks, and two kinds of placements.">
  <figcaption><small><strong>Figure 3.</strong> Success rate after DSRL for each SFT checkpoint. Mean of three RL seeds. The table in the paper gives no spread. Data from Table 5 of the paper.</small></figcaption>
</figure>

- **Expert-only is the most robust recipe.** On ScrewLightbulb with 8k steps, it reaches 100% on the training placements and 88% on the extrapolation placements. No other recipe is above 33% on either.
- **Long SFT makes later RL harder.** On the extrapolation placements, the first tested checkpoint is the best one in nine of ten cases. The exception is Frozen-LM on CoffeePressButton, with 85% at 4k and 89% at 8k.
- **At the first checkpoint, all recipes work** on the training placements (95 to 100%). The recipes differ mainly in how fast this ability is lost.

Mean over the four checkpoints, in percent (my calculation from Table 5):

| Recipe | Bulb, training | Bulb, extrapolation | Coffee, training | Coffee, extrapolation |
| --- | ---: | ---: | ---: | ---: |
| Expert-only | **100.0** | **76.0** | **97.8** | **88.5** |
| Frozen-LM | 49.8 | 39.2 | 90.2 | 69.8 |
| Full-FT | 61.5 | 22.0 | 91.8 | 45.2 |
| LoRA | 50.0 | 17.0 | 77.5 | 35.5 |
| LoRA-LM | 35.0 | 22.0 | 92.0 | 55.2 |

The order below Expert-only depends on the measure. On the extrapolation placements, the three recipes that change the language model are the worst, as the paper says. On the training placements this is not the case: on ScrewLightbulb, Full-FT is better than Frozen-LM.

### Does SFT success predict the result? {#does-sft-success-predict-the-result}

The paper reports no significant positive correlation on ScrewLightbulb and a negative one on CoffeePressButton, for both kinds of noise. It gives no coefficients. I computed the rank correlation (Spearman's $$\rho$$) over the 20 configurations of each task. A value of 1 means the same order before and after RL, and $$-1$$ means the reverse order.

| Before RL (training) | After RL | ScrewLightbulb | CoffeePressButton |
| --- | --- | ---: | ---: |
| Independent noise | Training | 0.15 | -0.51 |
| Independent noise | Extrapolation | -0.05 | -0.48 |
| Repeated noise | Training | **0.86** | -0.86 |
| Repeated noise | Extrapolation | **0.87** | -0.82 |

<figure style="margin: 24px 0;" id="figure-4">
  <img src="{{ '/assets/images/research-notes/right-checkpoint-correlation.webp' | relative_url }}" alt="Scatter plots of success before and after DSRL for both tasks; the trend is positive in one task and negative in the other.">
  <figcaption><small><strong>Figure 4.</strong> Success with repeated noise before DSRL and success after it. One point is one recipe at one checkpoint. Data from Table 5 of the paper; the correlation is my calculation.</small></figcaption>
</figure>

- **For independent noise, the table supports the claim.** The normal SFT success rate does not predict the result, or predicts it in the wrong direction.
- **For repeated noise on ScrewLightbulb, it does not.** The correlation is strong and positive.
- **The practical conclusion remains.** The sign changes between the tasks, so repeated-noise success is not a reliable criterion either.

**A possible reason for the change of sign** is the training length. Success after RL falls with more SFT in both tasks. Repeated-noise success also falls on ScrewLightbulb, from 42% to 14% on average, but rises on CoffeePressButton, from 15% to 53%. This is my interpretation. The 20 points are also not independent, because four of them come from the same training run.

### The cost of choosing by SFT success {#the-cost-of-choosing-by-sft-success}

For each recipe, I took the checkpoint with the highest success before RL (independent noise) and looked up its success after RL on the extrapolation placements.

| Task | Recipe | Chosen by SFT success | Best checkpoint |
| --- | --- | ---: | ---: |
| ScrewLightbulb | Expert-only | 45 | 98 |
| | LoRA | 0 | 63 |
| | LoRA-LM | 0 | 85 |
| CoffeePressButton | Expert-only | 94 | 94 |
| | Frozen-LM | 43 | 89 |
| | Full-FT | 31 | 81 |
| | LoRA | 35 or 17 (tie) | 83 |
| | LoRA-LM | 34 | 91 |

The rule finds the best checkpoint in one of eight cases. Frozen-LM and Full-FT are missing for ScrewLightbulb because all their checkpoints have 0% before RL, so the rule cannot choose.

### Early success is not always the intended skill {#early-success-is-not-always-the-intended-skill}

The best numbers on ScrewLightbulb come from the 2k checkpoint. The paper shows that, after RL, this policy turns the bulb with its palm and has no stable grasp. The simulator counts this as success. The 16k policy grasps and twists the bulb as in the demonstrations, but its success on the extrapolation placements is only 45%.

The authors therefore recommend the **earliest checkpoint that visibly reproduces the demonstrated skill**, not simply the earliest one.

## Why this could happen {#why-this-could-happen}

The paper gives one explanation: normal SFT success measures what the policy does with random noise, while DSRL needs a region of the noise space that leads to success reliably and in new situations. It does not measure this region.

The following is my interpretation. With long training on a few dozen demonstrations, the policy may produce nearly the same action for every noise. The actor then has little to choose from. This would explain why RL fails for late checkpoints. A frozen VLM may slow this process down, because its features do not adapt to the few training scenes. A direct test would measure how much the actions vary with the noise at each checkpoint.

## Limits of the evidence {#limits-of-the-evidence}

The authors name the first three.

1. **One SFT seed for each recipe.** The three RL seeds do not show how much the result depends on the SFT run.
2. **Simulation only.** The palm strategy shows that success in the simulator can overstate the skill.
3. **No criterion for choosing a checkpoint in advance.** Visual inspection of the motion is a suggestion, not a tested rule.
4. **One RL method.** DSRL cannot change the weights of the policy. Whether the same recipe is best for RL that updates the VLA, such as PPO, is not tested.
5. **Recipe or checkpoint?** The paper says that the checkpoint matters less than the recipe. For Expert-only on the training placements, this is true. Over all recipes on the extrapolation placements, I find effects of similar size. The mean varies by 72 points between checkpoints and by 59 between recipes on ScrewLightbulb, and by 48 and 53 on CoffeePressButton.
6. **Few tests for some numbers.** After RL, the extrapolation results on ScrewLightbulb rest on 60 episodes for each configuration (10 for each of two placements and three seeds).
7. **Two tasks, one hand, one base model.** Each policy learns from only a few dozen demonstrations. With more data, the order of the recipes may change.

One detail also differs from the text. The paper says that Frozen-LM has the highest SFT success on CoffeePressButton. In its table this holds for the extrapolation placements. On the training placements, LoRA-LM is higher (88% against 78% at best, independent noise).

## What this means for SFT before RL {#what-this-means-for-sft-before-rl}

This section is my inference.

- **Judge SFT by the result after RL.** The success rate before RL answers a different question. The result agrees with SCORE, where retry demonstrations change the success after RL but not before it.
- **Save early checkpoints.** The training length costs nothing to vary and changes the result as much as the recipe.
- **For PPO on a VLA, this is a hypothesis.** PPO also collects data with the current policy, so it also depends on the variety of the actions. But it can change the weights and recover lost actions. [The PPO note](/notes/ppo-vla-pi0/) describes a setup in which the VLM is frozen during RL. Freezing it during SFT is a separate choice.
- **Coverage may be a better criterion.** The success rate over many attempts from the same start (pass@k) measures whether any noise leads to success. [Another study](https://arxiv.org/abs/2611.01565) uses it to compare checkpoints. This paper does not report it.

## Practical recommendations {#practical-recommendations}

The first three follow from the experiments, for DSRL. The others are my inference.

1. Start with a frozen VLM and a fully trained action expert.
2. Do not choose the recipe or the checkpoint by SFT success alone.
3. Run RL from at least one early and one late checkpoint. Watch videos of the early one.
4. Test positions that RL did not train on. They separate the recipes more clearly than the training positions.
5. Before RL, measure how much the actions vary with the noise, and report it together with the success rate.

## References and reproducibility {#references-and-reproducibility}

- All numbers come from arXiv version 1 (18 November 2026). I copied all 40 rows of Table 5 and compared them with the PDF text by script. Means, correlations, and the selection test are my calculations. I did not train or run any model.
- Methods mentioned: [DSRL](https://arxiv.org/abs/2506.15799), [LoRA](https://arxiv.org/abs/2106.09685), [SCORE](https://arxiv.org/abs/2606.27475), and [PostBC](https://arxiv.org/abs/2512.16911).
- Plot style and palette: [figures4papers](https://github.com/ChenLiu-1996/figures4papers) (CC BY-NC 4.0). The drawing code is new.
