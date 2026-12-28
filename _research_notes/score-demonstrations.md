---
layout: research-notes
title: "SCORE: Choosing Demonstrations for Policies Improved by RL"
subtitle: "Retry data, play data, and the support of the base policy"
note_authors:
  - name: "Jeonghyeon Kim"
    url: "https://ma-kjh.github.io/"
date: 2026-12-28
kind: "Research Note"
topic: "VLA"
math: true
summary: "What SCORE shows about the choice of demonstrations when a supervised policy is later improved by reinforcement learning, and what its experiments do not show."
tags: ["VLA", "SFT", "Reinforcement Learning", "Demonstrations", "Flow Steering"]
permalink: /notes/score-demonstrations/
---

A robot policy takes an observation $$o$$ as input and outputs an action $$a$$. It is often trained in two stages. Supervised learning on demonstrations, called behavioral cloning (BC) or supervised fine-tuning (SFT), produces a base policy $$\pi_{\text{base}}$$. Reinforcement learning (RL) then improves it with a task reward.

SCORE is a method for the second stage. This note uses it to study the first stage: **which demonstrations should be collected if RL follows?**

**Main result.** Two datasets of equal size gave base policies with the same real-world success rate, 30%. After the same RL method, one reached 40% and the other 100%. The better dataset contained retry demonstrations, in which the robot misses and then grasps again. The success rate before RL did not show the difference.

**Source:** Yu, Huey, Mukadam, Nagabandi, Gupta, *Support-Constrained RL Enables Real-World Policy Improvement without Real-World Experience*, 2026. [Paper](https://arxiv.org/abs/2606.27475) · [Project page](https://weirdlabuw.github.io/score/). The project page lists the code as "coming soon" (checked on 28 December 2026).

**Scope.** The base policies in this paper are not vision-language-action (VLA) models. They are flow matching policies trained on 90 to 170 real demonstrations per task, with a point cloud and joint positions as input and without a language instruction. The question is the same for VLA policies, but the numbers may not transfer.

## Method {#method}

<figure style="margin: 24px 0;" id="figure-1">
  <img src="{{ '/assets/images/research-notes/score-demonstrations-pipeline.webp' | relative_url }}" alt="Real demonstrations of three types train a frozen base policy; RL in simulation learns the latent input and a small correction.">
  <figcaption><small><strong>Figure 1.</strong> SCORE. The base policy is trained on real demonstrations and then frozen. RL in simulation learns which latent <em>z</em> to feed into it and a small correction. The composed policy runs on the real robot without further training.</small></figcaption>
</figure>

### Base policy {#base-policy}

The base policy is a conditional flow matching model. It starts from a latent $$z \sim \mathcal{N}(0, I)$$ and integrates a learned velocity field, which gives an action $$a = \pi_{\text{base}}(o, z)$$. For a fixed observation, different $$z$$ give different actions.

The **reachable set** contains all actions that the base policy can generate for an observation:

$$
\mathcal{A}_{\text{base}}(o) = \{\, \pi_{\text{base}}(o, z) : z \in \mathcal{Z} \,\}, \qquad \mathcal{Z} = [-3, 3]^d .
$$

### Support constraint {#support-constraint}

SCORE maximizes the return in simulation, but keeps every action within a distance $$\epsilon$$ of the reachable set. The paper calls this set the soft support:

$$
\max_{\pi}\; J_{\text{sim}}(\pi) \quad \text{subject to} \quad \pi \in \text{soft-supp}(\pi_{\text{base}}) .
$$

The purpose is transfer to the real robot. RL without this constraint can exploit errors of the simulator.

### Flow steering {#flow-steering}

The constraint is implemented with Residual Flow Steering. RL trains two small policies with PPO and leaves the weights of $$\pi_{\text{base}}$$ unchanged:

$$
a = \pi_{\text{base}}\big(o, \text{clip}(z)\big) + \text{clip}(a_r), \qquad z \sim \pi_{\text{steer}}(\cdot \mid o), \quad a_r \sim \pi_{\text{res}}(\cdot \mid o) .
$$

- $$\pi_{\text{steer}}$$ selects the latent, and therefore the action within the reachable set.
- $$\pi_{\text{res}}$$ adds a correction of at most 1.72° per joint target.
- The reward is sparse: it is given only when the task succeeds. Small penalties on joint velocity and action rate are added.

**Consequence for the data.** RL can make a reachable action more frequent. It cannot produce an action far outside the reachable set. The demonstrations determine this set, so they limit what RL can achieve.

## Experiments on demonstrations {#experiments-on-demonstrations}

All success rates in this section were measured on a real robot: a Franka FR3 arm with a 16-joint LEAP hand. RL was done in simulation.

<figure style="margin: 24px 0;" id="figure-2">
  <img src="{{ '/assets/images/research-notes/score-demonstrations-demos.webp' | relative_url }}" alt="Success rates before and after RL for retry data, play data, and different numbers of demonstrations.">
  <figcaption><small><strong>Figure 2.</strong> Real-world success rate before and after RL, redrawn from Figures 6, 10, and 11 of the paper. (a) Cube Pinch. (b) Cube grasping, evaluated on the left side of the workspace. (c) Cube Pinch; the values of this panel were read from the plot and are accurate to about 1 point. The paper does not state the number of trials or the uncertainty for these experiments.</small></figcaption>
</figure>

### Retry demonstrations {#retry-demonstrations}

A retry demonstration contains an intentional miss, a drop, or a perturbation of the cube, followed by recovery. Both datasets contain 110 demonstrations:

| Dataset | Before RL | After RL |
| --- | ---: | ---: |
| 70 optimal + 40 more optimal grasps | 30% | 40% |
| 70 optimal + 40 retry | 30% | **100%** |

This is the most controlled comparison in the paper: the size of the dataset, the task, and the success rate before RL are the same.

### Play data {#play-data}

Play data are interactions without a successful task. Here, the arm moves toward the cube on the left side of the workspace but never grasps it.

| Dataset | Left side, before RL | Left side, after RL |
| --- | ---: | ---: |
| 40 demonstrations on the right side | 10% | 30% |
| The same 40 + 10 play interactions on the left side | 10% | **64%** |

The second dataset is also larger, 50 instead of 40. The gain can therefore not be assigned to the type of data alone.

### Number of demonstrations {#number-of-demonstrations}

From 10 to 100 demonstrations, the base policy improved from about 22% to 30%, and the policy after RL from about 44% to 100%. A small change before RL accompanied a large change after it.

### Demonstrations of other tasks {#demonstrations-of-other-tasks}

One base policy was trained on the demonstrations of three tasks together. The last row uses the wider initial positions of Bottle Grasp for the cube:

| Evaluation | Base, one task | Base, three tasks | After RL, one task | After RL, three tasks |
| --- | ---: | ---: | ---: | ---: |
| Bottle Grasp | 88% | 60% | 100% | 100% |
| Cube Pinch | 30% | 25% | 100% | 100% |
| Credit Card Pick | 10% | 10% | 81% | 75% |
| Cube Pinch, wider initial positions | 10% | 10% | 55% | **95%** |

Before RL, the shared policy was equal or worse in every row. After RL, it was better in the last row, where behavior from the other tasks could be reused.

### A missing behavior {#a-missing-behavior}

The authors also trained RL to pick up a carrot, which was not in the demonstrations. Starting from the bottle policy, RL reached 67%. Starting from the cup policy, it reached 0%. According to the authors, the bottle policy occasionally performs the required pinch and the cup policy does not.

## Interpretation {#interpretation}

<figure style="margin: 24px 0;" id="figure-3">
  <img src="{{ '/assets/images/research-notes/score-demonstrations-support.webp' | relative_url }}" alt="After a missed grasp, the reachable set contains only lifting without retry data, and also regrasping with retry data.">
  <figcaption><small><strong>Figure 3.</strong> A possible explanation of the retry result. This is an illustration, not data. After a miss, a policy trained only on optimal demonstrations has seen no example of a second grasp.</small></figcaption>
</figure>

The success rate before RL and the reachable set are different properties:

- **Success rate before RL** depends on how often the policy samples a good action.
- **Result after RL** depends on whether a good action can be sampled at all in the states that matter.

A retry demonstration adds actions for states after a failure. The base policy probably uses them too rarely or too imprecisely to improve its own success rate. RL can then make them frequent. The authors report that SCORE learned to recover consistently from failed grasps in Cube Pinch. They did not measure the reachable set after a miss for the two datasets, so the mechanism in Figure 3 remains an inference.

This agrees with other studies of supervised policies as starting points for RL, summarized in [SFT Policies as Initializations for RL](/notes/sft-init-for-rl/).

## Overall results {#overall-results}

For context, these are the real-world success rates on all eight tasks. Each method was evaluated in 30 to 60 trials per task.

| Task | Demonstrations | Base | SCORE |
| --- | ---: | ---: | ---: |
| Bottle Grasp | 100 | 88% | 100% |
| Cup Grasp | 100 | 57% | 100% |
| Lightbulb Screw | 90 | 56% | 100% |
| Dishrack Place | 100 | 53% | 90% |
| Cube Pinch | 100 | 30% | 100% |
| Soccer Push | 170 | 15% | 60% |
| Credit Card Pick | 130 | 10% | 81% |
| Ball Pour | 100 | 0% | 84% |
| **Mean** | | **38.6%** | **89.3%** |

- The best baseline reached a mean of 59.8%.
- Bottle Grasp, Cube Pinch, and Soccer Push already included failed attempts followed by retries in their datasets.
- Ball Pour improved from 0% to 84%. A measured success rate of 0% does not prove that the required actions are outside the reachable set.

## Limits of the evidence {#limits-of-the-evidence}

1. **One task for retry data.** The controlled comparison was done only on Cube Pinch.
2. **Unknown uncertainty.** The number of trials for the experiments in Figure 2 is not stated. Base policies with 30% each may still differ.
3. **One RL method.** SCORE keeps the base policy frozen and stays near its support, so it depends strongly on the reachable set. A method that updates all weights could depend less on it. The paper does not test this.
4. **Related change in training.** For the bottle and cube tasks, the authors also displace the object during simulation training, which creates failures to recover from. Without these artificial failures, real-world success fell from 100% to 95%.
5. **Amount of retry data.** Only one proportion was tested, 40 of 110 demonstrations.

## Practical recommendations {#practical-recommendations}

The first two follow from the experiments. The others are my inference.

1. If RL follows, do not select a dataset only by the success rate of the supervised policy.
2. Include recovery from failures, and cover the regions of the workspace where the policy will be used.
3. Keep the complete recovery. A recording that ends at the miss shows the failure but not the way out of it.
4. When two datasets are compared, keep the number of demonstrations and the RL budget equal, and report the success rate before and after RL.
5. If the supervised policy is used without RL, these results give no reason to add retry data: they did not raise its success rate.

## References and reproducibility {#references-and-reproducibility}

- All numbers come from the paper, arXiv version 2 (11 December 2026). I did not run the method.
- The numbers of Figure 2c were measured from the pixels of Figure 6 of the paper. The other numbers are printed in the paper.
- Residual Flow Steering is reference [4] of the paper. I read it only as described there.
- Plot style and palette: [figures4papers](https://github.com/ChenLiu-1996/figures4papers) (CC BY-NC 4.0). The drawing code is new.
