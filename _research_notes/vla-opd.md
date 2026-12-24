---
layout: research-notes
title: "VLA-OPD"
subtitle: "Distilling a teacher on the states a student actually visits"
summary: "A close reading of on-policy distillation for vision-language-action models, its reverse-KL learning signal, and its sample-efficiency and forgetting experiments."
note_authors:
  - name: Jeonghyeon Kim
    url: https://ma-kjh.github.io/
date: 2026-12-24
kind: Paper Review
topic: VLA
math: true
tags: [VLA, on-policy distillation, imitation learning, reinforcement learning]
permalink: /notes/vla/vla-opd/
---

Paper: [VLA-OPD: Bridging Offline SFT and Online RL for Vision-Language-Action Models via On-Policy Distillation](https://arxiv.org/abs/2603.26666), Zhong et al. (2026). [Full paper](https://arxiv.org/html/2603.26666v1) · [Project page](https://irpn-lab.github.io/VLA-OPD/).

## Takeaways

- Rather than collecting another fixed demonstration dataset, VLA-OPD asks a frozen expert teacher to evaluate actions on states visited by the current student.
- The teacher provides a dense distributional learning signal through reverse KL. This differs from sparse task-success rewards and from copying only the teacher's highest-probability action.
- The reported one-demonstration LIBERO student rises from 48.9% to 87.4% average success through distillation, and reaches 93.4% after additional GRPO.

## 1. Why does on-policy data matter?

Behavior cloning trains a policy on expert trajectories. During inference, however, a small mistake can move the robot into a state that the expert trajectories rarely visited. Corrective behavior in these unfamiliar states is not necessarily learned from offline imitation.

Online reinforcement learning addresses this by letting the student execute actions in the environment. But sparse binary success rewards may provide weak feedback about which of the many actions in a failed rollout went wrong. VLA-OPD instead uses a stronger, frozen teacher to provide action-level feedback while the student encounters its own states.

Consider a robot that must grasp an object and insert it into a container. If its first movement leaves the gripper slightly misaligned, a fixed expert dataset may contain only correctly aligned grasps. The current student visits the misaligned state; a teacher can score alternative corrections at that state directly. This illustration explains the motivation, not a measured experiment.

## 2. Student rollout, teacher feedback

![VLA-OPD methodology](/assets/images/research-notes/vla-opd-method.svg)

*Figure 1. Reconstructed methodology. The student executes actions, the frozen teacher scores student-visited states, and the student is updated before the next rollout.*

Let $$\pi_{\theta_k}$$ be the current student at iteration $$k$$. A rollout follows

$$
a_t\sim\pi_{\theta_k}(\cdot\mid s_t),\qquad
s_{t+1}\sim P(\cdot\mid s_t,a_t).
$$

The teacher receives the same observation and instruction available at the student-visited state. The teacher does not need to execute the robot trajectory. Its conditional distribution $$q(a\mid s)=\pi_{tea}(a\mid s)$$ is compared with the student distribution $$p_\theta(a\mid s)=\pi_\theta(a\mid s)$$.

The training target is expressed through reverse KL:

$$
\max_\theta\ \mathbb E_{s\sim d^{\pi_\theta}}
[-D_{\mathrm{KL}}(p_\theta(\cdot\mid s)\|q(\cdot\mid s))].
$$

This differs from a forward-KL fit on expert-visited states or hard-label behavior cloning. When student-generated actions are sampled, the action-level feedback is

$$
r(s,a)=\log q(a\mid s)-\log p_\theta(a\mid s).
$$

A positive value means that the teacher assigns the sampled action a higher probability than the student does; a negative value means the opposite. This is not a direct reward for task success.

<details markdown="1">
<summary>A three-action numerical example</summary>

Let the student assign probabilities $$p=(0.6,0.3,0.1)$$ and the teacher assign $$q=(0.8,0.15,0.05)$$ to three possible actions. The log-ratio feedback is approximately $$0.288,-0.693,-0.693$$ nats. Averaged over student actions, it is $$-0.105$$ nats, equal to the negative reverse KL at this illustrative state. Individual feedback can be positive even though the expectation cannot exceed zero. These are hypothetical probabilities for explaining the objective, not measured logits.

</details>

The local policy-gradient update uses the sampled log-ratio as a detached feedback signal, with no group advantage normalization. At a fixed state, the derivative of the entropy-related term simplifies because the probability distribution sums to one. The state occupancy also changes with the student; the manuscript's sampled feedback update should not be identified with a fully differentiated long-horizon occupancy objective.

For an autoregressive action representation, a chunk can be viewed as action tokens $$a_{t,1},...,a_{t,J}$$. The corresponding token-level log-ratio uses matching prefixes:

$$
r_{t,j}=\log q(a_{t,j}\mid s_t,a_{t,<j})-
\log p_\theta(a_{t,j}\mid s_t,a_{t,<j}).
$$

This is an explanatory factorization, not a claim about the released model head or exact token tensor dimensions. The official project page lists the code as coming soon. The paper describes a token-level learning signal but does not establish every implementation detail needed for independent reproduction of the OpenVLA-OFT action head.

## 3. What was actually evaluated?

The experiments use OpenVLA-OFT as the student and a stronger teacher trained with SimpleVLA-RL. The LIBERO student initially receives one demonstration per task, whereas the four representative RoboTwin tasks use 1,000 demonstrations per task. The teacher has been trained separately. The main distillation setting uses batch size 64 and eight rollouts in a group.

### LIBERO

| Policy | Spatial | Object | Goal | Long | Mean |
|---|---:|---:|---:|---:|---:|
| Initial student | 63.6 | 54.9 | 59.6 | 17.3 | 48.9 |
| VLA-OPD | 84.3 | 93.8 | 92.5 | 78.9 | 87.4 |
| VLA-OPD + GRPO | 93.4 | 95.3 | 94.5 | 90.2 | 93.4 |
| Teacher | 94.2 | 96.1 | 94.6 | 90.7 | 93.9 |

All values are percentages from [Table 2](https://arxiv.org/html/2603.26666v1). On LIBERO-Long the student gains 61.6 percentage points from distillation alone. Additional task-reward RL narrows the remaining gap with the teacher. This comparison includes the cost of adapting the student, not the cost of training the teacher from scratch.

### RoboTwin

| Policy | Dual bottles | Empty cup | Handover | Stack bowls | Mean |
|---|---:|---:|---:|---:|---:|
| Initial student | 29.7 | 77.3 | 33.1 | 40.6 | 45.2 |
| VLA-OPD | 66.4 | 90.6 | 52.3 | 75.0 | 71.1 |
| Teacher | 68.3 | 94.2 | 57.8 | 75.8 | 74.0 |

[Table 3](https://arxiv.org/html/2603.26666v1).

![VLA-OPD measured results](/assets/images/research-notes/vla-opd-results.svg)

*Figure 2. Exact published success rates for the initial student, distilled student and teacher. The two panels use different initial demonstration budgets; this is not an equal-data comparison across benchmarks.*

Figure 2 of the original paper compares learning curves. The distilled model exceeds 90% on LIBERO-Object within roughly ten optimization steps. On LIBERO-Long, it approaches 80% in around 50 steps, whereas the RL comparison requires over 150 steps. This is an optimization-step comparison, not necessarily a wall-clock or total-compute comparison.

The forgetting experiment evaluates held-out Object and Spatial tasks. Offline SFT loses substantial performance on unseen Object tasks, whereas RL and on-policy distillation maintain more of the earlier behavior. The result is qualitative for the shown curves; the paper does not supply a universal forgetting guarantee.

## 4. Which component matters?

The paper compares reverse KL with forward KL and hard-label cross-entropy. In the RoboTwin Beat Block Hammer ablation, forward KL loses substantial early success; hard-label training plateaus at lower performance. The authors also vary the number of rollouts per group on LIBERO-Object, with larger groups producing smoother training and stronger final curves.

The comparison supports using a distributional teacher signal on student-generated states. It does not establish that reverse KL must always reduce entropy or always discover a correct mode. A teacher with a broad distribution can still transfer broad behavior, and matching a wrong teacher action at an unfamiliar state offers no guarantee of improvement. Reverse KL can be very large if the teacher assigns near-zero probability to an action the student samples.

## 5. Relation to trajectory alignment

VLA-OPD differs from self-demonstration replay. In self-demonstration replay, the frozen base policy itself executes the deployment robot and stores its own states and actions for later imitation. In VLA-OPD, the student executes the deployment robot and the frozen teacher supplies corrective scores at the resulting states. In the notation of state occupancy, they respectively collect samples under $$d^{\pi_0}$$ and $$d^{\pi_\theta}$$.

This distinction matters when existing expert trajectories are available and a rollout budget is limited. One can ask whether an expert dataset can be transformed toward a target policy distribution without requiring a teacher query at every student-visited state. That is a separate problem; the current method does not learn an energy-based trajectory density, implement MCMC transitions, or compare against a distribution-aligned offline trajectory selection algorithm.

## References and reconstruction

- [Zhong et al., full paper](https://arxiv.org/html/2603.26666v1)
- [Official project page](https://irpn-lab.github.io/VLA-OPD/)

The schematic and charts are independently reconstructed from the paper. The mathematical example is explanatory, and no new experimental results are claimed.
