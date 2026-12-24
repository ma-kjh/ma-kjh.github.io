---
layout: research-notes
title: "Self-Demonstrated Generative Control"
subtitle: "Using a frozen VLA's own trajectories to preserve skills during adaptation"
summary: "A close reading of how self-demonstrations preserve instruction-following behavior when a VLA is adapted to new tasks or hardware."
note_authors:
  - name: Jeonghyeon Kim
    url: https://ma-kjh.github.io/
date: 2026-12-24
kind: Paper Review
topic: VLA
math: true
tags: [VLA, imitation learning, continual learning, self-demonstration]
permalink: /notes/vla/self-demonstrated-generative-control/
---

Paper: [Fine-Tuning VLAs with Self-Demonstrated Generative Control for Multi-Task Manipulation](https://arxiv.org/abs/2608.19490v2), Garg et al. (2026). [Full paper and appendices](https://arxiv.org/html/2608.19490v2) · [Project page](https://self-supervised-control.pages.dev/).

## Takeaways

- A pretrained VLA may follow the correct instruction but fail to execute a grasp on a new robot. Fine-tuning on a few expert demonstrations can improve physical execution while destroying previously learned semantic behavior.
- The authors record the frozen base VLA's own closed-loop trajectories on the target hardware and replay them alongside new expert demonstrations. A self-demonstration does not have to succeed.
- In RoboTwin E1, this reduces forgetting of the ten old tasks: mean success rises from 16.6% with expert-only fine-tuning to 70.6%, while new tasks rise from 93% to 98%.

## 1. What is forgotten during fine-tuning?

Pretrained policies learn a relationship between an instruction, a visual observation and an action. Suppose the robot sees a red block and a green block. The instruction asks it to pick the green block. A pretrained policy may move toward the green block correctly but fail to close its gripper because its control was learned on another robot. A small demonstration set can repair the grasp without covering every object, destination or familiar instruction.

This creates two adaptation problems: learning physical control on the new embodiment and retaining the semantic behaviors that were absent from the new demonstrations. Access to the base model's original pretraining dataset may be unavailable. The paper asks whether the base model itself can provide suitable rehearsal data on the new robot.

## 2. Collecting self-demonstrations

![SDGC method](/assets/images/research-notes/sdgc-method.svg)

*Figure 1. Reconstructed methodology from the paper's training and data-collection protocol. The green stream comes from the frozen base policy, not from the fine-tuned policy.*

Let the observation be $$o_t=(I_t,p,q_t)$$, with visual input $$I_t$$, text instruction $$p$$, and robot proprioception $$q_t$$. At each time step the frozen policy samples an action chunk $$a_t$$, a portion is executed, and a new observation is recorded. The process repeats:

$$
a_t\sim\pi_0(\cdot\mid o_t),\qquad
o_{t+1}\sim P(\cdot\mid o_t,a_t).
$$

The deployment robot generates the states in its own environment. The base policy supplies an action conditioned on each state. The pair is stored as a demonstration. The crucial distinction is that the base policy is rolled out to obtain a coherent trajectory. It does not simply label an arbitrary fixed expert state.

There are two datasets:

- $$D_{ES}$$: human teleoperation or planner demonstrations of new tasks, used to adapt physical control.
- $$D_{SS}$$: the frozen base model's self-demonstrations of familiar tasks, recorded on the deployment robot.

The real-robot protocol removes unsafe rollouts and rollouts that never approach the instructed target. It does not require a successfully completed task. The simulation protocol records the first ten rollouts of each old task without success filtering. Episodes can contain failed grasps and attempts to place an object that is not held. These still communicate which object or destination the policy is trying to reach, although they can also preserve bad control.

<details markdown="1">
<summary>Example: an unsuccessful grasp can still be informative</summary>

If the base VLA approaches the correct green object and moves toward the requested container afterward, its trajectory conveys the instruction and the intended destination even when its gripper misses the object. Expert picking data supplies the physical control needed to improve execution. This is an explanatory reconstruction of the paper's real-robot observations, not a newly measured episode.

</details>

## 3. How the two data sources train the same policy

The underlying policy is based on π0.5. In its stated representation, an action chunk has horizon $$H=50$$ and action dimension $$D=32$$:

$$
a_t\in\mathbb{R}^{50\times32}.
$$

The representation dimension is not the number of physical robot joints; the action space uses the model's action representation and robot-specific mapping. On the real ALOHA setup the paper executes 25 of the 50 proposed steps before replanning. FAST encodes action chunks as discrete action tokens for the language-model training objective, whereas the action expert learns a continuous distribution through conditional flow matching.

For a clean action chunk $$a$$, noise $$\omega$$, and flow time ($$\tau$$), the paper writes:

$$
a^\tau=\tau a+(1-\tau)\omega,
\qquad
\mathcal L_{\mathrm{flow}}=
\mathbb E_{\tau,\omega}
\left\|v_\theta(a^\tau,\tau,o)-(\omega-a)\right\|_2^2.
$$

The paper's written interpolation and target use opposite signs. The released implementation resolves this: $$x_t=t\omega+(1-t)a$$, with $$t=1$$ denoting noise and $$t=0$$ denoting clean action. The target $$\omega-a$$ is consistent with that time convention. See the [official model source](https://github.com/prachigarg23/self-supervised-continual-control/blob/main/src/openpi/models/pi05_fast.py#L164-L207). Environment time and flow time differ.

The training combines the FAST token cross-entropy and continuous flow objective for both demonstration streams:

$$
\mathcal L(D)=\mathcal L_{\mathrm{FAST}}(D)+\alpha\mathcal L_{\mathrm{flow}}(D),
\qquad
\mathcal L_{\mathrm{total}}=\mathcal L(D_{ES})+\lambda\mathcal L(D_{SS}).
$$

This is a compact restatement of the training principle, not a transcription of implementation code. The streams are sampled uniformly at a 1:1 ratio in expectation. The paper fine-tunes the backbone and action expert rather than relying solely on a LoRA adapter or flow loss.

<details markdown="1">
<summary>Implementation check: what is actually released?</summary>

The [official training repository](https://github.com/prachigarg23/self-supervised-continual-control) provides the paper configs, a RoboTwin submodule, datasets, and checkpoints. Its [training configuration](https://github.com/prachigarg23/self-supervised-continual-control/blob/main/src/openpi/training/config.py#L943-L979) names the main simulation config `pi05_FAST_robotwin_post_training_ES_SS`, initializes from the 10,000-step mid-training checkpoint, uses 6,000 update steps and batch size 64, enables FAST loss and sets the flow-loss coefficient to 10.0. The [data loader](https://github.com/prachigarg23/self-supervised-continual-control/blob/main/src/openpi/training/data_loader.py#L374-L449) concatenates the datasets and uses a weighted sampler with equal total mass for each stream; it samples with replacement rather than guaranteeing equal counts within every individual batch. The [model loss](https://github.com/prachigarg23/self-supervised-continual-control/blob/main/src/openpi/models/pi05_fast.py#L164-L207) masks CE to FAST tokens and blocks the flow queries from attending to the FAST token positions. The continuous expert predicts the action velocity; the release reports per-batch action tensors of shape $$[B,50,32]$$. The gear-insertion self-demo dataset is not released; that experiment's combined checkpoint is available. These are code-inspected details, not a claim that we have run the training.

</details>

## 4. Evaluation

### ALOHA: new hardware, existing semantics

The real-world experiment uses stationary ALOHA and 30 expert demonstrations of picking red or green blocks (15 of each). The dataset in Appendix Table 17 includes 14 self-demonstrations for this setup; the behavior analysis in Figure 5 discusses 15 base rollout attempts. The paper does not directly reconcile those two counts. At evaluation, the paper distinguishes successful execution (SR) from instruction-following (IF): correct pre-grasp target and correct post-grasp destination are assessed separately. An attempt may satisfy IF while failing SR.

| Training | New pick | Novel objects | Old pick/place | Laundry (partial success) |
|---|---:|---:|---:|---:|
| Expert only (multi-task) | 65% | 50% | 0% | 10% |
| Expert + self | 90% | 55% | 55% | 40% |
| Expert rehearsal oracle | 95% | 60% | 65% | 90% |

[Paper Tables 1 and 5](https://arxiv.org/html/2608.19490v2). In particular, post-grasp instruction following for pick-and-place rises from 0% with expert-only training to 90% with self-demonstrations. The rehearsal oracle is stronger on laundry; self-generated trajectories are not equivalent to demonstrations of successful expert behavior.

### RoboTwin: does the method also preserve prior tasks?

The authors first mid-train a π0.5 policy using 500 expert demonstrations across ten old tasks, then withhold those old demonstrations. For adaptation they provide 100 expert demonstrations of two new stacking tasks and collect 100 base-policy self-demonstrations, ten per old task. Each task has 50 evaluation seeds. Two environments are tested: E1 preserves the camera configuration; E2 changes the head-camera viewpoint while keeping the other cameras unchanged.

![SDGC measured results](/assets/images/research-notes/sdgc-results.svg)

*Figure 2. Replotted exact success rates from Tables 1–3. E1 and E2 are separate experiments; laundry in the real setup reports partial success.*

| Setting | Old tasks, expert only | Old tasks, expert + self | New tasks, expert only | New tasks, expert + self |
|---|---:|---:|---:|---:|
| E1 | 16.6 | 70.6 | 93.0 | 98.0 |
| E2 | 21.4 | 36.0 | 95.0 | 94.0 |

All values are percentages. The E1 base old-task success was 90.8%; self-demonstrations recover much of the loss but do not fully restore it. E2 shows smaller recovery from 21.4% to 36.0%, and the new-task result drops by one point. It is important not to present the method as universally beneficial.

The authors also examine a real gear-insertion task (60 new expert demos and 30 self-demos), with success increasing from 40% to 90% for seen gears and 10% to 20% for unseen gears. The old-trajectory rehearsal oracle in E1 reaches 85.6% on old tasks, versus 70.6% for self-demonstrations. On novel objects, the self-demonstration method scores 44.5%, less than expert-only 57.0%; better retention does not necessarily improve novel object handling.

## 5. What the experiment establishes

The data-collection policy supplies states resembling its own behavior under familiar tasks in the target environment. Training on those states and actions can reduce adaptation-induced forgetting without requiring the original pretraining dataset. The authors' offline-state relabeling ablation fails to achieve successful execution, indicating that coherent closed-loop trajectories matter in this setup.

However, the paper does not prove that failed rollouts are always useful, nor does it measure a general sample-efficiency advantage against reinforcement learning. The method needs target-hardware rollouts, a meaningful pretrained policy, and expert new-task data. Failure modes include repeatedly attempting to grasp an object already placed and carrying over unreliable grasp behavior. The real-robot filtering and the distinction between partial and full success must be retained when interpreting the reported gains.

For distribution-aligned trajectory adaptation, this approach is a replay-based baseline: keep the frozen policy's trajectories from its native target-environment occupancy and mix them with new expert demonstrations. A different question is whether available expert trajectories can be modified or selected so that they better match the base policy's action distribution. The current paper neither learns an energy-based trajectory model nor uses MCMC acceptance or reward-weighted trajectory selection.

## References and reconstruction

- [Garg et al., full paper v2 and supplementary material](https://arxiv.org/html/2608.19490v2)
- [Official project page](https://self-supervised-control.pages.dev/)

The figures are independently redrawn from the cited experiment protocol and tables. Selected released model, config and data loader sections were inspected; the figures remain independent explanatory reconstructions. No training reproduction was attempted.
