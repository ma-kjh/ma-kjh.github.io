---
layout: research-notes
title: "How Is π₀.₅ Fine-tuned on LIBERO?"
math_title: 'How Is $\pi_{0.5}$ Fine-tuned on LIBERO?'
subtitle: "From expert demonstrations to a flow-based robot policy"
note_authors:
  - name: "Jeonghyeon Kim"
    url: "https://ma-kjh.github.io/"
date: 2026-12-23
kind: "Research Note"
topic: "VLA"
math: true
summary: "A walkthrough of the official OpenPI supervised fine-tuning recipe for LIBERO."
tags: ["VLA", "Flow Matching", "LIBERO"]
permalink: /notes/pi05-libero-sft/
---

The OpenPI repository provides a pretrained vision-language-action (VLA) model called $$\pi_{0.5}$$. It also provides a model fine-tuned on LIBERO. I wanted to understand how the pretrained model becomes a policy for the LIBERO tasks.

This note describes the official OpenPI JAX training recipe, from the demonstration data to action generation at inference time. It does not report a new training run or evaluation.

## How does the training pipeline work?

We start from the pretrained `pi05_base` weights. Each LIBERO demonstration provides images, a task instruction, and a sequence of expert actions. For each training example, the model learns to produce a chunk of future actions using conditional flow matching.

<figure style="margin: 24px 0;" id="figure-1">
  <img src="{{ '/assets/images/research-notes/pi05-libero-training-pipeline-nanumsquare.svg' | relative_url }}" alt="Pretrained weights and processed LIBERO demonstrations enter supervised flow matching training, producing a fine-tuned checkpoint and normalization statistics for evaluation.">
  <figcaption><small><strong>Figure 1.</strong> The official LIBERO fine-tuning pipeline. The model is initialized from pretrained weights and trained on expert action chunks.</small></figcaption>
</figure>

The training stage does not require new simulator rollouts or a reward function. The simulator is used afterward to evaluate the policy in closed-loop execution. See the [OpenPI fine-tuning guide](https://github.com/Physical-Intelligence/openpi#fine-tuning-base-models-on-your-own-data).

## What does a training example look like?

OpenPI uses the [physical-intelligence/libero dataset](https://huggingface.co/datasets/physical-intelligence/libero). The πRL paper reports 1,692 demonstration trajectories in this dataset across four suites: Spatial, Object, Goal, and LIBERO-10 (Long). Each suite contains ten tasks. This is not the full LIBERO-90/130-task collection.

At a time step $$s$$ in a trajectory, we take the two camera images and the instruction $$c$$. We also take ten consecutive expert actions starting at that step.

$$
A_s=(a_s,a_{s+1},\ldots,a_{s+9})\in\mathbb{R}^{10\times 7}.
$$

| Item | Shape or description |
| --- | --- |
| Main camera | RGB, 224 × 224 |
| Wrist camera | RGB, 224 × 224 |
| Robot state in the data | 8 values |
| Instruction | Up to 200 tokens |
| Robot action | 7 values: translation (3), rotation (3), gripper (1) |
| Model action | 32 values after zero padding |
| Action horizon | 10 steps |

The official `pi05_libero` model uses `discrete_state_input=False`. The data loader supplies the robot state, but the configuration does not insert it into the language prefix. The $$\pi_{0.5}$$ action expert also does not consume the continuous state suffix used in π₀. This means that action prediction in this configuration is conditioned on the two images and the instruction, not the explicit robot-state values.

<figure style="margin: 24px 0;" id="figure-2">
  <img src="{{ '/assets/images/research-notes/pi05-libero-action-chunk-nanumsquare.svg' | relative_url }}" alt="A demonstration provides camera observations and instruction at a physical time step. Ten 7-dimensional actions are normalized and zero padded to a 10 by 32 model action chunk. Explicit robot state is excluded from the model input for this config.">
  <figcaption><small><strong>Figure 2.</strong> One training example and its 10-step action chunk. Each 7-dimensional action is padded to 32 dimensions.</small></figcaption>
</figure>

Source: [πRL, Section 5.2.1](https://arxiv.org/html/2510.25889v2), [LIBERO policy](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/policies/libero_policy.py), [model config](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/pi0_config.py), and [training config](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/training/config.py).

## Why normalize the actions?

The same model may be used on robots with different action ranges. OpenPI computes normalization statistics from the training demonstrations. In the $$\pi_{0.5}$$ recipe it uses the 1st and 99th percentiles of each action dimension. If $$a_j$$ is one action coordinate and $$Q_{p,j}$$ is its $$p$$-quantile, the normalized coordinate is

$$
z_j(a)=2\frac{a_j-Q_{0.01,j}}{Q_{0.99,j}-Q_{0.01,j}+10^{-6}}-1.
$$

The 1st percentile maps to −1. The 99th percentile maps to approximately +1. Values outside that range are not clipped. The LIBERO $$\pi_{0.5}$$ config also disables the additional delta-action transform.

<details>
<summary>Example and inverse transform</summary>
<p>Suppose the lower and upper quantiles for a coordinate are −0.04 and 0.06. A normalized value of zero corresponds to approximately 0.01 in the original action space. These are illustrative values, not measured LIBERO statistics.</p>

$$
a_j=\frac{z_j+1}{2}(Q_{0.99,j}-Q_{0.01,j}+10^{-6})+Q_{0.01,j}.
$$

<p>At inference time OpenPI converts the generated actions back to the original action range and keeps the seven coordinates used by the LIBERO controller.</p>
</details>

Source: [normalization implementation](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/transforms.py) and [normalization guide](https://github.com/Physical-Intelligence/openpi/blob/main/docs/norm_stats.md).

## What does $$\pi_{0.5}$$ predict?

Unlike an autoregressive language model, $$\pi_{0.5}$$ does not generate one discrete action token at a time. It predicts a vector field that transforms noise into an action chunk. The action expert conditions on the vision-language representation of the images and instruction. The flow time conditions the action expert through adaptive RMS normalization.

<figure style="margin: 24px 0;" id="figure-3">
  <img src="{{ '/assets/images/research-notes/pi05-libero-flow-matching-nanumsquare.svg' | relative_url }}" alt="Main and wrist images and language instructions form a multimodal prefix. Expert actions and Gaussian noise form a noisy action chunk. The action expert predicts a velocity, compared with noise minus expert action in a mean squared error loss.">
  <figcaption><small><strong>Figure 3.</strong> Conditional flow matching during training. The action expert predicts a velocity for the entire noisy action chunk.</small></figcaption>
</figure>

### The flow matching objective

Let $$A$$ be the normalized and padded expert chunk in $$\mathbb{R}^{10\times32}$$. We generate Gaussian noise of the same shape. Flow time $$t$$ is sampled per training example. It is different from the physical robot time step $$s$$.

$$
\epsilon\sim\mathcal N(0,I),\qquad \tilde t\sim\operatorname{Beta}(1.5,1),\qquad t=0.999\tilde t+0.001.
$$

OpenPI interpolates between the expert actions and the noise:

$$
x_t=(1-t)A+t\epsilon,\qquad u_t=\epsilon-A.
$$

In the OpenPI code, $$t=1$$ is noise and $$t=0$$ is the target action distribution. The learning objective is the mean squared error between the predicted velocity and the target velocity $$u_t$$. With $$o$$ denoting the image observations,

$$
\mathcal L_{\mathrm{FM}}(\theta)=\mathbb E\left[\frac{\left\|v_\theta(x_t,t;o,c)-(\epsilon-A)\right\|_F^2}{10\times32}\right].
$$

The expectation is over the training examples, noise, and flow time. All ten actions are learned together. The JAX implementation averages the squared error over the action dimensions, horizon and batch.

Source: [OpenPI model implementation](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/pi0.py) and [training step](https://github.com/Physical-Intelligence/openpi/blob/main/scripts/train.py).

## What training configuration does OpenPI use?

The official `pi05_libero` recipe uses full fine-tuning. It is not LoRA or action-expert-only training. The weight loader starts from `pi05_base/params` and the freeze filter is empty.

| Hyperparameter | Setting |
| --- | ---: |
| Global batch size | 256 |
| Training steps | 30,000 |
| Warmup steps | 10,000 |
| Peak learning rate | 5 × 10⁻⁵ |
| Final learning rate | 5 × 10⁻⁵ |
| Optimizer | AdamW |
| Gradient clipping norm | 1.0 |
| EMA decay | 0.999 |
| Action horizon | 10 steps |
| Default seed | 42 |

The specified cosine schedule has the same peak and final learning rate. After warmup, the rate therefore stays at 5 × 10⁻⁵. The configured training budget corresponds to 7,680,000 training-example presentations (30,000 × 256). Demonstrations are reused and each trajectory supplies many examples. This is not the number of independent trajectories.

<details>
<summary>Official reproduction commands (JAX)</summary>

{% highlight bash %}
uv run scripts/compute_norm_stats.py --config-name pi05_libero

XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
  uv run scripts/train.py pi05_libero --exp-name=libero_sft_reproduction_v1

uv run scripts/serve_policy.py policy:checkpoint \
  --policy.config=pi05_libero \
  --policy.dir=/path/to/saved/checkpoint
{% endhighlight %}

<p>These are commands for reproducing the published recipe in a properly configured OpenPI environment. This note does not describe a newly executed run. The published repository does not establish every runtime detail or the precise wall-clock training time for the released checkpoint.</p>
</details>

Source: [official training config](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/training/config.py) and [fine-tuning guide](https://github.com/Physical-Intelligence/openpi#fine-tuning-base-models-on-your-own-data).

## How does the policy generate actions at evaluation time?

The expert action chunk is no longer given to the model. The current images and task instruction remain fixed while the action expert starts from Gaussian noise. OpenPI integrates the learned field backward from $$t=1$$ to $$t=0$$. The default implementation uses ten Euler steps.

$$
x_1\sim\mathcal N(0,I),\qquad x_{t-h}=x_t-h\,v_\theta(x_t,t;o,c),\qquad h=\frac{1}{10}.
$$

A model prediction contains ten future actions. The official LIBERO client executes the first five and then obtains new observations before generating the next chunk.

<figure style="margin: 24px 0;" id="figure-4">
  <img src="{{ '/assets/images/research-notes/pi05-libero-inference-nanumsquare.svg' | relative_url }}" alt="Gaussian noise at flow time one is transformed by ten reverse Euler steps into a 10 by 32 action chunk, inverse normalization recovers 10 by 7 and the first five actions are executed before collecting observations and replanning.">
  <figcaption><small><strong>Figure 4.</strong> Action generation and closed-loop execution. Ten flow integration steps generate an action chunk. Five robot actions are executed before replanning.</small></figcaption>
</figure>

<p><small>Image credit: cropped simulator views in Figures 1, 2, and 4 and the instruction in Figure 2 are from <a href="https://huggingface.co/datasets/physical-intelligence/libero">Physical Intelligence / LIBERO</a> (episode 0, frames 35 and 40, <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>). The views illustrate an expert demonstration, not a rollout from a new evaluation.</small></p>

This distinction is useful: the number of flow integration steps is not the action horizon. Both happen to be ten in this setup.

The official LIBERO client uses maximum episode lengths of 220, 280, 300, and 520 control steps for Spatial, Object, Goal, and LIBERO-10, respectively. See the [evaluation client](https://github.com/Physical-Intelligence/openpi/blob/main/examples/libero/main.py).

## How well does the released checkpoint perform?

The official OpenPI repository reports the following results after 30,000 steps of supervised fine-tuning.

| LIBERO suite | Reported success rate |
| --- | ---: |
| Spatial | 98.8% |
| Object | 98.2% |
| Goal | 98.0% |
| LIBERO-10 (Long) | 92.4% |
| Average | **96.85%** |

These are the scores reported in the [official LIBERO evaluation README](https://github.com/Physical-Intelligence/openpi/blob/main/examples/libero/README.md). They are not independently reproduced results in this note.

## Takeaways

- OpenPI fine-tunes the pretrained $$\pi_{0.5}$$ model on LIBERO demonstrations using conditional flow matching.
- Each training example contains a 10-step action chunk. The model uses the full padded action dimensions during training.
- Inference starts from noise and generates a new action chunk. The LIBERO client executes five actions before making another prediction.
