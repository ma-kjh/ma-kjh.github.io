---
layout: research-notes
title: "PPO for π₀.₅ from A to Z: One Action Chunk Through the RLinf Code"
math_title: 'PPO for $\pi_{0.5}$ from A to Z: One Action Chunk Through the RLinf Code'
subtitle: "From the config file to the weight update, with the numbers at every step"
note_authors:
  - name: "Jeonghyeon Kim"
    url: "https://ma-kjh.github.io/"
date: 2026-12-28
kind: "Research Note"
topic: "VLA"
math: true
summary: "A code-level walk through PPO fine-tuning of π₀.₅ on LIBERO: rollout, reward, mask, GAE, log-probability, clipped loss, optimizer, evaluation, and a one-file version that runs on a CPU."
tags: ["VLA", "PPO", "Reinforcement Learning", "Flow Matching", "RLinf", "π₀.₅", "LIBERO"]
permalink: /notes/ppo-pi05-code/
---

**Proximal Policy Optimization (PPO)** takes a policy $$\pi_\theta$$ and an environment as input and outputs new weights $$\theta$$ with a higher expected return. Here the policy is $$\pi_{0.5}$$ after supervised fine-tuning (SFT), and the environment is the LIBERO simulator:

$$
a_{t:t+9} \sim \pi_\theta(\,\cdot \mid I_t^{\text{main}}, I_t^{\text{wrist}}, \ell\,), \qquad a \in \mathbb{R}^{10 \times 7}.
$$

- $$I_t^{\text{main}}, I_t^{\text{wrist}}$$: images of the fixed camera and the wrist camera
- $$\ell$$: language instruction
- $$a_{t:t+9}$$: an **action chunk**, 10 actions of 7 numbers each (3 for translation, 3 for rotation, 1 for the gripper)

This note follows **one action chunk** through the open RLinf code, from the config file to the weight update, and gives the numbers at each step. The numbers come from calling RLinf's own functions. The derivation of the Flow-SDE formulas, the alternative Flow-Noise, and the results of the paper are in [PPO for VLA Policies](/notes/ppo-vla-pi0/).

## Sources

**Method:** Chen et al., *$$\pi_{\texttt{RL}}$$: Online RL Fine-tuning for Flow-based Vision-Language-Action Models*, 2025. [Paper](https://arxiv.org/abs/2510.25889)

**Code:** RLinf, commit `6bdb3a9`. [Repository](https://github.com/RLinf/RLinf/tree/6bdb3a99864dc93bb5076e5167118ca78e97d066) · [Config](https://github.com/RLinf/RLinf/blob/6bdb3a99864dc93bb5076e5167118ca78e97d066/examples/embodiment/config/libero_10_ppo_openpi_pi05.yaml)

**Algorithm:** Schulman et al., *Proximal Policy Optimization Algorithms*, 2017. [Paper](https://arxiv.org/abs/1707.06347) · Schulman et al., *High-Dimensional Continuous Control Using Generalized Advantage Estimation*, 2015. [Paper](https://arxiv.org/abs/1506.02438)

## The terms, on one episode

The task is "put both moka pots on the stove", from LIBERO-Long. One attempt of the robot is an **episode**.

| Term | Meaning | In this episode |
| --- | --- | --- |
| Observation $$o_t$$ | input of the policy | two images and the instruction |
| Action chunk $$a_t$$ | output of the policy | 10 actions, executed one after another |
| Reward $$r_t$$ | feedback of the environment for the chunk | 1 at the chunk in which the task succeeds, otherwise 0 |
| Return | discounted sum of future rewards | $$0.99^{k}$$ if success comes $$k$$ chunks later |
| Value $$V(o_t)$$ | the return that the critic predicts from $$o_t$$ | 0.5: success is about as likely as failure |
| Advantage $$A_t$$ | how much better the chunk was than the critic expected | positive if the chance of success went up |
| Rollout | running the policy to collect episodes | at most 48 chunks (480 actions) per episode |

SFT needs the right action for every observation. PPO does not: it samples a chunk, sees whether the outcome was better or worse than expected, and makes that chunk more or less likely.

## Why PPO needs a probability

This section follows **one of the 70 numbers** of a chunk.

### The question that PPO asks

After an update, PPO asks: is the *same* chunk now more likely or less likely than before? The answer is the ratio

$$
\rho = \frac{\pi_{\theta}(a_t \mid o_t)}{\pi_{\theta_{\text{old}}}(a_t \mid o_t)}.
$$

$$\rho = 1.1$$ means 10% more likely, $$\rho = 0.9$$ means 10% less likely. To compute $$\rho$$, both probabilities must be known as numbers.

### The model does not output a probability

<figure style="margin: 24px 0;" id="figure-1">
  <img src="{{ '/assets/images/research-notes/ppo-pi05-code-output.webp' | relative_url }}" alt="A language model outputs a probability for each word. The action model takes a start noise and outputs only the value 0.358.">
  <figcaption><small><strong>Figure 1.</strong> A language model gives a probability for every word (the percentages are invented). The action model gives a value and no probability.</small></figcaption>
</figure>

$$\pi_{0.5}$$ starts from random noise and removes it in 5 steps. Each step is a fixed calculation: the same start noise always gives the same action. The result here is 0.358. A probability of 0.358 exists, because the start noise is random, but computing it through all 5 steps is hard.

### The solution: add a known noise in one step

<figure style="margin: 24px 0;" id="figure-2">
  <img src="{{ '/assets/images/research-notes/ppo-pi05-code-onestep.webp' | relative_url }}" alt="Five denoise steps from 0.800 to 0.320. In the random step the model computes the mean 0.455, a noise of minus 0.6 times 0.274 is added, and the next value is 0.291.">
  <figcaption><small><strong>Figure 2.</strong> The values on the way from noise to action. Four steps are fixed. In the red step the model gives only the mean, and the code adds noise.</small></figcaption>
</figure>

RLinf makes one of the 5 steps random. In this step the model computes 0.455, and the code adds a Gaussian noise with standard deviation 0.274. The draw was $$-0.6$$, so the next value is $$0.455 - 0.6 \times 0.274 = 0.291$$.

The value 0.291 is therefore a sample from a Gaussian with **known** mean and **known** standard deviation. Its probability density follows from the formula:

$$
p(0.291) = \frac{1}{0.274\sqrt{2\pi}}\,\exp\Big(-\frac{(0.291-0.455)^2}{2 \times 0.274^2}\Big) = 1.217.
$$

The noise was added by the code, so the code knows its probability. The other four steps are fixed and add nothing. The noise has a second use: it makes the robot try slightly different actions.

### The update moves the mean

<figure style="margin: 24px 0;" id="figure-3">
  <img src="{{ '/assets/images/research-notes/ppo-pi05-code-move.webp' | relative_url }}" alt="The stored value 0.291 with the old and the new curve. After a good result the mean moves closer and the ratio is 1.106. After a bad result it moves away and the ratio is 0.869.">
  <figcaption><small><strong>Figure 3.</strong> The stored value stays at 0.291. The dashed curve is the old model. The new means 0.400 and 0.510 are chosen for illustration.</small></figcaption>
</figure>

An update changes the weights, and so the mean that the model computes. The stored 0.291 does not change.

- **Good result** ($$A > 0$$): the mean moves towards 0.291. The density rises from 1.217 to 1.345, and $$\rho = 1.106$$.
- **Bad result** ($$A < 0$$): the mean moves away from 0.291. The density falls to 1.057, and $$\rho = 0.869$$.

This is what "make the chunk more likely" means in numbers. The push ends when $$\rho$$ has passed 1.2 for a good chunk or 0.8 for a bad one. Step 5 shows how the loss does this.

A real chunk has 70 such numbers. Their log densities are added, so $$\rho = \exp(\log \pi_\theta - \log \pi_{\theta_{\text{old}}})$$. The random step is the only part of PPO that is special to flow policies. Everything after $$\rho$$ is ordinary PPO.

## One iteration

<figure style="margin: 24px 0;" id="figure-4">
  <img src="{{ '/assets/images/research-notes/ppo-pi05-code-loop.webp' | relative_url }}" alt="Loop of one PPO iteration: rollout, mask and advantage, shuffled batches, replay of the stored denoise step, loss, optimizer step, and weight sync, with the tensor shapes.">
  <figcaption><small><strong>Figure 4.</strong> One iteration with the LIBERO-Long config. The chunk and what is needed to score it again are stored during the rollout. The update never samples an action.</small></figcaption>
</figure>

`examples/embodiment/train_embodied_agent.py` starts three groups of workers, and `EmbodiedRunner` repeats the loop up to 1,000 times. All paths below are inside `rlinf/`.

| Step | File | Function |
| --- | --- | --- |
| Loop | `runners/embodied_runner.py` | `_run_steps` |
| Sample a chunk | `models/embodiment/openpi/tasks/rl.py` | `_predict_train` |
| Noise and log-probability | `models/embodiment/openpi/sampling/rl_sampler.py` | `sample_mean_var`, `gaussian_logprob` |
| Execute it, give the reward | `envs/sim/libero/libero_env.py` | `chunk_step`, `_calc_step_reward` |
| Mask | `utils/utils.py` | `compute_trajectory_loss_mask` |
| Advantage | `algorithms/advantages.py` | `compute_gae_advantages_and_returns` |
| Batches, update loop | `workers/actor/embodied_fsdp_actor_worker.py` | `_order_training_batch`, `_run_policy_updates` |
| Score the chunk again | `models/embodiment/openpi/tasks/rl.py` | `default_forward` |
| Loss | `algorithms/losses.py` | `compute_ppo_actor_loss`, `compute_ppo_critic_loss` |

## The config

The values are from `libero_10_ppo_openpi_pi05.yaml` and `model/pi0_5.yaml`. "10" in the file name is LIBERO-Long, which has 10 tasks.

```yaml
# how much data per iteration
rollout_epoch: 8              # every environment runs 8 episodes
total_num_envs: 64            # 64 parallel simulators, 512 episodes
max_episode_steps: 480        # 48 chunks of 10 actions
# how to use it
update_epoch: 4               # go through the data 4 times
global_batch_size: 2048       # rows per optimizer step
micro_batch_size: 128         # rows per forward pass
# PPO
gamma: 0.99
gae_lambda: 0.95
clip_ratio_low: 0.2           # ratio clipped to [0.8, 1.2]
clip_ratio_high: 0.2
value_clip: 0.2
huber_delta: 10.0
entropy_bonus: 0
logprob_type: chunk_level     # one ratio per chunk, not per number
reward_type: chunk_level
# optimizer
lr: 5.0e-6                    # action expert
value_lr: 1.0e-4              # value head, 20 times larger
clip_grad: 1.0
# flow policy
num_steps: 5                  # denoise steps
noise_method: flow_sde
noise_level: 0.5
value_after_vlm: True         # the critic reads the VLM output
```

The arithmetic of one iteration:

$$
\begin{aligned}
64 \times 8 = 512\ \text{episodes}, &\qquad 512 \times 48 = 24{,}576\ \text{chunks}, \\
24{,}576 / 2{,}048 = 12\ \text{batches}, &\qquad 12 \times 4 = 48\ \text{optimizer steps}.
\end{aligned}
$$

## Step 1. Rollout

### From observation to model input

`openpi/policies/libero_policy.py` builds the input. The fixed camera and the wrist camera fill two of the three image slots. The third is zeros and masked out. The instruction becomes tokens.

**The robot state is not an input.** The original $$\pi_{0.5}$$ writes the state into the prompt as text. The LIBERO config sets `discrete_state_input=False`, and $$\pi_{0.5}$$ has no other path for it. In a test with a small copy of the model and a fixed prompt, changing the state by 5 units changed the log-probabilities by exactly 0. The policy and the critic must read the arm pose from the images.

### From noise to action

`_predict_train` runs the vision-language model (VLM) once, keeps its key-value cache, and calls the small action expert 5 times. Shortened:

```python
# VLM, once. The critic reads its output
prefix_out, prefix_mask, kv_cache = self.build_prefix_cache(obs)
value = value_from_prefix(self.value_head, prefix_out, prefix_mask)

chosen = random.randint(0, num_steps - 1)       # one for the batch
x_t, chains = noise, [noise]                    # noise: [B, 10, 32]
for idx in range(num_steps):                    # t = 1.0, ..., 0.2
    method = "flow_sde" if idx == chosen else "flow_ode"
    v_t = velocity(x_t, t[idx], kv_cache)       # action expert
    mean, std = sample_mean_var(x_t, v_t, idx, noise_method=method, ...)
    x_t = mean + torch.randn_like(x_t) * std    # std = 0 if not chosen
    chains.append(x_t)
logp = gaussian_logprob(chains[chosen + 1], mean_c, std_c)
prev_logprobs = logp[:, :10, :7]
```

`mean_c` and `std_c` stand for the values at the chosen step. The network predicts the velocity $$v$$. From it, the code gets the predicted clean action $$\hat{x}_0 = x_t - t\,v$$ and the predicted noise $$\hat{x}_1 = x_t + (1-t)\,v$$, and mixes them to reach the next time $$t - \delta$$ with $$\delta = 0.2$$:

$$
\text{mean} = \big(1-(t-\delta)\big)\,\hat{x}_0 + \Big((t-\delta) - \frac{\sigma_t^2\,\delta}{2t}\Big)\hat{x}_1, \qquad \text{std} = \sigma_t\sqrt{\delta}, \qquad \sigma_t = 0.5\sqrt{\frac{t}{1-t}}.
$$

In a deterministic step $$\sigma_t = 0$$. At $$t = 1$$ the code replaces $$1-t$$ by 0.2 to avoid a division by zero.

### The numbers

This is one of the 70 numbers in a chunk: the first translation value of the first action. Step 2 was drawn as the random step. For the velocity, the example uses a formula instead of the network: the exact flow for actions that are Gaussian with mean 0.30 and standard deviation 0.15.

| Step | $$t$$ | $$x_t$$ | $$v$$ | mean | std | next $$x$$ |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 1.0 | 0.8000 | 0.5000 | 0.7000 | 0 | 0.7000 |
| 1 | 0.8 | 0.7000 | 0.4944 | 0.6011 | 0 | 0.6011 |
| **2** | **0.6** | **0.6011** | **0.4820** | **0.4551** | **0.2739** | **0.2908** |
| 3 | 0.4 | 0.2908 | −0.0453 | 0.2998 | 0 | 0.2998 |
| 4 | 0.2 | 0.2998 | −0.0998 | 0.3198 | 0 | 0.3198 |

In step 2 the random draw was −0.60, so the next value is $$0.4551 - 0.60 \times 0.2739 = 0.2908$$. The final action is 0.3198. Without noise it would be 0.3580. This difference is the exploration.

<figure style="margin: 24px 0;" id="figure-5">
  <img src="{{ '/assets/images/research-notes/ppo-pi05-code-chunk.webp' | relative_url }}" alt="One action value over the five denoise steps with and without the random step, and the shift of the mean per noise standard deviation for each random step.">
  <figcaption><small><strong>Figure 5.</strong> <strong>a</strong> The example of the table. The red shape is the Gaussian from which step 2 draws, and the red point is the draw. <strong>b</strong> How far the mean moves, in units of the noise, when the velocity changes by 1. The section on scoring the chunk again uses this number.</small></figcaption>
</figure>

The log-probability of the draw is

$$
-\log 0.2739 - \tfrac{1}{2}\log 2\pi - \tfrac{1}{2}(-0.60)^2 = 1.295 - 0.919 - 0.180 = 0.196.
$$

It can be positive because it is the log of a density. The sum over all $$10 \times 7$$ numbers of this chunk is **−12.981**. This is $$\log \pi_{\theta_{\text{old}}}$$.

The model works with 32 numbers per action and LIBERO uses 7. All 32 receive noise, but only the first 7 enter the log-probability.

### What is stored

| Tensor | Shape | Use in the update |
| --- | --- | --- |
| `chains` | [B, 6, 10, 32] | all states from noise to action |
| `denoise_inds` | [B, 5] | which step was random (here 2) |
| `prev_logprobs` | [B, 10, 7] | $$\log \pi_{\theta_{\text{old}}}$$ |
| `prev_values` | [B, 1] | $$V_{\text{old}}(o_t)$$ |
| images, tokens | | to run the network again |

### Execute and reward

The 10 actions run in the simulator without looking at a new image. `_calc_step_reward` then gives

$$
r = c_r \times (\text{success now} - \text{success before}),
$$

where $$c_r$$ is `reward_coef`, here 1.0, so the reward is +1 once, at the first success. There is no reward for getting closer. An episode that ends without success has only zeros.

## Step 2. Mask and advantage

The advantage answers one question per chunk: **did this chunk make success more or less likely than the critic expected?** Figure 6 shows it for a simplified task with one pot.

<figure style="margin: 24px 0;" id="figure-6">
  <img src="{{ '/assets/images/research-notes/ppo-pi05-code-episode.webp' | relative_url }}" alt="Robot cartoon of two episodes. In A the robot lifts a pot onto the stove and all advantages are positive. In C it misses the pot, the pot falls over, and all advantages are negative.">
  <figcaption><small><strong>Figure 6.</strong> Two episodes with the numbers of the table below. The blue bar is the value that the critic gives before the chunk. Drawings are illustrations, not simulator images. For C, chunks 1, 3 and 5 are shown.</small></figcaption>
</figure>

In episode A, reaching the pot raised the expectation from 0.50 to 0.60. That is a good surprise, and two more follow, so the chunk gets +0.452. In episode C, missing the pot lowered the expectation from 0.50 to 0.45, and it went on falling. That chunk gets −0.451. The environment gave **no reward** in either of these chunks. The critic turns one reward at the end into a signal for every chunk.

The environments do not reset when an episode succeeds. All of them run the full 48 chunks, and the chunks after the first success are masked. The table has three short episodes of 5 chunks. A succeeds in chunk 3, B succeeds in chunk 5, and C runs out of time.

| | Chunk 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- |
| **A** reward | 0 | 0 | 1 | | |
| $$V$$ | 0.50 | 0.60 | 0.80 | masked | masked |
| $$A_t$$ | 0.452 | 0.380 | 0.200 | | |
| normalized | 0.955 | 0.755 | 0.251 | | |
| **B** reward | 0 | 0 | 0 | 0 | 1 |
| $$V$$ | 0.50 | 0.40 | 0.50 | 0.60 | 0.90 |
| $$A_t$$ | 0.389 | 0.524 | 0.456 | 0.385 | 0.100 |
| normalized | 0.780 | 1.158 | 0.968 | 0.769 | −0.029 |
| **C** reward | 0 | 0 | 0 | 0 | 0 |
| $$V$$ | 0.50 | 0.45 | 0.30 | 0.20 | 0.10 |
| $$A_t$$ | −0.451 | −0.422 | −0.285 | −0.195 | −0.100 |
| normalized | −1.570 | −1.488 | −1.107 | −0.854 | −0.588 |

Generalized advantage estimation (GAE) works backwards through the episode:

$$
\delta_t = r_t + 0.99\,V_{t+1} - V_t, \qquad A_t = \delta_t + 0.99 \times 0.95\,A_{t+1}.
$$

For episode A, from the end:

- Chunk 3 is the last, so there is no next value: $$\delta_3 = 1 - 0.80 = 0.200$$ and $$A_3 = 0.200$$.
- Chunk 2: $$\delta_2 = 0.99 \times 0.80 - 0.60 = 0.192$$ and $$A_2 = 0.192 + 0.9405 \times 0.200 = 0.380$$.
- Chunk 1: $$\delta_1 = 0.99 \times 0.60 - 0.50 = 0.094$$ and $$A_1 = 0.094 + 0.9405 \times 0.380 = 0.452$$.

The code does the same, one line per step. The comments show chunk 2 of episode A, in which the robot lifts the pot:

```python
for step in reversed(range(T)):
    alive = ~dones[step + 1]  # True: the episode goes on
    # the surprise: 0 + 0.99*0.80 - 0.60 = 0.192
    next_v = values[step + 1] * alive
    delta = rewards[step] + gamma * next_v - values[step]
    # add later surprises: 0.192 + 0.9405*0.200 = 0.380
    gae = delta + gamma * gae_lambda * alive * gae
    # target of the critic: 0.380 + 0.60 = 0.980
    returns[step] = gae + values[step]
advantages = returns - values[:-1]
```

`returns` is the target for the critic. For A it is 0.952, 0.980, 1.000. The advantages are then **normalized** over all unmasked chunks: subtract the mean, divide by the standard deviation.

Two details matter:

- **The last chunk of B is worth −0.029 after normalization**, although it contains the success. The critic already expected 0.90, so the chunk added little. Credit goes to the chunks where the expected outcome changed.
- **A timeout counts as an end with value 0** (`auto_reset: False`). C is treated as a failure, even if it was one second away from success.

## Step 3. Batches

The tensors [48, 512, …] are flattened to 24,576 rows and shuffled once. The rows are split into 12 batches of 2,048, and each batch into 16 micro-batches of 128. The 4 epochs use the same 12 batches in the same order. Neighbouring chunks of one episode end up in different batches, which makes the gradients less correlated.

Masked rows stay in the batch. They cost a forward pass and contribute no loss. If all episodes succeeded halfway, half of the computation would be spent on them.

## Step 4. Score the same chunk again

The robot has already tried the chunk. The update asks: **would the new weights try the same thing more often or less often?**

<figure style="margin: 24px 0;" id="figure-7">
  <img src="{{ '/assets/images/research-notes/ppo-pi05-code-ratio.webp' | relative_url }}" alt="Two bell curves with the same stored value 0.291. Its height is 1.217 under the old weights and 1.345 under the new weights.">
  <figcaption><small><strong>Figure 7.</strong> One of the 70 numbers, at the random step. Left: the robot drew 0.291 from the bell curve of the old weights. Right: an update moved the curve towards that value (new mean 0.400, chosen for illustration). The red line shows the density of the stored value.</small></figcaption>
</figure>

The stored number stays at 0.291. The curve moves. The height at 0.291 grows from 1.217 to 1.345, so $$\rho = 1.345 / 1.217 = 1.106$$: this value is now 10.6% more likely. The curve of a bad chunk moves away from the stored value, and $$\rho$$ falls below 1. A real chunk has 70 such numbers, and its ratio is the product of the 70 ratios.

The update never samples. `default_forward` takes the state before the random step and the state after it from `chains`, and asks: what probability does the *current* network give to this jump?

```python
x_before = chains[row, denoise_ind]            # 0.6011 in the example
x_after  = chains[row, denoise_ind + 1]        # 0.2908
v_t = velocity(x_before, t[denoise_ind], kv_cache)  # current weights
mean, std = sample_mean_var(x_before, v_t, denoise_ind, ...)
logprobs = gaussian_logprob(x_after, mean, std)[:, :10, :7]
```

Only this one step is computed, so the update needs 1 call of the action expert, not 5.

Before the first optimizer step the weights have not changed, so the ratio must be 1. With RLinf's class and a small transformer, the largest difference between the stored and the recomputed log-probability was exactly 0. **This is the first check for an implementation of PPO.** If it fails, images, normalization, dropout, or numerical precision differ between rollout and update.

After some updates the network predicts slightly different velocities. If every velocity in the example moves by a random amount of size 0.02, the new log-probability is −13.036, and

$$
\rho = \exp(-13.036 + 12.981) = 0.946.
$$

A small change in 70 numbers adds up to a 5% change in the ratio. With size 0.05 the ratio is 0.829, close to the limit of 0.8.

### The random step decides how strongly the ratio reacts

A change $$\Delta v$$ of the velocity shifts the mean by $$c\,\Delta v$$. What counts for the ratio is this shift relative to the noise, $$\lvert c\rvert/\text{std}$$.

| Random step | $$t$$ | std | $$\lvert c\rvert$$ | $$\lvert c\rvert/\text{std}$$ | Spread of the final action |
| --- | --- | --- | --- | --- | --- |
| 0 | 1.0 | 0.500 | 0.200 | 0.40 | 0.045 |
| 1 | 0.8 | 0.447 | 0.225 | 0.50 | 0.054 |
| 2 | 0.6 | 0.274 | 0.225 | 0.82 | 0.049 |
| 3 | 0.4 | 0.183 | 0.225 | 1.23 | 0.060 |
| 4 | 0.2 | 0.112 | 0.225 | 2.01 | 0.112 |

The last column is the standard deviation of the example's final action when only the noise of the random step changes (20,000 samples). It depends on the example. The other columns depend only on the config.

The same change of the network moves the log-ratio 5 times more when step 4 was random than when step 0 was. The KL divergence grows with the square, so by a factor of 25. In step 4 the noise also goes straight into the action, because no denoising follows. Chunks scored at late steps therefore reach the clip limit first.

## Step 5. The loss

### Actor

The optimizer always walks downhill on the loss, like a ball on a slope. PPO builds the slope so that downhill means "more of the good chunk" or "less of the bad chunk", and makes it flat once the chunk has changed enough.

<figure style="margin: 24px 0;" id="figure-8">
  <img src="{{ '/assets/images/research-notes/ppo-pi05-code-actor.webp' | relative_url }}" alt="Actor loss against the ratio. For the good chunk the loss falls until ratio 1.2 and is flat after it. For the bad chunk the loss falls towards ratio 0.8 and is flat below it.">
  <figcaption><small><strong>Figure 8.</strong> The actor loss of two chunks, drawn to scale. Left: reaching the pot (A1). Right: missing the pot (C1). The balls are the five cases of the table below. The arrows show the direction in which the loss of this chunk pushes the ratio.</small></figcaption>
</figure>

- **Good chunk.** The ball rolls to the right, so the chunk becomes more likely. At $$\rho = 1.2$$ the ground is flat and the push ends.
- **Bad chunk.** The ball rolls to the left, so the chunk becomes less likely. The push ends at $$\rho = 0.8$$.
- **The limit is not a wall.** A ball can still land beyond 1.2 or 0.8, because one optimizer step can be too long and other chunks move the same weights.
- **The steepness is the size of the advantage.** Missing the pot (1.570) pushes harder than reaching it (0.955).
- **Why stop?** The advantage was measured with the old policy. If the policy moves far away, this measurement no longer applies, so PPO collects new episodes first.

As a formula, with one ratio per chunk from the sum of its 70 log-probabilities:

$$
L_{\text{actor}} = \max\big(-A\rho,\; -A\,\text{clip}(\rho, 0.8, 1.2)\big).
$$

| Chunk | $$A$$ | $$\rho$$ | $$-A\rho$$ | clipped | Loss | Gradient |
| --- | --- | --- | --- | --- | --- | --- |
| A1, small change | 0.955 | 0.946 | −0.904 | −0.904 | −0.904 | raises $$\rho$$ |
| A1, already much more likely | 0.955 | 1.350 | −1.289 | −1.146 | −1.146 | **zero** |
| C1, small change | −1.570 | 0.946 | 1.486 | 1.486 | 1.486 | lowers $$\rho$$ |
| C1, already much less likely | −1.570 | 0.700 | 1.099 | 1.256 | 1.256 | **zero** |
| C1, moved the wrong way | −1.570 | 1.350 | 2.119 | 1.884 | 2.119 | lowers $$\rho$$ |

The clip removes the gradient only when the chunk has already moved far enough in the *right* direction. In the last row the ratio is also outside the range, but the gradient stays, so PPO can repair the mistake.

```python
# A1 (reaches the pot, A = 0.955): first case | second case of the table
# did it get more likely?              -0.055 |  0.300
log_ratio = logprobs - old_logprobs
# by what factor?                       0.946 |  1.350
ratio = torch.exp(log_ratio)
# stop counting at 1.2                  0.946 |  1.200
clipped_ratio = torch.clamp(ratio, 0.8, 1.2)
# the slope in Figure 8                -0.904 | -1.289
slope = -advantages * ratio
# the flat part                        -0.904 | -1.146
flat = -advantages * clipped_ratio
# the higher one counts                -0.904 | -1.146
loss = torch.max(slope, flat)
# mean over the chunks that are not masked
policy_loss = masked_mean(loss, loss_mask)
```

The names `slope` and `flat` are mine. RLinf calls them `policy_loss1` and `policy_loss2`. The minus sign is there because the optimizer minimizes: a good chunk must have a *lower* loss when it is more likely. The value of the loss itself means little. Only its slope moves the weights.

### Critic

The critic learns to predict better next time. Before chunk 1 of episode A it said 0.50. The episode then succeeded, and the target is 0.952. The loss pulls the prediction towards the target. The pull ends once the prediction has moved by 0.2 in this iteration.

<figure style="margin: 24px 0;" id="figure-9">
  <img src="{{ '/assets/images/research-notes/ppo-pi05-code-critic.webp' | relative_url }}" alt="Number line of the critic value with the old value 0.50, the allowed zone from 0.30 to 0.70, and the target 0.952. A prediction of 0.56 is pulled to the target, a prediction of 0.80 is not.">
  <figcaption><small><strong>Figure 9.</strong> The critic loss for A1. The balls are two possible new predictions. At 0.56 the loss still pulls to the right. At 0.80 the prediction has left the allowed zone and the gradient is zero.</small></figcaption>
</figure>

```python
# new prediction                         0.56  | 0.80
# keep it inside the allowed zone        0.56  | 0.70
clipped = prev_values + (values - prev_values).clamp(-0.2, 0.2)
# error of the prediction itself         0.077 | 0.011
loss_original = huber_loss(returns - values, 10.0)
# error of the clipped prediction        0.077 | 0.032
loss_clipped = huber_loss(returns - clipped, 10.0)
# the larger one counts                  0.077 | 0.032
value_loss = torch.max(loss_original, loss_clipped)
```

In the second column the larger loss is the clipped one. It depends on 0.70, which is fixed, and not on 0.80, so nothing pulls any more.

The Huber loss with `huber_delta: 10.0` is an ordinary squared error here, because no error can reach 10 when the return is at most 1.

The total loss is `actor + critic`, with weight 1 for both.

## Step 6. The weight update

The gradients of 16 micro-batches are accumulated, the gradient norm is clipped to 1.0, and AdamW makes one step. After 48 steps the cosine schedule advances by one, and the new weights go to the rollout workers.

**Only a part of $$\pi_{0.5}$$ is trained** (`train_expert_only: True`):

| Part | Train | By which loss | Learning rate |
| --- | --- | --- | --- |
| Vision encoder (SigLIP) | no | | |
| VLM (Gemma 2B) | no | | |
| Action expert (Gemma 300M), action and time layers | yes | actor | 5e-6 |
| Value head (4 linear layers) | yes | critic | 1e-4 |

The two losses do not share a trained weight. In the test with the small copy, the critic loss produced a gradient in `value_head` only, and the actor loss produced none there. A bad critic cannot damage the action expert directly. It can do so through wrong advantages.

This also limits the critic. It sees the mean of the frozen VLM's output tokens, a vector of 2,048 numbers. If that vector does not show whether the pot is held or not, no amount of training can teach the critic the difference.

## Evaluation

Evaluation uses the deterministic flow with all 5 steps noise-free, and 500 episodes: 10 tasks with 50 initial states each. The rollout success rate and the evaluation success rate therefore measure two different policies.

**Training resets are drawn from the same 500 initial states that are used for evaluation.** `libero_env.py` reads both from LIBERO's `get_task_init_states`. The reported success rate shows how well the policy solves these 500 situations. It does not show how it does on new ones. For that, [LIBERO-PRO and LIBERO-Plus](/notes/libero-benchmarks/) are needed.

## The whole algorithm in one file

The script below contains every step of this note in about 130 lines and runs on a CPU in about half a minute. The formulas, the 5 denoise steps, the noise level, $$\gamma$$, $$\lambda$$, the clip ranges, and the 4 epochs are those of the config. The network is a small MLP, the chunk has 4 actions of 2 numbers, and the learning rates are larger. The robot is a point that must pass a gap in a wall and reach a goal.

On random inputs, its sampler, log-probability, GAE, actor loss, and critic loss agree with RLinf's functions to within $$2 \times 10^{-6}$$, and its mask is identical.

<figure style="margin: 24px 0;" id="figure-10">
  <img src="{{ '/assets/images/research-notes/ppo-pi05-code-mini.webp' | relative_url }}" alt="Paths of the toy robot after SFT and after PPO, success rate over 60 iterations for five seeds, and KL divergence per iteration for each random step.">
  <figcaption><small><strong>Figure 10.</strong> The one-file version. <strong>a, b</strong> Paths of seed 0 from the same 60 starts, noise-free. <strong>c</strong> Success rate in 2,000 noise-free episodes. Thin lines are seeds, the thick line is their mean. <strong>d</strong> KL divergence between the policy before and after an iteration, if the given step were the random one. Dots are seeds.</small></figcaption>
</figure>

The SFT policy comes from 10 noisy demonstrations and succeeds in 67.8% of the episodes (mean of 5 seeds, 56.4% to 89.9%). After 60 iterations of PPO the mean is 96.6% (94.2% to 98.6%). Three observations connect to the code:

- The ratio in the first optimizer step was exactly 1 in all 300 iterations.
- The explained variance of the critic was between −0.03 and 0.01 in the first iteration and 0.56 on average in the last ten. The first updates of the actor use advantages from a critic that knows nothing.
- The KL divergence per iteration was 0.0036 if step 0 is the random one and 0.050 if it is step 4, a factor of 14. The ordering is that of the table in Step 4. The factor there is 25 for an equal change of the velocity at all steps, which does not hold exactly here.

This toy task shows that the algorithm works as described. It says nothing about the success rates of $$\pi_{0.5}$$.

<details markdown="1">
<summary><strong>Full script: <code>ppo_flow_mini.py</code></strong></summary>

```python
"""PPO for a flow-matching policy in one file. Same maths as RLinf's pi0.5 LIBERO run, toy robot instead of a VLA."""
import copy, math, sys
import torch, torch.nn as nn, torch.nn.functional as F

K, NOISE, H, T, D = 5, 0.5, 4, 12, 2          # denoise steps, noise_level, actions per chunk, chunks per episode, action size
GAMMA, LAM, CLIP, VCLIP, HUBER = 0.99, 0.95, 0.2, 0.2, 10.0
ENVS, EPOCHS, BATCH = 512, 4, 1024
ts = torch.linspace(1, 0, K + 1)              # [1.0, 0.8, 0.6, 0.4, 0.2, 0.0]

class Env:
    """A point must pass a gap in a wall (x = 0, |y| < 0.05) and stop within 0.05 of a goal. Reward +1 at first success."""
    def __init__(s, n, g): s.n, s.g = n, g
    def reset(s):
        r = lambda: torch.rand(s.n, generator=s.g) * 1.2 - 0.6
        s.p = torch.stack([torch.full((s.n,), -0.8), r()], 1); s.goal = torch.stack([torch.full((s.n,), 0.8), r()], 1)
        s.done = torch.zeros(s.n, dtype=torch.bool); return s.obs()
    def obs(s): return torch.cat([s.p, s.goal], 1)
    def chunk_step(s, a):                     # a: [n, H, D], normalized actions
        rew = torch.zeros(s.n)
        for h in range(H):
            q = s.p + 0.1 * a[:, h].clamp(-1, 1)
            y0 = s.p[:, 1] + (q[:, 1] - s.p[:, 1]) * (0 - s.p[:, 0]) / (q[:, 0] - s.p[:, 0] + 1e-9)
            hit = (s.p[:, 0] * q[:, 0] < 0) & (y0.abs() > 0.05)
            s.p = torch.where((hit | s.done)[:, None], s.p, q)
            ok = ((s.p - s.goal).norm(dim=1) < 0.05) & ~s.done
            rew += ok.float(); s.done |= ok
        return s.obs(), rew, s.done.clone()

def expert(obs):                              # noisy demonstrator
    p, goal = obs[:, :2], obs[:, 2:]
    way = torch.where(p[:, :1] < 0.02, torch.tensor([[0.06, 0.0]]), goal)
    return ((way - p) / 0.1).clamp(-1, 1)

class Policy(nn.Module):
    def __init__(s, w=128):
        super().__init__()
        s.v = nn.Sequential(nn.Linear(4 + H * D + 2, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU(), nn.Linear(w, H * D))
        s.value_head = nn.Sequential(nn.Linear(4, w), nn.ReLU(), nn.Linear(w, w), nn.ReLU(), nn.Linear(w, 1))
    def velocity(s, obs, x, t): return s.v(torch.cat([obs, x.flatten(1), t[:, None], t[:, None] ** 2], 1)).view(-1, H, D)

def sample_mean_std(x, v, k, noisy):          # k: [B] index of the denoise step
    t, dt = ts[k][:, None, None], 1 / K
    x0, x1 = x - v * t, x + v * (1 - t)       # predicted action, predicted noise
    if not noisy: return x0 * (1 - (t - dt)) + x1 * (t - dt), torch.zeros_like(t)
    sigma = NOISE * torch.sqrt(t / (1 - torch.where(k == 0, ts[1], ts[k])[:, None, None]))
    return x0 * (1 - (t - dt)) + x1 * ((t - dt) - sigma ** 2 * dt / (2 * t)), math.sqrt(dt) * sigma

def logprob(x, m, s): return (-torch.log(s) - 0.5 * math.log(2 * math.pi) - 0.5 * ((x - m) / s) ** 2).sum((1, 2))   # one number per chunk

@torch.no_grad()
def act(pi, obs, g, train):
    B = len(obs); x = torch.randn(B, H, D, generator=g); chain = [x]; j = int(torch.randint(K, (1,), generator=g)); lp = None
    for k in range(K):
        kk = torch.full((B,), k); m, s = sample_mean_std(x, pi.velocity(obs, x, ts[kk]), kk, train and k == j)
        x = m + s * torch.randn(x.shape, generator=g)
        if train and k == j: lp = logprob(x, m, s)
        chain.append(x)
    return x, dict(chain=torch.stack(chain, 1), k=torch.full((B,), j), logp=lp, value=pi.value_head(obs)[:, 0])

def evaluate(pi, n=2000, seed=777):
    g = torch.Generator().manual_seed(seed); env = Env(n, g); o = env.reset()
    for _ in range(T): o, _, done = env.chunk_step(act(pi, o, g, False)[0])
    return done.float().mean().item()

def sft(pi, n_demo, noise, g, steps=1500):
    env = Env(n_demo, g); o = env.reset(); O, A = [], []
    for _ in range(T):
        p, a = env.obs(), []
        sim = copy.copy(env)
        for _ in range(H):
            u = expert(sim.obs()) + noise * torch.randn(n_demo, D, generator=g); a.append(u); sim.p = sim.p + 0.1 * u.clamp(-1, 1)
        a = torch.stack(a, 1); keep = ~env.done; O.append(p[keep]); A.append(a[keep]); env.chunk_step(a)
    O, A = torch.cat(O), torch.cat(A); opt = torch.optim.AdamW(pi.v.parameters(), 1e-3)
    for _ in range(steps):
        i = torch.randint(len(O), (256,), generator=g); n = torch.randn(256, H, D, generator=g); t = torch.rand(256, generator=g)
        x = t[:, None, None] * n + (1 - t[:, None, None]) * A[i]
        loss = F.mse_loss(pi.velocity(O[i], x, t), n - A[i]); opt.zero_grad(); loss.backward(); opt.step()

def gae(r, v, done):                          # r: [T, B]; v, done: [T + 1, B]
    adv, last = torch.zeros_like(r), 0.0
    for t in reversed(range(len(r))):
        nd = (~done[t + 1]).float()
        delta = r[t] + GAMMA * v[t + 1] * nd - v[t]
        last = delta + GAMMA * LAM * nd * last; adv[t] = last
    return adv, adv + v[:-1]

def ppo_iteration(pi, opt, env, g):
    # 1. rollout
    o, buf, R, DONE = env.reset(), [], [], [torch.zeros(ENVS, dtype=torch.bool)]
    for _ in range(T):
        a, info = act(pi, o, g, True); info["obs"] = o
        o, r, d = env.chunk_step(a); buf.append(info); R.append(r); DONE.append(d)
    V = torch.stack([b["value"] for b in buf] + [pi.value_head(o)[:, 0].detach()]); DONE = torch.stack(DONE)
    DONE[-1] = True                           # a timeout is treated as the end, as in the LIBERO config
    # 2. mask, GAE, normalization
    mask = ~DONE[:-1]; adv, ret = gae(torch.stack(R), V, DONE)
    adv = (adv - adv[mask].mean()) / (adv[mask].std() + 1e-5)
    flat = {k: torch.stack([b[k] for b in buf]).flatten(0, 1) for k in buf[0]}
    flat.update(adv=adv.flatten(), ret=ret.flatten(), mask=mask.flatten())
    # 3. several epochs of minibatch updates
    log = {k: [] for k in ("kl", "clip", "ratio_first")}
    order = torch.randperm(T * ENVS, generator=g)
    for ep in range(EPOCHS):
        for i in order.split(BATCH):
            b = {k: x[i] for k, x in flat.items()}; n = torch.arange(len(i)); w = b["mask"].float()
            x, x_next = b["chain"][n, b["k"]], b["chain"][n, b["k"] + 1]
            m, s = sample_mean_std(x, pi.velocity(b["obs"], x, ts[b["k"]]), b["k"], True)
            logratio = logprob(x_next, m, s) - b["logp"]; ratio = logratio.exp()
            pg = torch.max(-b["adv"] * ratio, -b["adv"] * ratio.clamp(1 - CLIP, 1 + CLIP))
            v = pi.value_head(b["obs"])[:, 0]; vc = b["value"] + (v - b["value"]).clamp(-VCLIP, VCLIP)
            hub = lambda e: F.huber_loss(e, torch.zeros_like(e), delta=HUBER, reduction="none")
            vl = torch.max(hub(b["ret"] - v), hub(b["ret"] - vc))
            loss = ((pg + vl) * w).sum() / w.sum()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(pi.parameters(), 1.0); opt.step()
            with torch.no_grad():
                if not log["ratio_first"]: log["ratio_first"].append((ratio - 1).abs().max().item())
                log["kl"].append(((-logratio) * w).sum().item() / w.sum().item()); log["clip"].append(((-b["adv"] * ratio < -b["adv"] * ratio.clamp(1 - CLIP, 1 + CLIP)) * w).sum().item() / w.sum().item())
    rv = flat["ret"][flat["mask"]]; ev = 1 - (rv - flat["value"][flat["mask"]]).var() / (rv.var() + 1e-8)
    return dict(train=torch.stack(R).sum(0).mean().item(), ev=ev.item(), kl=log["kl"][-1], clip=sum(log["clip"]) / len(log["clip"]), first=log["ratio_first"][0])

def train(seed=0, iters=60, n_demo=10, noise=0.5, lr=1e-4, vlr=1e-3, verbose=True):
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed); pi = Policy(); sft(pi, n_demo, noise, g); hist = [dict(it=0, eval=evaluate(pi))]
    opt = torch.optim.AdamW([dict(params=pi.v.parameters(), lr=lr), dict(params=pi.value_head.parameters(), lr=vlr)], betas=(0.9, 0.95), weight_decay=0.01)
    env = Env(ENVS, g)
    for it in range(1, iters + 1):
        m = ppo_iteration(pi, opt, env, g); m.update(it=it, eval=evaluate(pi)); hist.append(m)
        if verbose and it % 10 == 0: print(it, {k: round(v, 3) for k, v in m.items()}, flush=True)
    return pi, hist

if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    _, h = train(seed); print("SFT %.3f -> PPO %.3f" % (h[0]["eval"], h[-1]["eval"]))
```

</details>


## Reading the log

| Metric | What it is | What to look for |
| --- | --- | --- |
| `actor/ratio` | mean ratio | close to 1. The log averages all 48 steps, so print the first step separately to check that it is exactly 1 |
| `actor/approx_kl` | mean of $$\log\pi_{\text{old}} - \log\pi_\theta$$ | a jump means that the update was too large |
| `actor/clip_fraction` | share of chunks where the clip removed the gradient | near 0: the learning rate is small. Large: most of the last epoch is wasted |
| `critic/explained_variance` | share of the variance of the returns that $$V$$ explains | near 0 or negative: the advantages are mostly noise |
| `critic/value_clip_ratio` | share of values that moved by more than 0.2 | large: the critic is still catching up |

RLinf counts a chunk as clipped only if the clipped loss is the larger one. Other PPO code often counts all chunks with $$\lvert\rho - 1\rvert > 0.2$$, so the two numbers cannot be compared.

## Details in the code that are easy to miss

1. **One random step per call.** `random.randint` is called once, so all environments in one call share the same step. Within a call the ratios react equally strongly. Between calls they do not.
2. **The same shuffle in every iteration.** The generator is created again with `seed + rank` each time, so the permutation of the 24,576 positions never changes. The data in these positions is new.
3. **Micro-batches with few valid rows weigh as much as full ones.** The loss is averaged over the valid rows of each micro-batch, and then every micro-batch gets the same weight. The comment in the code calls the result the mean of the global batch. That is exact only when all micro-batches have the same number of valid rows.
4. **The learning rate follows iterations.** It falls along a cosine from 5e-6 to 10% of that over 1,000 iterations, not over optimizer steps.
5. **`critic_warmup_steps` is 0.** The value head starts from random weights, and the actor trains on its advantages from the first iteration. The setting exists in the code and would train the critic alone first.
6. **Config and paper differ.** The Long config matches Table 11 of the paper except for the maximum number of iterations, 1,000 instead of 500. For LIBERO-Object the config uses 240 steps per episode and the paper 320. For LIBERO-Goal the config uses 4 update epochs and the paper 3.

## What this means for SFT before RL

- **PPO can only reinforce what the policy tries.** With a reward only at success, a task that the SFT policy never solves gives advantages without any success signal. What SFT covers decides which tasks can improve.
- **Exploration is small and local.** One noisy step moves the final action by a fraction of its normal spread. PPO here refines the behaviours of the SFT policy. It is unlikely to find a new strategy.
- **The VLM is frozen after SFT.** Its features are fixed for both the actor and the critic. A checkpoint with worse features cannot be repaired by this PPO setup.
- **A larger success rate is not the only thing to compare.** Two SFT checkpoints with the same success rate can differ in the number of initial states that they solve at least sometimes. [Beyond Validation Loss](/notes/beyond-validation-loss/) and [The Right Checkpoint](/notes/right-checkpoint/) study this.

These are conclusions from the code, not measurements on LIBERO.

## What this note did not check

- I did not run PPO on the real $$\pi_{0.5}$$. The tensor shapes, the ratio of 1, and the gradient paths were tested with RLinf's `Pi0RL` class and a 4-layer transformer of width 64 with a one-layer image encoder. RLinf's own numerical-invariance tests with the full weights were not repeated.
- The velocities in the example come from a formula, not from the trained network. The changes of size 0.02 and 0.05 are chosen, not measured.
- The values $$V$$ in the three episodes are invented to make the arithmetic visible. The robot drawings illustrate these invented episodes. The new means in Figures 3 and 7 are also chosen.
- The distributed parts (Ray, FSDP, weight sync) were read, not run.
- Other commits may differ. RLinf changes quickly.

## References and reproducibility

- Code reading: RLinf at commit `6bdb3a99864dc93bb5076e5167118ca78e97d066`, files in the table under "One iteration".
- Worked numbers: `sample_mean_var`, `gaussian_logprob`, `compute_trajectory_loss_mask`, `calculate_adv_and_returns`, `compute_ppo_actor_loss`, and `compute_ppo_critic_loss` from that commit, with PyTorch 2.6 on a CPU.
- One-file version: `ppo_flow_mini.py`, PyTorch only.
- Chen et al., *$$\pi_{\texttt{RL}}$$*, [arXiv:2510.25889](https://arxiv.org/abs/2510.25889). Schulman et al., *PPO*, [arXiv:1707.06347](https://arxiv.org/abs/1707.06347). Schulman et al., *GAE*, [arXiv:1506.02438](https://arxiv.org/abs/1506.02438).
- Physical Intelligence et al., *$$\pi_{0.5}$$: a Vision-Language-Action Model with Open-World Generalization*, [arXiv:2504.16054](https://arxiv.org/abs/2504.16054). Liu et al., *LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning*, [arXiv:2306.03310](https://arxiv.org/abs/2306.03310).
- Plot style and palette follow [figures4papers](https://github.com/ChenLiu-1996/figures4papers) (CC BY-NC 4.0). The drawing code is new.
