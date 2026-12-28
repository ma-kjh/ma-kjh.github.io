---
layout: research-notes
title: "PPO for VLA Policies: SFT, Then RL, with π₀ and π₀.₅"
math_title: 'PPO for VLA Policies: SFT, Then RL, with $\pi_0$ and $\pi_{0.5}$'
subtitle: "How a flow matching policy gets a probability ratio, from the formulas to the RLinf code"
note_authors:
  - name: "Jeonghyeon Kim"
    url: "https://ma-kjh.github.io/"
date: 2026-12-27
kind: "Research Note"
topic: "VLA"
math: true
summary: "PPO fine-tuning of a flow matching VLA after SFT: log-likelihood, advantage, clipped ratio, critic, and settings, checked against the RLinf code."
tags: ["VLA", "PPO", "Reinforcement Learning", "Flow Matching", "RLinf"]
permalink: /notes/ppo-vla-pi0/
---

A vision-language-action (VLA) policy $$\pi_\theta$$ takes camera images, a language instruction, and the robot state as input and outputs a chunk of $$H$$ robot actions. **SFT + RL** trains it in two stages. Supervised fine-tuning (SFT) fits the policy to demonstrations. Reinforcement learning (RL) then changes the weights to raise the expected return that the policy obtains in an environment:

$$
A_t = a_{t:t+H-1} \sim \pi_\theta(\,\cdot \mid o_t, \ell\,), \qquad
J(\theta) = \mathbb{E}_{\pi_\theta}\Big[\sum_{t} \gamma^{t} R_t\Big].
$$

- $$o_t$$: observation, that is, camera images and robot state $$q_t$$; $$\ell$$: language instruction
- $$A_t$$: action chunk; the robot executes its first $$H' \le H$$ actions and then observes again
- $$t$$: index of the policy call, so one step of $$t$$ is one chunk
- $$R_t$$: sum of the environment rewards while chunk $$t$$ is executed
- $$\gamma$$: discount factor

Proximal Policy Optimization (PPO) is one algorithm for the second stage. It needs the probability of each sampled action. $$\pi_0$$ and $$\pi_{0.5}$$ generate actions by flow matching, which does not provide this probability directly. This note explains PPO, then how the $$\pi_\texttt{RL}$$ method makes it applicable to $$\pi_0$$ and $$\pi_{0.5}$$. I read the code of its implementation, RLinf, at commit `6bdb3a9` and ran its sampler and loss functions on small problems. I did not train $$\pi_0$$ itself.

The models are described in [$$\pi_0$$ and $$\pi_{0.5}$$: From the Papers to the OpenPI Code](/notes/pi0-pi05-openpi/), and the SFT stage in [How Is $$\pi_{0.5}$$ Fine-tuned on LIBERO?](/notes/pi05-libero-sft/).

## Sources

| Topic | Source |
| --- | --- |
| PPO | Schulman et al., *Proximal Policy Optimization Algorithms*, 2017. [Paper](https://arxiv.org/abs/1707.06347) |
| Advantage estimation | Schulman et al., *High-Dimensional Continuous Control Using Generalized Advantage Estimation*, 2015. [Paper](https://arxiv.org/abs/1506.02438) |
| Policy | Black et al., $$\pi_0$$: *A Vision-Language-Action Flow Model for General Robot Control*, 2024. [Paper](https://arxiv.org/abs/2410.24164) · [Code](https://github.com/Physical-Intelligence/openpi) |
| PPO on $$\pi_0$$ and $$\pi_{0.5}$$ | Chen et al., $$\pi_\texttt{RL}$$: *Online RL Fine-tuning for Flow-based Vision-Language-Action Models*, 2025. [Paper](https://arxiv.org/abs/2510.25889) (v3) · [Code](https://github.com/RLinf/RLinf) |
| Flow-Noise | Zhang et al., *ReinFlow: Fine-tuning Flow Matching Policy with Online Reinforcement Learning*, 2025. [Paper](https://arxiv.org/abs/2505.22094) · [Code](https://github.com/ReinFlow/ReinFlow) |
| Flow-SDE | Liu et al., *Flow-GRPO: Training Flow Matching Models via Online RL*, 2025. [Paper](https://arxiv.org/abs/2505.05470) |

## The two stages

<figure style="margin: 24px 0;" id="figure-1">
  <img src="{{ '/assets/images/research-notes/ppo-vla-overview.webp' | relative_url }}" alt="SFT on demonstrations gives the initial weights; PPO alternates rollouts and updates.">
  <figcaption><small><strong>Figure 1.</strong> SFT gives the initial weights. PPO then alternates between rollouts with the current policy and updates on the collected data. The images are LIBERO examples.</small></figcaption>
</figure>

| | SFT | PPO |
| --- | --- | --- |
| Data | Fixed demonstrations | Rollouts of the current policy, collected again in every iteration |
| Signal | Expert action for each observation | Reward, for example 1 when the task succeeds |
| Loss | Flow matching loss | Clipped policy objective and value loss |
| Simulator or robot | Not needed | Needed during training |
| Can learn from failures | No | Yes, through negative advantages |

**SFT.** For a demonstrated chunk $$A$$, noise $$\epsilon \sim \mathcal{N}(0,I)$$, and flow time $$\tau \in [0,1]$$, $$\pi_0$$ minimizes

$$
\mathcal{L}_{\text{SFT}}(\theta) = \mathbb{E}_{\tau,\epsilon}\big\| v_\theta(A^\tau, \tau, o_t, \ell) - (A-\epsilon) \big\|^2, \qquad A^\tau = \tau A + (1-\tau)\epsilon .
$$

Here $$\tau=0$$ is noise and $$\tau=1$$ is the action. This loss is defined only for actions that appear in the data. It does not say which of two actions leads to success.

<figure style="margin: 24px 0;" id="figure-2">
  <img src="{{ '/assets/images/research-notes/ppo-vla-sft.webp' | relative_url }}" alt="SFT on the architecture of pi0.5: camera images and instruction go through SigLIP and the VLM, the noisy action goes through the action expert, and the gradient of the loss flows back into all three.">
  <figcaption><small><strong>Figure 2.</strong> One SFT example on $\pi_{0.5}$. The images are from a LIBERO demonstration. The 18 layers are drawn as four boxes. The numbers show one value of the chunk and are chosen for illustration.</small></figcaption>
</figure>

Figure 2 follows one training example:

1. The demonstration gives two images, the instruction, and the expert action $$A = 0.30$$.
2. Draw noise $$\epsilon = 0.80$$ and a flow time $$\tau = 0.4$$, and mix: $$A^\tau = 0.4 \times 0.30 + 0.6 \times 0.80 = 0.60$$.
3. The images pass through SigLIP and enter the VLM together with the instruction. The noisy action enters the action expert. In every layer the expert reads the keys and values of the VLM through attention.
4. The expert predicts the velocity $$v_\theta = -0.482$$. The target is $$A - \epsilon = -0.50$$, so the loss is $$(-0.482 + 0.50)^2 = 0.0003$$.
5. The gradient goes back through the expert, through the attention into the VLM, and into SigLIP.

SFT does not run the denoising steps. Each example uses one flow time and one prediction.

**What is trained in SFT.** Everything. The official OpenPI recipe for LIBERO is full fine-tuning. I checked the gradient paths with RLinf's model class and a small transformer: no weight was frozen, and SigLIP, the VLM, and the expert all received a gradient. The exception was a part of the last VLM layer, whose output the expert does not read.

**Why SFT comes first.** With a reward given only at success, a policy that never succeeds receives only zero rewards, and PPO has nothing to reinforce. The $$\pi_\texttt{RL}$$ paper states this for LIBERO: at least 40 demonstrations were needed so that every one of the 40 tasks had a success rate above zero.

### From SFT to PPO

<figure style="margin: 24px 0;" id="figure-3">
  <img src="{{ '/assets/images/research-notes/ppo-vla-rl-arch.webp' | relative_url }}" alt="PPO on the same architecture: SigLIP and the VLM are frozen; the action expert and a new value head are trained; the robot runs the actions in the simulator.">
  <figcaption><small><strong>Figure 3.</strong> PPO on $\pi_{0.5}$ with the LIBERO configuration. Red boxes are the losses, and red arrows show the only part that each loss trains. The images are from a LIBERO demonstration and stand for the simulator.</small></figcaption>
</figure>

The weights after SFT are the first $$\pi_{\theta_\text{old}}$$. Three things change:

- **Frozen parts.** SigLIP and the VLM keep their SFT weights. Only the action expert continues to learn.
- **A new value head.** It starts from random weights and learns $$V(o_t)$$ during PPO.
- **The data.** The robot runs its own actions in the simulator. For each chunk, the rollout stores the observation, the chunk, the reward, $$V(o_t)$$, and $$\log \pi_{\theta_\text{old}}$$.

$$\log \pi_{\theta_\text{old}}$$ is computed at the moment the action is generated. One of the denoising steps adds Gaussian noise of known size, and the density of that draw is stored. The section on the log-likelihood below explains why this is needed, and [the code note](/notes/ppo-pi05-code/#why-ppo-needs-a-probability) follows it with numbers.

## PPO

One PPO iteration has four steps.

1. **Rollout.** Run the current policy $$\pi_{\theta_\text{old}}$$ and store observations, actions, rewards, $$\log \pi_{\theta_\text{old}}$$, and the values $$V(o_t)$$.
2. **Advantage.** Estimate how much better each chunk was than the average behavior of the policy.
3. **Update.** Take several gradient steps on the stored data with the clipped objective.
4. **Discard.** Replace $$\theta_\text{old}$$ by $$\theta$$ and collect new data.

### Advantage

The critic $$V(o_t)$$ predicts the discounted return from observation $$o_t$$. The temporal-difference error compares this prediction with one observed step. Generalized advantage estimation (GAE) sums these errors:

$$
\delta_t = R_t + \gamma V(o_{t+1}) - V(o_t), \qquad
\hat{A}_t = \sum_{k \ge 0} (\gamma\lambda)^k\, \delta_{t+k}.
$$

After the end of an episode, $$V$$ and all later terms are zero. $$\lambda=0$$ uses only one step and depends strongly on the critic. $$\lambda=1$$ uses the full observed return and has more variance. The symbol $$\hat{A}_t$$ is the advantage, a scalar. $$A_t$$ is the action chunk.

An example with invented values: a successful episode of four chunks, computed with RLinf's GAE function, $$\gamma=0.99$$, $$\lambda=0.95$$.

| Chunk $$t$$ | $$R_t$$ | $$V(o_t)$$ | $$\delta_t$$ | $$\hat{A}_t$$ | Target for the critic, $$\hat{A}_t + V(o_t)$$ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0.50 | 0.094 | 0.422 | 0.922 |
| 1 | 0 | 0.60 | −0.056 | 0.349 | 0.949 |
| 2 | 0 | 0.55 | 0.242 | 0.430 | 0.980 |
| 3 | 1 | 0.80 | 0.200 | 0.200 | 1.000 |

Only the last chunk receives a reward, but all four get a positive advantage. This is how a success at the end of an episode reaches the earlier chunks. RLinf then normalizes the advantages over the batch to mean 0 and standard deviation 1. A chunk of a successful episode can therefore end up with a negative advantage.

### Clipped objective

The data come from $$\pi_{\theta_\text{old}}$$, but the gradient steps change $$\theta$$. The probability ratio corrects for this:

$$
\rho_t(\theta) = \frac{\pi_\theta(A_t \mid o_t, \ell)}{\pi_{\theta_\text{old}}(A_t \mid o_t, \ell)}
= \exp\!\big(\log\pi_\theta - \log\pi_{\theta_\text{old}}\big).
$$

PPO maximizes the clipped objective:

$$
J_{\text{PPO}}(\theta) = \mathbb{E}_t\Big[\min\big(\rho_t \hat{A}_t,\ \text{clip}(\rho_t,\, 1-\varepsilon,\, 1+\varepsilon)\,\hat{A}_t\big)\Big], \qquad \varepsilon = 0.2 .
$$

<figure style="margin: 24px 0;" id="figure-4">
  <img src="{{ '/assets/images/research-notes/ppo-vla-clip.webp' | relative_url }}" alt="Clipped objective for positive and negative advantage, and share of clipped samples against the shift of the action mean.">
  <figcaption><small><strong>Figure 4.</strong> (a) Objective of one sample. The gray band is $[1-\varepsilon, 1+\varepsilon]$. (b) Share of samples with a ratio outside the band, when the mean of a Gaussian policy moves by $\Delta\mu/\sigma$ in each of $D$ dimensions and $\sigma$ stays fixed. Calculated from the formula below.</small></figcaption>
</figure>

- $$\hat{A}_t > 0$$: the update raises the probability of the chunk until $$\rho_t = 1.2$$. Beyond that, the gradient of this sample is zero.
- $$\hat{A}_t < 0$$: the update lowers the probability until $$\rho_t = 0.8$$.
- If the ratio has moved in the wrong direction, for example $$\rho_t > 1.2$$ with $$\hat{A}_t < 0$$, the gradient remains and pulls it back.

**An action chunk makes the ratio very sensitive.** For a Gaussian with fixed $$\sigma$$, let the mean move by $$e = \Delta\mu/\sigma$$ in each of $$D$$ dimensions. For samples of the old policy,

$$
\log\rho \sim \mathcal{N}\big(-\tfrac{1}{2}De^2,\ De^2\big).
$$

With 10 executed steps and 7 action dimensions, $$D = 70$$. A shift of only $$0.015\,\sigma$$ per dimension already puts 10% of the samples outside the band, and $$0.036\,\sigma$$ puts 50% outside. This is my calculation, not a result of the paper. It is a likely reason why the learning rate for the policy is as small as $$5 \times 10^{-6}$$.

## The problem: log-likelihood of a flow policy

An autoregressive VLA with discrete action tokens gives $$\log\pi_\theta$$ by a softmax. A Gaussian policy gives it by a formula. $$\pi_0$$ gives neither. It draws $$A^0 \sim \mathcal{N}(0,I)$$ and integrates an ordinary differential equation (ODE) in $$K$$ Euler steps:

$$
A^{\tau+\delta} = A^\tau + \delta\, v_\theta(A^\tau, \tau, o_t, \ell), \qquad \delta = 1/K .
$$

This creates two problems for PPO.

- **No usable likelihood.** The density of $$A^1$$ requires the divergence of the velocity field, integrated over $$\tau$$. The $$\pi_\texttt{RL}$$ paper notes that estimates of it are inaccurate with few steps.
- **No exploration during integration.** The only randomness is $$A^0$$. Given $$A^0$$, the chunk is deterministic.

**Solution:** add Gaussian noise inside the integration during training. Each noisy step is then a Gaussian transition with a known density:

$$
A^{\tau+\delta} \sim \mathcal{N}\big(\mu_\theta(A^\tau, \tau, o_t, \ell),\ \Sigma\big).
$$

PPO uses the likelihood of these transitions instead of the likelihood of the final chunk. At evaluation the noise is removed, and the policy is the usual deterministic flow again.

## Two ways to add noise

| | Flow-SDE | Flow-Noise |
| --- | --- | --- |
| Noise scale | Fixed schedule with one parameter $$a$$ | Learned by a small network $$\sigma_{\theta'}$$ |
| Mean of a step | ODE step plus a correction | ODE step |
| Noisy steps per chunk | One, chosen at random | All $$K$$ |
| Likelihood used | That one transition | Joint likelihood of the whole sequence |
| Entropy bonus | 0 | 0.005 |
| After training | Noise removed | Noise network discarded |

### Flow-Noise

The mean is the Euler step, and a network gives the standard deviation:

$$
\mu = A^\tau + \delta\, v_\theta, \qquad \Sigma = \text{diag}(\sigma_{\theta'}^2),
$$

$$
\log\pi(A^0,\dots,A^1 \mid o) = \log\mathcal{N}(A^0; 0, I) + \sum_{k=0}^{K-1} \log\pi(A^{\tau_{k+1}} \mid A^{\tau_k}, o).
$$

In RLinf, the network is an MLP with two hidden layers (128 and 64 units) on the features of the action expert. Its output is limited to a range of standard deviations, $$[0.08, 0.16]$$ for $$\pi_0$$ on LIBERO.

### Flow-SDE

A stochastic differential equation (SDE) can have the same marginal distributions as the ODE if the drift is corrected with the score $$\nabla\log q_\tau$$. In the time convention of $$\pi_0$$, the score is $$-\hat\epsilon/(1-\tau)$$, where $$\hat\epsilon = A^\tau - \tau v_\theta$$ is the predicted noise. One discrete step is

$$
\mu = A^\tau + \delta\Big[v_\theta - \frac{\sigma_\tau^2}{2(1-\tau)}\,\hat\epsilon\Big], \qquad
\Sigma = \sigma_\tau^2\,\delta\, I, \qquad
\sigma_\tau = a\sqrt{\frac{1-\tau}{\tau}} .
$$

At $$\tau = 0$$ the schedule is infinite. The code uses $$\sigma_0 = a\sqrt{K}$$ there. I compared this formula with the sampler of RLinf for $$K = 3, 4, 5, 10$$ and $$a = 0.3, 0.5$$. They agree at every step.

<figure style="margin: 24px 0;" id="figure-5">
  <img src="{{ '/assets/images/research-notes/ppo-vla-noise.webp' | relative_url }}" alt="Standard deviation of the injected noise per step, and distribution of generated samples in a one-dimensional test.">
  <figcaption><small><strong>Figure 5.</strong> (a) Standard deviation $\sigma_\tau\sqrt{\delta}$ of the injected noise for $K=4$, $a=0.5$, in normalized action units. (b) A one-dimensional test with an exact velocity field and noise in all 200 steps. The sampler of RLinf reproduces the data distribution. Eq. (9) of the paper, with its variables read as defined in the paper, does not.</small></figcaption>
</figure>

**A mismatch in the paper.** The paper defines $$\tau = 1$$ as the action and $$v = A - \epsilon$$. Its Eqs. (8) and (9) use the correction $$+\frac{\sigma_\tau^2}{2\tau}\big(A^\tau + (1-\tau)v^\tau\big)$$ and $$\sigma_\tau = a\sqrt{\tau/(1-\tau)}$$. These match the convention of Flow-GRPO, where time 1 is noise and the velocity has the opposite sign. With the paper's own definitions, the distribution is not preserved (Figure 5b). The code handles the convention correctly, so this concerns the text of version 3, not the reported results. Take the formula from the code when you reimplement the method.

### Which step gets the noise

<figure style="margin: 24px 0;" id="figure-6">
  <img src="{{ '/assets/images/research-notes/ppo-vla-chain.webp' | relative_url }}" alt="Four denoising steps with one stochastic step, whose Gaussian log-probability is used by PPO.">
  <figcaption><small><strong>Figure 6.</strong> Flow-SDE for one chunk of $\pi_0$. One step is stochastic and the others are ODE steps. The log-probability of that step is summed over the executed actions.</small></figcaption>
</figure>

With noise in every step, each denoising step becomes a decision of its own, and the horizon grows by a factor of $$K$$. $$\pi_\texttt{RL}$$ instead picks one step $$k$$ at random per chunk (hybrid ODE-SDE sampling). The update then evaluates the action expert once per sample instead of $$K$$ times. On LIBERO-Goal, the paper reports 428.6 s per update for the hybrid version, against 814.2 s for the full two-layer version.

With $$A^{\tau_k}$$ and $$A^{\tau_{k+1}}$$ from the rollout, the log-probability is

$$
\log\pi_\theta = \sum_{j=0}^{H'-1}\sum_{d=1}^{7} \log\mathcal{N}\big(A^{\tau_{k+1}}_{j,d};\ \mu_{\theta,j,d}(A^{\tau_k}),\ \sigma_k^2\,\delta\big).
$$

The model predicts $$50 \times 32$$ values for $$\pi_0$$, but only the $$H' \times 7$$ values that the robot executes enter the sum. In the code, the noise is added to all values. The unused values can still influence the executed ones through the later denoising steps, so ignoring them is an approximation unless $$k$$ is the last step (my reading).

### What the gradient does

Only $$\mu_\theta$$ depends on the action expert, so for an unclipped sample

$$
\nabla_\theta J \;\propto\; \rho_t\,\hat{A}_t\ \big(A^{\tau_{k+1}} - \mu_\theta\big)^{\!\top} \Sigma^{-1}\, \nabla_\theta\, \mu_\theta .
$$

$$A^{\tau_{k+1}} - \mu_\theta$$ is, at the start of the update, the noise that was added in the rollout. If the chunk was better than expected, the velocity moves toward that noise. If it was worse, the velocity moves away from it. In SFT, the target of the velocity is a demonstration. In PPO, it is the policy's own perturbation, weighted by its result.

## The critic

<figure style="margin: 24px 0;" id="figure-7">
  <img src="{{ '/assets/images/research-notes/ppo-vla-critic.webp' | relative_url }}" alt="Critic on the action expert for pi0 and on the VLM for pi0.5.">
  <figcaption><small><strong>Figure 7.</strong> Critic placement in $\pi_\texttt{RL}$ and the parts trained on LIBERO.</small></figcaption>
</figure>

The critic is an MLP on features of the policy network. Its position differs because the robot state enters the two models differently.

- $$\pi_{0.5}$$: the state is part of the text prompt, so the VLM output contains all inputs. The critic uses the mean of the VLM output tokens. This is the reasoning of the paper. In the LIBERO configuration of the RLinf commit, `discrete_state_input` is `False`, so there the state is not part of the prompt and does not reach the model.
- $$\pi_0$$: the state enters only the action expert, together with the noisy actions. The paper averages the value over the denoising steps, $$V(o_t) \approx \mathbb{E}_\tau[V(o_t, A^\tau_t)]$$.

In an ablation with $$\pi_0$$ on LIBERO-Long, the paper finds the critic on the VLM slightly better, although it does not see the state. A four-layer MLP was better than one layer.

The critic is trained with a Huber loss toward $$\hat{A}_t + V_\text{old}(o_t)$$. Its predictions are clipped to $$V_\text{old} \pm 0.2$$, and the larger of the clipped and unclipped losses is used. The total loss is the policy loss plus the value loss, minus the entropy bonus.

On LIBERO, the VLM is frozen and only the action expert and the critic are trained. The paper also tested LoRA on the VLM. With a smaller learning rate and fewer updates, it performed about as well as the frozen VLM.

## One iteration in numbers

$$\pi_0$$ on LIBERO-Long, from the paper's Table 11 and `libero_10_ppo_openpi.yaml`:

| Quantity | Value |
| --- | --- |
| Episodes per iteration | 64 environments × 8 = 512 |
| Steps per episode, executed per chunk | 480, $$H' = 10$$ |
| Policy calls per iteration | 512 × 48 = 24,576 |
| Batches of 2,048 per epoch | 12 |
| Update epochs | 4, so 48 gradient steps per iteration |
| Learning rate, policy and critic | $$5 \times 10^{-6}$$ and $$1 \times 10^{-4}$$ |
| $$\gamma$$, $$\lambda$$, $$\varepsilon$$ | 0.99, 0.95, 0.2 |
| Denoising steps $$K$$, noise level $$a$$ | 4, 0.5 |
| Reward | 1 at success, otherwise 0 |

The count of 24,576 includes chunks after the first success. They stay in the batch, but a mask removes them from the loss. The other suites use $$H' = 5$$ and shorter episodes. The paper trains for 500 iterations on 8 H100 GPUs.

## The code

**Rollout.** The step index is drawn once per call and shared by the whole batch.

```python
# rlinf/models/embodiment/openpi/tasks/rl.py, _predict_train (shortened)
chosen = random.randint(0, num_steps - 1)
for idx in range(num_steps):
    method = "flow_sde" if idx == chosen else "flow_ode"
    v_t = self.velocity_from_suffix(self.run_suffix(..., x_t, t, ...))
    x_t_mean, x_t_std = sample_mean_var(
        x_t, v_t, idx, noise_method=method, ...)
    x_t = x_t_mean + torch.randn(x_t.shape) * x_t_std
    log_probs.append(gaussian_logprob(x_t, x_t_mean, x_t_std))
    chains.append(x_t)                       # stored for the update
```

**Update.** The new policy evaluates the *stored* transition. It does not sample again.

```python
# same file, forward pass of the update (shortened)
chains_pre  = chains[arange_B, denoise_ind]
chains_next = chains[arange_B, denoise_ind + 1]
v_t = self.velocity_from_suffix(self.run_suffix(..., chains_pre, ...))
x_t_mean, x_t_std = sample_mean_var(chains_pre, v_t, denoise_ind, ...)
logprobs = gaussian_logprob(chains_next, x_t_mean, x_t_std)
```

**Loss.** The log-probabilities have shape (batch, $$H'$$, 7) and are summed to one value per chunk.

```python
# rlinf/algorithms/losses.py, compute_ppo_actor_loss (shortened)
ratio = torch.exp(logprobs - old_logprobs)
clipped_ratio = torch.clamp(
    ratio, 1.0 - clip_ratio_low, 1.0 + clip_ratio_high)
policy_loss = torch.max(-advantages * ratio, -advantages * clipped_ratio)
```

`logprob_type` decides how many ratios one chunk has:

| `logprob_type` | Sum over | Ratios per chunk |
| --- | --- | --- |
| `chunk_level` | Steps and dimensions | 1 |
| `action_level` | Dimensions | $$H'$$ |
| `token_level` | Nothing | $$H' \times 7$$ |

The LIBERO configurations for $$\pi_0$$ and $$\pi_{0.5}$$ that I read use `chunk_level`. The ManiSkill configuration for $$\pi_0$$ uses `token_level`, which clips each dimension on its own and avoids the sensitivity of Figure 4b.

## Results reported in the paper

<figure style="margin: 24px 0;" id="figure-8">
  <img src="{{ '/assets/images/research-notes/ppo-vla-results.webp' | relative_url }}" alt="LIBERO success rates of few-shot SFT, SFT plus RL with both noise methods, and SFT on the full dataset.">
  <figcaption><small><strong>Figure 8.</strong> LIBERO success rate, from Table 3 of the paper. Each suite is evaluated on 500 initial states. The paper gives no spread over training seeds in this table.</small></figcaption>
</figure>

| Average success on LIBERO (%) | $$\pi_0$$ | $$\pi_{0.5}$$ |
| --- | ---: | ---: |
| Few-shot SFT | 57.6 | 77.1 |
| Few-shot SFT + PPO, Flow-SDE | 96.1 | 97.9 |
| Few-shot SFT + PPO, Flow-Noise | 97.6 | 98.3 |
| SFT on the full dataset | 94.2 | 96.9 |

- **SFT data.** $$\pi_0$$ used 58 of the 1,692 demonstrations, and 208 for LIBERO-Long. $$\pi_{0.5}$$ used 40.
- **What the comparison means.** RL replaces demonstrations by simulator interaction: 512 episodes per iteration for 500 iterations. It is not a comparison at equal cost.
- **PPO and GRPO.** GRPO is a policy gradient method without a critic. With Flow-SDE, PPO reaches 96.0 and GRPO 90.0 for $$\pi_0$$, and 97.9 against 91.5 for $$\pi_{0.5}$$.
- **Generalization.** Success also rises under visual and execution changes in ManiSkill. The paper finds little transfer to new task goals.

### Hyperparameters

<figure style="margin: 24px 0;" id="figure-9">
  <img src="{{ '/assets/images/research-notes/ppo-vla-ablation.webp' | relative_url }}" alt="Success rate of SFT and RL against noise level, denoising steps, and executed steps.">
  <figcaption><small><strong>Figure 9.</strong> Flow-SDE with $\pi_0$ on LIBERO-Spatial, from Table 2 of the paper, after 100 training steps. "With noise" is the policy as it acts in rollouts, "deterministic" is the policy as it is evaluated.</small></figcaption>
</figure>

- **Noise level.** With $$a = 0.2$$, the success rate after RL is 73.1%, against 94.5% for 0.5 and 98.1% for 0.8. Small noise explores less. It also makes the same change of the mean larger in units of $$\sigma$$, so more samples are clipped. The paper reports the same direction for the clipped share.
- **Denoising steps.** With $$K = 1$$, noise lowers the SFT policy from 63.8% to 9.4%, so rollouts rarely succeed. Larger $$K$$ costs more time.
- **Executed steps.** $$H' = 20$$ gives the best SFT policy (72.6%) but the weakest RL result (89.2%). Rewards are then assigned to longer chunks.

**Check before RL:** compare the success rate of the SFT checkpoint with and without noise. If the gap is large, the paper recommends less noise or more denoising steps.

## A small experiment

I tested the full sequence of SFT and PPO on a toy problem, with RLinf's own sampler, GAE, and loss functions. It shows that the pieces work together. It says nothing about the performance of $$\pi_0$$.

| Item | Setting |
| --- | --- |
| Task | Move a point in the plane to a goal; start and goal are random; success within a distance of 0.1; at most 40 steps |
| Reward | 1 at success |
| Policy | Flow policy with a small MLP, chunks of 4 steps × 2 dimensions, $$K = 4$$, $$a = 0.5$$ |
| SFT | 10 demonstrations, which give 21 to 36 training chunks |
| PPO | 100 iterations, 512 episodes each, 4 epochs, policy learning rate $$3 \times 10^{-4}$$ |
| Test | 1,000 episodes without noise, 5 seeds |

<figure style="margin: 24px 0;" id="figure-10">
  <img src="{{ '/assets/images/research-notes/ppo-vla-toy.webp' | relative_url }}" alt="Success rate over PPO iterations, starting from SFT weights and from random weights.">
  <figcaption><small><strong>Figure 10.</strong> Toy problem: success rate over PPO iterations, from SFT weights and from random weights.</small></figcaption>
</figure>

After SFT, the mean success rate is 52.5%, and PPO raises it to 91.4%. From random weights, it starts at 7.6% and stays below 12% for 50 iterations, then reaches 70.4% with a wide range over seeds (46.7% to 91.9%). The random policy sometimes hits the goal by chance here, so PPO can start to learn. In a long manipulation task, such accidental successes are much less likely.

I chose the learning rate after one trial run with $$1 \times 10^{-4}$$, which was still improving after 60 iterations. In the first gradient step of every run, the recomputed log-probabilities equaled the stored ones exactly, so all ratios were 1.

## Implementation pitfalls

1. **Time direction.** The code uses `time = 1` for noise and the velocity $$\epsilon - A$$. Convert before you compare with the papers.
2. **Ratio at the first step.** Before the first gradient step, every $$\rho_t$$ must be 1. If not, the update does not reproduce the rollout. Typical causes are dropout, different image processing, or a different numerical precision. For GR00T N1.5, the paper replaces the dropout layers by identity layers for this reason.
3. **Joint likelihood in Flow-Noise.** The paper's formula sums the $$K + 1$$ log-probabilities. The code averages them (`log_probs.mean(dim=1)`). For $$K=4$$ this takes the fifth root of the ratio, so $$\varepsilon = 0.2$$ allows a larger change than with the sum.
4. **Value of $$\pi_0$$ in the update.** In the rollout, the code averages the value over all $$K$$ steps. In the Flow-SDE update, it uses only the selected step. Old and new values are therefore not computed in the same way.
5. **Frozen or detached parts.** `train_expert_only: True` freezes the VLM. `detach_critic_input: True` stops the value loss from changing the action expert. The $$\pi_0$$ configurations for LIBERO set both.
6. **Evaluation without noise.** Report the deterministic success rate, and keep the rollout success rate as a separate curve.

## When PPO is not the choice

PPO is on-policy: data from old policies are discarded. This fits parallel simulators, and it is expensive on real robots.

**Source:** Physical Intelligence et al., $$\pi^{*}_{0.6}$$: *a VLA That Learns From Experience*, 2025. [Paper](https://arxiv.org/abs/2511.14759)

The authors of $$\pi_0$$ chose a different method for real robots, RECAP. It trains a value function on demonstrations, robot experience, and human corrections. Each action is labeled by whether its advantage exceeds a threshold, and the policy receives this label as an additional text input. The policy is trained with the usual supervised loss and is asked for the positive label at inference. No likelihood ratio is needed, and old data can be reused.

The paper also tests a PPO variant on a laundry task. It was stable only with a small trust region and performed clearly worse than RECAP. This variant ran on off-policy data and estimated the likelihood from the one-step diffusion loss. It is not the method of $$\pi_\texttt{RL}$$, so the result does not contradict Figure 8.

| Situation | Method |
| --- | --- |
| Enough demonstrations, no simulator | SFT |
| Fast parallel simulator with a success signal | SFT, then PPO with Flow-SDE or Flow-Noise |
| Real robot, mixed data from several policies and humans | Off-policy methods such as RECAP |

## What this note did not check

- Training or evaluation of $$\pi_0$$ or $$\pi_{0.5}$$ with RL. All their success rates are from the paper.
- Whether the current RLinf code gives the numbers in the paper. I read a later version than the one used there.
- The effect of the differences in pitfalls 3 and 4 on success rates.
- Transfer of the RL policies to real robots.

## References and reproducibility

- Papers and code are linked in [Sources](#sources). RLinf commit: `6bdb3a99864dc93bb5076e5167118ca78e97d066`.
- Main files: [`rl_sampler.py`](https://github.com/RLinf/RLinf/blob/main/rlinf/models/embodiment/openpi/sampling/rl_sampler.py), [`rl.py`](https://github.com/RLinf/RLinf/blob/main/rlinf/models/embodiment/openpi/tasks/rl.py), [`losses.py`](https://github.com/RLinf/RLinf/blob/main/rlinf/algorithms/losses.py), [`advantages.py`](https://github.com/RLinf/RLinf/blob/main/rlinf/algorithms/advantages.py), [LIBERO-Long configuration](https://github.com/RLinf/RLinf/blob/main/examples/embodiment/config/libero_10_ppo_openpi.yaml)
- Figure 5b: mixture of two Gaussians with means −1 and 1, standard deviation 0.15, and weights 0.35 and 0.65. The velocity is computed in closed form. RLinf's sampler: 200,000 samples; Eq. (9): 20,000 samples, starting at $$\tau = 1/K$$ because the formula divides by $$\tau$$.
- Plot style and palette: [figures4papers](https://github.com/ChenLiu-1996/figures4papers) (CC BY-NC 4.0). The drawing code is new. Lettering: Nanum Pen for schematics, NanumSquare for plots, LaTeX for symbols.
