---
layout: research-notes
title: "Which Demonstrations Actually Improve a Robot's Return?"
subtitle: "CUPID: attributing closed-loop outcomes to imitation data"
note_authors:
  - name: "Jeonghyeon Kim"
    url: "https://ma-kjh.github.io/"
date: 2026-12-24
kind: "Paper Review"
topic: "VLA"
math: true
summary: "How return-weighted influence functions rank original robot demonstrations by their contribution to closed-loop policy performance."
tags: ["VLA", "Imitation Learning", "Data Curation", "Influence Functions"]
permalink: /notes/vla/cupid/
---

A robot can imitate a very clean demonstration and still fail when its surroundings change. Is that demonstration good training data? Not necessarily: the relevant question is whether adding it improves the policy that will actually be deployed.

[Agia et al., CUPID (CoRL 2025)](https://proceedings.mlr.press/v305/agia25a.html) makes that question explicit. It uses evaluation rollouts to estimate how upweighting a demonstration in behavior cloning changes expected return. This is a data **selection** method: it keeps or discards original trajectories rather than synthesizing new ones.

<figure id="figure-1"><img src="{{ '/assets/images/research-notes/cupid-method.svg' | relative_url }}" alt="Four stages show demonstrations, closed-loop rollout, return-weighted gradient attribution, and selection followed by retraining."><figcaption><small><strong>Figure 1.</strong> The policy first generates rollouts. Their outcomes are traced back through action influences to training demonstrations. Schematic, not paper artwork.</small></figcaption></figure>

## From behavior cloning to return

Let $$\xi_i=\{(s_t,a_t)\}_{t=1}^{H}$$ be an expert demonstration and $$\ell$$ the per-transition behavior-cloning loss. Define

$$
L_{\mathrm{BC}}(\theta)=\frac{1}{N}\sum_i \ell_{\mathrm{traj}}(\xi_i;\theta),\qquad
\ell_{\mathrm{traj}}=\frac{1}{H}\sum_t\ell(s_t,a_t;\theta).
$$

The deployed policy objective is instead $$J(\theta)=\mathbb{E}_{\tau\sim p_\theta}[R(\tau)]$$. The two objectives need not rank datasets alike. A counterfactual perturbation of the training loss is $$L_\epsilon=L_{\mathrm{BC}}+\epsilon\ell_{\mathrm{traj}}(\xi_i;\theta)$$. Differentiating stationarity of the optimum gives

$$
\frac{d\theta_\epsilon}{d\epsilon}\bigg|_0
=-H_{\mathrm{BC}}^{-1}\nabla_\theta\ell_{\mathrm{traj}}(\xi_i;\theta),
\qquad
\Psi_\pi(\xi_i)=-\nabla_\theta J^\top H_{\mathrm{BC}}^{-1}\nabla_\theta\ell_{\mathrm{traj}}.
$$

The sign matters: a positive $$\Psi_\pi$$ suggests that increasing the weight of a demo improves expected return. This is a local first-order estimate, not a measured outcome of retraining on every possible subset.

## Estimating the influence from policy rollouts

The log-derivative identity yields $$\nabla_\theta J=\mathbb{E}[R(\tau)\sum_{(s',a')\in\tau}\nabla_\theta\log\pi_\theta(a'\vert s')]$$. CUPID defines a pairwise action influence (paper Eq. 2) and aggregates it (Eq. 3):

$$
I((s',a'),(s,a))=-\nabla_\theta\log\pi_\theta(a'|s')^\top H_{\mathrm{BC}}^{-1}\nabla_\theta\ell(s,a;\theta),
$$

$$
\widehat\Psi_\pi(\xi)=\frac{1}{m}\sum_{j=1}^{m}\frac{R(\tau_j)}{H}\sum_{u\in\tau_j}\sum_{v\in\xi} I(u,v).
$$

The equal-length notation is for clarity; App. D.2 treats variable lengths. The experiments use $$R=+1$$ for success and $$R=-1$$ for failure. Consider two recorded demonstrations: one slides a bin into place, the other lifts it before placement. If the sliding behavior now fails, its positive action attribution to the failed rollout becomes negative return attribution. One can penalize that demonstration even without a newly observed success. This is why plain state similarity to a successful rollout is not an equivalent signal.

There is a practical wrinkle for diffusion policies: likelihood gradients are costly. The paper's App. A.1 replaces both gradients with those of the scalar output norm $$f_\theta(s,a)=\mathbb E_{t,\epsilon}\Vert \epsilon_\theta(a_t,s,t)\Vert ^2$$, where $$a_t$$ is the noised action. The implemented action score approximates $$\nabla f_\theta(u)^\top H_f^{-1}\nabla f_\theta(v)$$ rather than evaluating the exact log-likelihood expression. TRAK sketches gradients into 4,000 dimensions using random projections. The authors average 64 noise/timestep draws and use one policy checkpoint in their experiments.

## Selection and implementation

For filtering, remove the $$k$$ demonstrations with the lowest estimated upweighting influence; for adding new data, choose the $$k$$ highest-scoring candidates. A variant, CUPID-Quality, combines return influence with the reward-agnostic, extrema-based quality score (Eq. 6), using equal weights after score normalization. Its preference for consistent demonstrations can help precision tasks but also downrank diverse robust strategies.

The [official repository](https://github.com/agiachris/cupid/tree/2941eba9427a3398d3cbe26b10c01e3ece56bd18) provides a reproducible four-stage pipeline. The README specifies `train_filter` versus `train_select`, `scripts/eval/eval_save_episodes.sh` for rollouts, `scripts/train/train_trak.sh` for attribution, and `scripts/eval/eval_demonstration_scores.sh` for aggregation. The latter calls `online_trak_influence_method` in [eval_demonstration_scores.py](https://github.com/agiachris/cupid/blob/2941eba9427a3398d3cbe26b10c01e3ece56bd18/eval_demonstration_scores.py). The ranking and retraining configuration are produced in `notebooks/data_curation.ipynb`. These are source-verified entry points, not experiments reproduced here.

## What was evaluated?

RoboMimic multi-human Lift, Square and Transport use 300 recorded demonstrations per task; initial filtering/selection conditions use approximately two-thirds/one-third of the data. Simulated evaluation uses 100 attribution rollouts and reports success over 500 rollouts across the last ten checkpoints, averaged over three seeds. Real Franka FR3 experiments use 120–160 demonstrations per task and 25 attribution rollouts.

<figure id="figure-2"><img src="{{ '/assets/images/research-notes/cupid-results.svg' | relative_url }}" alt="Bookshelf success rises from 44 percent uncurated to 84 percent CUPID; TuckBox base fails and curated policy reaches 84 to 88 percent."><figcaption><small><strong>Figure 2.</strong> Real-robot results from Sections 6.2–6.3. TuckBox's range denotes reported curation settings, not an uncertainty interval.</small></figcaption></figure>

- **Mixed quality:** CUPID-Quality sometimes beats a demonstrator-quality oracle. On Transport it exceeds the official diffusion-policy result with less than one-third of the 300 demonstrations and less than one-tenth of its parameter count. These are the authors' comparison settings, not a new matched-architecture benchmark.
- **TuckBox:** moving the bin's mass distribution makes sliding unreliable; CUPID restores 84–88% success whereas the base policy fails. Prior quality metrics can favor the dominant, brittle motion.
- **Bookshelf:** a background color is spuriously correlated with horizontal pulling; CUPID raises success from 44% to 84%.
- **Scale:** ranking stabilizes around 25–50 rollouts for Lift/Square and 50–100 for Transport in the reported ablation. Datasets curated with small diffusion policies also enhance $$\pi_0$$ fine-tuning on two hardware tasks. Appendix B.2 uses LoRA (VLM rank 16, action expert rank 32), 30k steps, batch 16, action-chunk length 50, and two RTX 4090s; the paper reports about 15 hours. This is $$\pi_0$$, not $$\pi_{0.5}$$.

## What the method does not establish

The score depends on the checkpoint, rollout distribution, return definition and local influence approximation. The exact derivative assumes a stationary minimum and a positive-definite Hessian; nonlinear neural-network retraining and interactions between multiple demonstrations need not follow this linear ranking. The diffusion approximation introduces additional bias. Although fewer rollouts may suffice for ranking than for accurate return-gradient estimation, online evaluation is still required. CUPID changes the empirical mixture of unchanged expert trajectories, not their within-trajectory state/action distribution. Therefore it is a relevant baseline for *selecting* training data, but not a method for moving samples toward a base policy's conditional distribution.

**Primary sources:** [CoRL 2025 proceedings](https://proceedings.mlr.press/v305/agia25a.html), [full paper with appendices](https://arxiv.org/html/2506.19121v2), [project page](https://cupid-curation.github.io/), [official code](https://github.com/agiachris/cupid).
