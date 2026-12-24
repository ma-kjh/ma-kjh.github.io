---
layout: research-notes
title: "Can a Datamodel Tell Us Which Robot Data to Keep?"
subtitle: "DataMIL: offline performance-aware selection for specialized policies"
note_authors:
  - name: "Jeonghyeon Kim"
    url: "https://ma-kjh.github.io/"
date: 2026-12-24
kind: "Paper Review"
topic: "VLA"
math: true
summary: "A linear datamodel predicts the value of prior demonstrations for a target policy through regression or metagradients."
tags: ["VLA", "Imitation Learning", "Data Curation", "Datamodels"]
permalink: /notes/vla/datamil/
---

Suppose only five demonstrations of a target manipulation task are available, but the robot has access to thousands of demonstrations from many other tasks. More data can help, but which prior data is worth co-training on? Similar-looking trajectories may teach different actions; a demonstration collected by a different robot may nevertheless teach a useful behavior.

[Dass et al., DataMIL (ICLR 2026)](https://proceedings.iclr.cc/paper_files/paper/2026/hash/033d9e8dbbbc0ad90e59222cf1db0fc2-Abstract-Conference.html) estimates the effect of data selection on the policy-learning algorithm itself. Unlike CUPID's rollout-return objective, DataMIL uses held-out target behavior-cloning loss as a differentiable surrogate. It selects existing data for co-training; it is not a trajectory generator.

<figure id="figure-1"><img src="{{ '/assets/images/research-notes/datamil-method.svg' | relative_url }}" alt="Prior trajectories are grouped, assigned datamodel values through regression or metagradient estimation against target validation loss, selected, and co-trained with target data."><figcaption><small><strong>Figure 1.</strong> The selection signal is a prediction of downstream benefit, not visual similarity. Schematic based on the paper.</small></figcaption></figure>

## The datamodel as a model of training

Let $$\mathcal A(D')$$ denote the complete policy-learning algorithm on a subset $$D'$$ of a prior dataset $$D$$ containing $$n$$ units. Instead of repeatedly solving the expensive problem

$$
D^* = \arg\max_{D'\subset D,\ |D'|\le k}
\mathcal M(\mathcal A(D')),
$$

DataMIL approximates the performance by an additive datamodel. If $$w\in\{0,1\}^n$$ is the inclusion mask,

$$
\widehat f(w)=\sum_{i=1}^{n}w_i\beta_i.
$$

The top $$k$$ coefficients maximize this linear surrogate under a fixed budget. $$\beta_i$$ is not a prediction from the original robot policy. It describes the contribution of a data unit to a metric after learning.

## Two estimators

**Regression.** Sample $$m$$ masks $$w_j\sim\operatorname{Bernoulli}(p)^n$$, train a policy on each subset, evaluate its proxy score $$r_j$$, then solve

$$
\widehat\beta=\arg\min_\beta\frac1m\sum_{j=1}^m(r_j-w_j^\top\beta)^2.
$$

For a toy example, two clusters with estimated coefficients $$+0.12$$ and $$-0.05$$ have opposite predicted contributions. A one-cluster budget retains the first; these numbers are illustrative, not paper results. This simple estimator is expensive: Section H reports $$10^4$$ masks with inclusion probability 0.1 on MetaWorld.

**Metagradient.** Instead of fitting thousands of policies, let $$w_i$$ continuously weight its training example. Set $$F(w)=\mathcal M(\mathcal A(w))$$. Around the all-data weights $$w_0=\mathbf 1$$,

$$
F(w)\approx F(w_0)+\nabla_w F(w_0)^\top(w-w_0),\qquad
\beta_i\approx\frac{\partial F(w_0)}{\partial w_i}.
$$

The training path itself depends on $$w$$. For a simple gradient update, $$\theta_{t+1}=\theta_t-\eta_t\nabla_\theta L(\theta_t,w)$$, the Jacobian satisfies

$$
\frac{\partial\theta_{t+1}}{\partial w_i}
=(I-\eta_t H_t)\frac{\partial\theta_t}{\partial w_i}
-\eta_t\nabla_\theta\partial_{w_i}L(\theta_t,w).
$$

This illustrates how data weights influence the final policy through multiple optimization steps; the actual implementation differentiates the relevant optimizer computation. Appendix B.3 uses repeated metagradient estimates, randomized count updates, and truncated optimization histories. Table 4 reports 30 estimation iterations for LIBERO/20 for OXE, unrolling the final 100 steps of each policy-learning run. LIBERO uses 2,100 learning steps per estimate, OXE 5,100.

## Adapting the estimator to robotics

Instead of a costly success-rate evaluation during scoring, the method uses the negative target validation BC loss (Eq. 5),

$$
\widehat{\mathcal M}(\pi,D_{\mathrm{target}})
=-\frac{1}{|D_{\mathrm{target}}|}\sum_{(s,a)\in D_{\mathrm{target}}}L_{\mathrm{BC}}(\pi(s),a).
$$

The maximum predicted metric therefore corresponds to reduced loss. For the real-world OXE setting, one half of the small target set participates in datamodel estimation and the other half scores the proxy. This alleviates target/prior distribution shift. Simulation holds target data out during estimation. Individual state-action influence estimates can be noisy, so DataMIL uses sub-trajectory clusters for medium-size LIBERO and trajectory clusters for the larger OXE data. After selection, the final policy trains on both target and selected data, sampling target data with probability $$\alpha$$.

The [official repository](https://github.com/UT-Austin-RobIn/datamil/tree/f8fc4abccacd1e2b070e68128a7f2bce98f4b303) supports MetaWorld and LIBERO. It converts LIBERO RLDS to MDS for deterministic streaming, estimates metagradients via `scripts/perform_libero_dm.sh`, then runs `scripts/selected_cotrain_libero.sh` on selected indices. The [LIBERO selection implementation](https://github.com/UT-Austin-RobIn/datamil/blob/f8fc4abccacd1e2b070e68128a7f2bce98f4b303/datamil/metagradients/do_libero_data_selection_parallel.py) indexes per-example data weights, multiplies action losses by them, and invokes `vjp_robodm`. This confirms that the method differentiates the weighted learning process, rather than simply embedding trajectories. These are source-verified details, not a new run.

## What was evaluated?

- **MetaWorld:** 50 tasks, five target expert demonstrations each; prior data mixes expert and SAC replay trajectories. The regression estimator selects 10% of the prior trajectories; unlike the final co-training recipe for large policies, MetaWorld trains only on the selected prior data (Appendix F.1). The authors report an average performance boost of approximately 10% over competing methods.
- **LIBERO:** prior LIBERO-90 has 4,500 demonstrations; five target demonstrations are sampled for each of LIBERO-10 long tasks. The prior trajectories are segmented into horizon-15 sub-trajectories, of which the top 10% are selected using a weighted proxy metric (Appendix D.1). The language-conditioned Octo-small policy is co-trained for 10k steps at $$\alpha=0.5$$, final checkpoint evaluated on 50 rollouts and averaged across five seeds (Appendix F.2).
- **OXE:** selected fractions range from 0.5% to 1%. Target sets contain 10 demonstrations for Franka-Pick, 30 for Franka-Pouch, 20 for Tiago-Sink and 40 across three Droid tasks. Tiago is absent from the prior embodiments. Octo-small is co-trained for 50k steps with $$\alpha=0.5$$ and a single seed; Droid partial successes receive weight 0.5 (Appendix F.3).

<figure id="figure-2"><img src="{{ '/assets/images/research-notes/datamil-results.svg' | relative_url }}" alt="Reported LIBERO average success is 37.76% for DataMIL versus 36.4 for BR; real average is 61% versus 40% for flow retrieval."><figcaption><small><strong>Figure 2.</strong> Paper Table 1 averages. AR is action retrieval; BR is behavior retrieval. This plot reproduces the means without uncertainty bars; task-level standard deviations are in the paper.</small></figcaption></figure>

The LIBERO average gain over the strongest comparison is modest: 37.76% versus BR's 36.4%. The task-level table also shows weaknesses: DataMIL reaches only 0.8% on Mug-Mug and 4.8% on Mug-Pudding. The real-world average is much stronger, 61.0% versus the closest baseline's 40.0%; Franka-Pouch 70.6% and Tiago-Sink 64.1% are notable. On the latter, useful examples include workspaces demonstrated by other embodiments.

## Interpretation

A lower held-out prediction loss is not guaranteed to imply higher closed-loop success. The target validation dataset is small, the score depends on its coverage, and a linear datamodel may miss interactions between demonstrations. The estimator costs repeated model learning; the regression method is especially expensive, while the practical metagradient is truncated. These experiments demonstrate target-dependent offline **subsetting and mixing** of original prior trajectories. They do not show that explicitly transforming a base policy's action distribution, or drawing new successful samples from it, is equivalent to selection.

**Primary sources:** [ICLR 2026 proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/033d9e8dbbbc0ad90e59222cf1db0fc2-Abstract-Conference.html), [arXiv v2 including appendices](https://arxiv.org/html/2505.09603v2), [project](https://robin-lab.cs.utexas.edu/datamodels4imitation/), [official code](https://github.com/UT-Austin-RobIn/datamil).
