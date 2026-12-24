---
layout: research-notes
title: "Quality Is Not the Same as More Demonstrations"
subtitle: "QoQ: maximum gradient influence and trajectory-level curation"
note_authors:
  - name: "Jeonghyeon Kim"
    url: "https://ma-kjh.github.io/"
date: 2026-12-24
kind: "Paper Review"
topic: "VLA"
math: true
summary: "QoQ scores training actions by the best-aligned validation action gradient, then averages over intact trajectories."
tags: ["VLA", "Imitation Learning", "Data Curation", "Influence Functions"]
permalink: /notes/vla/qoq/
---

Consider a dataset of robot reaching, grasping and placing motions. A grasp action should resemble a useful grasp action in the validation set, not necessarily every reaching or placing action. Averaging all gradient alignments can dilute the relevant match. Yet selecting only the highest-scoring individual grasps can destroy the temporal coverage required by the policy.

[Lee et al., Quality over Quantity (ICRA 2026)](https://arxiv.org/abs/2603.09056) addresses these two problems by taking the best validation-gradient match for every training action and then ranking whole demonstrations.

<figure id="figure-1"><img src="{{ '/assets/images/research-notes/qoq-method.svg' | relative_url }}" alt="Train and validation state-action gradients yield maximum gradient alignment; mean over a trajectory keeps complete motions. Toy grasp match is 0.92 versus 0.10 and 0.05."><figcaption><small><strong>Figure 1.</strong> QoQ uses the most relevant validation action when scoring a training pair. Lower panel numbers are illustrative, not measured.</small></figcaption></figure>

## From an influence derivative to a cosine score

Let a trained behavior-cloning policy minimize the empirical loss $$L_{\rm train}$$. Upweighting a training example $$z$$ by $$\epsilon$$ changes the validation loss $$L_{\rm val}$$ around the optimum as

$$
\frac{d L_{\rm val}(\theta_\epsilon)}{d\epsilon}\bigg|_0
=-\nabla_\theta L_{\rm val}^\top H_{\rm train}^{-1}\nabla_\theta \ell(z;\theta).
$$

A negative derivative suggests lower validation loss if the example is given more weight. QoQ drops the inverse Hessian and normalizes per-example gradients (Eq. 4) to obtain a first-order alignment proxy, not the exact influence. Define

$$
g(z)=\frac{\nabla_\theta\log\pi_\theta(a|s)}
{\|\nabla_\theta\log\pi_\theta(a|s)\|_2},\qquad z=(s,a)
$$

and score the example by

$$
q(z)=\max_{z'\in D_{\rm val}} g(z')^\top g(z).
$$

These are Eq. 5–6 of the paper. Higher is better. If $$G_{\rm train}\in\mathbb R^{N\times d}$$ and $$G_{\rm val}\in\mathbb R^{M\times d}$$ are row-normalized gradient matrices, the vector of scores is the row-wise maximum of $$G_{\rm train}G_{\rm val}^\top$$. Computing against the most similar validation gradient avoids averaging unrelated task phases. A small numerical example: dot products of $$[0.10,0.92,0.05]$$ give a mean 0.357, but the maximum 0.92 highlights one strong match. Those values are a toy example.

For a trajectory $$\tau$$, QoQ takes the average of its action scores and retains the $$k$$ largest:

$$
Q(\tau)=\frac1{|\tau|}\sum_{z\in\tau}q(z).
$$

Unlike selecting the best individual transitions, this preserves the full reaching–grasping–placing sequence. It does not guarantee diverse coverage across trajectories, which is a separate property to assess.

## Scaling to VLA gradients

The simulation policy is a Transformer with two self-attention layers and a pretrained ResNet image encoder. The real-robot model is GR00T N1 trained with a flow-matching loss; its normalized loss gradient replaces the log-likelihood gradient in this similarity computation (negating both gradient sets does not change their dot products).

The paper estimates gradients only for the Transformer blocks or the VLA action head and uses one-permutation one-random-projection (OPORP) to compress the gradients. This is a randomized inner-product sketch, not an exact identity. It avoids storing billions of gradient coordinates per transition. The main text does not specify an official code release or all sketch settings. I did not locate an author-linked implementation, so the following is reconstructed explanatory pseudocode, not copied source or a runnable reproduction.

```python
# Reconstructed pseudocode for Eqs. (5)-(6)
g_val = normalized_projected_gradients(policy, val_pairs)
for demo in train_trajectories:
    g_train = normalized_projected_gradients(policy, demo)
    pair_scores = max_over_validation(g_train @ g_val.T)
    demo_score[demo.id] = mean(pair_scores)
selected = top_k_trajectories(demo_score, k)
# Fine-tune using the original selected demonstrations.
```

The multiplication can be evaluated in blocks, maintaining a running maximum instead of materializing the entire $$N\times M$$ matrix. This is a generic implementation optimization consistent with the equation, not an author-verified code detail.

## Experiments

Simulation uses RoboMimic Can paired data with 100 successful and 100 failed demos; the validation set is 10 successful trajectories (the paper removes reaching portions for QoQ in this experiment, whereas baseline retrieval uses full validation). The real banana grasp dataset has 100 demos, 60 successful and 40 failures, and 10 successful validation demos. The selection budget matches the known number of successful demos. Otherwise the paper uses half the data. Simulation trains for 1,000 epochs, batch 100; real GR00T N1 trains for 20k steps using LoRA rank 128 and scale parameter 64.

<figure id="figure-2"><img src="{{ '/assets/images/research-notes/qoq-results.svg' | relative_url }}" alt="QoQ policy success is 99.2 percent in simulated Can and 86.7 percent in real banana grasp, compared to strongest baselines 76 and 56.7."><figcaption><small><strong>Figure 2.</strong> Reported mean policy success in Section V-B. Strongest baseline differs per task; the figure shows means only.</small></figcaption></figure>

The curation metric is distinct from policy success: Table I reports the proportion of selected **state-action pairs** that originate in successful demonstrations. In simulation QoQ obtains 99.4 ± 0.3% (Behavior Retrieval 67.8 ± 0.7%, Flow Retrieval 56.9 ± 0.2%). In real banana grasp QoQ reaches 83.6 ± 0.8%, versus 67.3 ± 0.7% for Behavior Retrieval. End-to-end success is 99.2%/86.7% for QoQ versus 76.0%/56.7% for the corresponding strongest baselines (Fig. 2).

The authors also select useful data for a held-out banana task from 80 demos of four other objects (top half selected); success reaches 93.3%, versus 20% for Behavior Retrieval. On a heterogeneous DROID pen/pencil dataset (133 successful and 67 failures, 20 validation demos), QoQ has the highest reported curation accuracy. GR00T N1 is trained for 50k steps without LoRA in that DROID study. For cabinet opening, 20 policy rollouts yield five successes and 15 failures; QoQ subtracts failure-validation scores from success-validation scores, weighting by validation set sizes, before selecting 100 of 150 training demonstrations.

Table II reports curation accuracies 82.7% (backbone), 83.6% (action head), 82.1% (all parameters). Table III gives real banana policy success 36.7%, 63.3%, 60.0%, 86.7% when selecting 10, 20, 40, 60 trajectories, versus 36.7% on all data. The trend is not monotonic; data coverage matters.

## Why this is still data selection

QoQ relies on a validation set representing desired behavior. Maxima can be sensitive to noise or spurious matches; cosine normalization discards magnitude and the Hessian. The selected data are not modified, and a high first-order estimate cannot guarantee a successful policy after nonlinear retraining. The ablations support both maximum scoring and trajectory aggregation in banana grasp, not universal optimality. This method is especially relevant when curation budgets or an expert subset are already available. It does not model the conditional base-policy density or sample progressively from its distribution.

**Primary sources:** [arXiv v1, including tables and appendix](https://arxiv.org/html/2603.09056v1), [authors' publication listing](https://haeone.site/publications/), [ICRA 2026 bibliographic listing](https://sites.google.com/view/kiminlee).
