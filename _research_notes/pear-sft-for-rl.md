---
layout: research-notes
title: "PEAR: Reweighting SFT to Prepare a Policy for RL"
subtitle: "Good SFT Optimizes for SFT, Better SFT Prepares for Reinforcement Learning"
note_authors:
  - name: "Jeonghyeon Kim"
    url: "https://ma-kjh.github.io/"
date: 2026-12-28
kind: "Research Note"
topic: "VLA"
math: true
summary: "PEAR weights the SFT loss of a language model by how plausible the rest of each answer is under the model being trained. How the weights work, what improves after RL, and where the reported numbers disagree."
tags: ["LLM", "SFT", "Reinforcement Learning", "Importance Sampling", "Off-Policy Evaluation"]
permalink: /notes/pear-sft-for-rl/
---

A language model is a policy $$\pi_\theta(y_t \mid x, y_{<t})$$: it takes a prompt $$x$$ and the previous tokens $$y_{<t}$$ as input and outputs a distribution over the next token $$y_t$$. Reasoning models are often trained in two stages. Supervised fine-tuning (SFT) imitates a fixed set of answers. Reinforcement learning (RL) then improves the model on answers that it generates itself.

The answers used for SFT come from another model, the **behavior policy** $$\pi_\beta$$. The model being trained is the **target policy** $$\pi_\theta$$. PEAR is an SFT method that corrects for the difference between the two, so that the result is a better starting point for RL.

**Main result.** After the same RL training, a model prepared with PEAR usually scores higher than one prepared with standard SFT. On logic games, Qwen3-1.7B-Base reaches 45% instead of 15%. (Another table of the paper gives 30% for SFT; see [Limits](#limits-of-the-evidence).) On mathematics, the mean gain is 4 to 6 points for three models and 25 points for a fourth.

**Source:** Zhang, Xu, Wang, Chen, Peng, *Good SFT Optimizes for SFT, Better SFT Prepares for Reinforcement Learning*, ICML 2026. [Paper](https://arxiv.org/abs/2602.01058) · [Proceedings](https://proceedings.mlr.press/v306/zhang26hd.html). I found no code release (checked on 28 December 2026).

**Scope.** The paper studies language models only. The section on [VLA policies](#what-this-means-for-vla-policies) is my own inference.

## The problem {#the-problem}

### Scores before RL do not predict scores after RL {#scores-before-rl-do-not-predict-scores-after-rl}

The authors train the same base model with different SFT objectives and then apply the same RL method, GRPO, to each result. The metric is **pass@k**: the share of problems for which at least one of $$k$$ sampled answers is correct.

<figure style="margin: 24px 0;" id="figure-1">
  <img src="{{ '/assets/images/research-notes/pear-sft-for-rl-rank.webp' | relative_url }}" alt="Pass@1 before RL against pass@1 after RL for different SFT objectives and two model sizes; the order changes.">
  <figcaption><small><strong>Figure 1.</strong> Pass@1 on logic games before and after RL. Each point is one SFT objective. The paper lists PEAR twice for the 1.7B model without saying how the two runs differ. Data from Tables 12 and 13 of the paper.</small></figcaption>
</figure>

Two objectives for the 1.7B model show the effect:

| Objective | Before RL | After RL |
| --- | ---: | ---: |
| TopLogP: train only on tokens that the model already finds likely | 20.0% | 10.0% |
| SFT with a weak KL penalty toward the base model ($$\beta=0.03$$) | 10.0% | **42.75%** |

From the two tables, I computed the Pearson correlation between the scores before and after RL: 0.28 for the 1.7B model (12 runs) and 0.50 for the 4B model (8 runs). Neither differs significantly from zero ($$p=0.37$$ and $$p=0.21$$). With so few runs, this means that the score before RL is an unreliable guide, not that it carries no information.

### Why this can happen {#why-this-can-happen}

Standard SFT gives every token of a logged answer the same weight. RL trains on answers sampled from the current model. If $$\pi_\beta$$ often continues an answer in a way that $$\pi_\theta$$ almost never would, SFT spends its updates on continuations that RL will rarely visit. The authors attribute the change of order to this mismatch.

## Method {#method}

### Importance weights {#importance-weights}

**Importance sampling** estimates an average under one distribution from samples of another. Each sample is multiplied by the ratio of the two probabilities. For one token, the ratio is

$$
\Delta_t = \frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_\beta(y_t \mid x, y_{<t})}.
$$

If $$\Delta_t < 1$$, the target policy is less likely than the behavior policy to choose this token.

### Token-level weight {#token-level-weight}

PEAR does not weight a token by its own ratio. It asks how plausible the **rest of the answer** is under the target policy after this token:

$$
G_t = \gamma^{\,T-t} \prod_{j=t+1}^{T} \Delta_j,
$$

where $$T$$ is the length of the answer and $$\gamma \in (0,1]$$ is a discount factor. The loss is the usual one with these weights:

$$
\mathcal{L}(\theta) = \mathbb{E}_{(x,y)\sim\mathcal{D}} \Biggl[ \sum_{t=1}^{T} \mathrm{sg}[G_t]\, \bigl(-\log \pi_\theta(y_t \mid x, y_{<t})\bigr) \Biggr].
$$

Here $$\mathcal{D}$$ is the SFT dataset, and $$\mathrm{sg}$$ means that no gradient flows through the weight.

<figure style="margin: 24px 0;" id="figure-2">
  <img src="{{ '/assets/images/research-notes/pear-sft-for-rl-method.webp' | relative_url }}" alt="Weights of four tokens under PEAR at token level, at sequence level, and with a single-step ratio.">
  <figcaption><small><strong>Figure 2.</strong> The weights for an invented answer of four tokens, with a discount of 1 and no clipping. Token 3 is unlikely under the target policy. The numbers are an illustration, not data.</small></figcaption>
</figure>

In Figure 2, token 3 is the implausible one. PEAR lowers the weight of tokens 1 and 2, because they lead to it: $$G_1 = 0.5 \times 0.2 \times 1 = 0.1$$ and $$G_2 = 0.2 \times 1 = 0.2$$. Token 3 itself keeps weight 1, because what follows is plausible. A single-step weight does the opposite. It lowers token 3 and leaves token 1 unchanged.

### Variants {#variants}

| Variant | Weight |
| --- | --- |
| Token level | $$G_t$$ as above, one value per token |
| Block level | One value per block of $$B$$ tokens, from the ratios after the block |
| Sequence level | The product of all ratios, the same for every token |
| With negative data | A term that lowers the likelihood of wrong answers, weighted per sequence |

### Clipping {#clipping}

A product of thousands of ratios quickly becomes 0 or very large. The paper therefore computes logarithms and clips them twice: each $$\log \Delta_t$$ to $$[-0.08, 0.3]$$ and the final $$\log G_t$$ to $$[-10, 5]$$, with $$\gamma = 0.999$$.

Three consequences follow from these numbers (my calculation):

- One token can lower the weight of earlier tokens by at most 8% ($$e^{-0.08}=0.92$$) or raise it by at most 35% ($$e^{0.3}=1.35$$). The weight changes only through many tokens together.
- The upper limit is reached after about 17 tokens at the maximum ratio. The lower limit needs 125 tokens at the minimum ratio.
- The discount alone gives a weight of 0.37 at a distance of 1,000 tokens from the end and 0.14 at 2,000. Early tokens of long answers therefore receive less weight even when both policies agree.

The method used in practice is thus a stabilized heuristic, not an unbiased importance-sampling estimate.

### Algorithm {#algorithm}

1. Sample answers from a known model and keep the correct ones.
2. Store $$\log \pi_\beta(y_t \mid x, y_{<t})$$ for every token.
3. During SFT, compute $$\log \pi_\theta$$ for the same tokens and the clipped log ratios.
4. Go through each answer from the end to the start and accumulate the log ratios. This gives all weights in one pass.
5. Multiply the token losses by the weights and update the model.
6. Run RL from the result, without changes to the RL method.

## Experiments {#experiments}

### Setup {#setup}

| | Logic games | Mathematics |
| --- | --- | --- |
| <span style="white-space:nowrap">Problems</span> | SynLogic and Enigmata, generated puzzles | SYNTHETIC-2, 33,400 problems |
| <span style="white-space:nowrap">SFT data</span> | About 100,000 correct answers of Qwen3-8B | 100,000 checked answers of Qwen3-8B |
| <span style="white-space:nowrap">RL data</span> | SynLogic; Enigmata for the transfer test | DAPO-17k |
| <span style="white-space:nowrap">Evaluation</span> | Pass@1 and pass@8 on held-out puzzles | AIME 2024, AIME 2025, AMC 2023, MATH-500, and an olympiad set |

SFT runs for one epoch. RL is GRPO with learning rate $$10^{-6}$$, batch size 128 and KL coefficient 0.01, the same for every starting point.

### Results after RL {#results-after-rl}

<figure style="margin: 24px 0;" id="figure-3">
  <img src="{{ '/assets/images/research-notes/pear-sft-for-rl-results.webp' | relative_url }}" alt="Accuracy after RL for SFT, a single-step weight, and PEAR on logic games and mathematics.">
  <figcaption><small><strong>Figure 3.</strong> Accuracy after the same RL training. (a) Logic games, from Figure 4a of the paper. (b) Mathematics: mean over five benchmarks of the average correctness of 64 answers per problem, from Table 2. The paper reports no error bars.</small></figcaption>
</figure>

- **The largest gain is on the distilled model.** DeepSeek-distill 1.5B improves from 14% to 39% on mathematics. On AIME 2025, its pass@8 rises from 5% to 35%, the headline number of the paper. The authors explain this by a larger mismatch between this model and the source of the data.
- **The gain is smaller elsewhere.** The other three models gain 4 to 6 points on average. A few single entries do not improve: Qwen2.5-Math has pass@8 of 78% instead of 80% on AMC 2023.
- **The future matters more than the single token.** The single-step weight is below standard SFT for the 4B model on logic games (40% against 42.5%).
- **Transfer.** With SFT on SynLogic and RL on Enigmata, PEAR is better for all four Qwen3 sizes, by 4.7 to 25.2 points.

### Granularity {#granularity}

For the 1.7B model on logic games (Table 7 of the paper):

| Weighting | Pass@1 | Pass@8 |
| --- | ---: | ---: |
| Token level ($$B=1$$) | 45.00% | 70.00% |
| Block of 4 | 60.00% | **83.75%** |
| Block of 8 | **68.75%** | 77.50% |
| Sequence level | 57.50% | 67.50% |

Blocks are best here, and the authors recommend them as the default. The main tables still use the token level.

### When the behavior policy is unknown {#when-the-behavior-policy-is-unknown}

PEAR needs $$\pi_\beta(y_t \mid x, y_{<t})$$, which is not available for data from a closed model. The authors replace $$\pi_\beta$$ by a related open model, a **proxy**. For the 1.7B model, all proxies give 35% to 45% pass@1, against 15% with SFT and 45% with the true $$\pi_\beta$$. The best proxy, Qwen3-32B, also has the highest correlation with the token probabilities of the true model (0.73). All proxies come from the Qwen3 family, like the true model, so a less related proxy is not tested.

### Other checks {#other-checks}

- **Another RL method:** with DAPO instead of GRPO, pass@1 is 60% with PEAR and 42% with SFT.
- **Another task:** on instruction following with a 0.6B model, IF-Eval rises from 37.34% to 57.67%.
- **Parameter changes during RL:** a PEAR model moves farther from the base model during SFT and less during RL. The authors read this as a better preparation.

## Limits of the evidence {#limits-of-the-evidence}

1. **No repeated runs.** The paper reports no random seeds or error bars for its main results. Most logic scores are multiples of 1.25%, which suggests about 80 test puzzles. If so, a score near 45% has a sampling error of about 5.6 points. The gain of the 1.7B model is much larger than that, but many differences between objectives in Figure 1 are not.
2. **The SFT baseline changes.** For the 1.7B model, SFT followed by GRPO reaches 15% in Figure 4a of the paper and 30% in Table 12. PEAR has 45% in both. The gain is therefore 30 or 15 points, depending on the source.
3. **Figure and tables disagree.** The scores before RL in Figure 17 of the paper do not match its Tables 12 and 13. For PEAR with the 4B model, the figure shows about 19% and the table 32.5%. I used the tables. The figure gives correlations of 0.09 and 0.28 instead of my 0.28 and 0.50. The conclusion that the order changes holds in both.
4. **"PEAR does not need a better score before RL" is not shown for every size.** In Table 13, PEAR also starts far above SFT for the 4B model (32.5% against 10%).
5. **The cause is not isolated.** The weights also raise or lower the total size of the loss. The paper varies the clipping range, but I found no control with the same average weight and shuffled positions.

## What this means for VLA policies {#what-this-means-for-vla-policies}

This section is my inference. The paper has no robot experiments.

- **The question transfers.** A vision-language-action (VLA) policy is also trained on demonstrations of another policy, often a human, and then improved on its own rollouts.
- **The ratio is harder to compute.** Human demonstrations have no $$\pi_\beta(a \mid s)$$. A proxy would have to be a policy trained on the same demonstrations.
- **The action head matters.** Policies with discrete action tokens give $$\pi_\theta$$ directly. Flow matching policies do not give a cheap likelihood, so the ratio would need an approximation.
- **There is a tension with coverage.** PEAR lowers the weight of answers that the current model would not produce. Other work asks SFT to add behavior that the model lacks, such as recovery from failures; see [SCORE](/notes/score-demonstrations/) and [SFT Policies as Initializations for RL](/notes/sft-init-for-rl/). PEAR may be a poor choice when the missing behavior is what RL needs. The paper addresses this concern only for language, by counting reasoning words and by the transfer test.

## Practical recommendations {#practical-recommendations}

The first two follow from the experiments. The others are my inference.

1. Compare SFT methods by the result after RL, with the same RL budget.
2. If the source model of the SFT data is known, store its token probabilities when the data are generated. PEAR needs them, and they are cheap to save at that point.
3. Try blocks of 4 or 8 tokens before the token level.
4. Repeat the SFT baseline with several seeds before you interpret a gain.
5. Expect the largest benefit when the source of the data differs strongly from the model being trained.

## References and reproducibility {#references-and-reproducibility}

- All numbers come from arXiv version 2 (28 May 2026), except for the correlations, sampling errors and clipping calculations, which I computed. I did not run the method.
- The scores before RL from Figure 17 of the paper were read from the plot.
- Plot style and palette: [figures4papers](https://github.com/ChenLiu-1996/figures4papers) (CC BY-NC 4.0). The drawing code is new.
