---
layout: research-notes
title: "Finetuning with Sampling: Why the Training Trajectory Matters"
subtitle: "Information projection and the gap between expert demonstrations and the learner"
note_authors:
  - name: "Jeonghyeon Kim"
    url: "https://ma-kjh.github.io/"
date: 2026-12-24
kind: "Paper Review"
topic: "VLA"
math: true
summary: "A close reading of projection sampling, its practical implementation, and how it could inform continuous-control data alignment."
tags: ["VLA", "Sampling", "MCMC", "Post-training"]
permalink: /notes/vla/finetuning-with-sampling/
---

An expert may solve a task with a sequence of decisions that the student would almost never make. Training the student to imitate that entire sequence is different from finding another successful solution that the student already has the machinery to express. This distinction motivates [Finetuning with Sampling: SFT Learns Better Than You Think](https://arxiv.org/abs/2610.02140) by Aayush Karan, Sitan Chen and Yilun Du (2026).

Although the experiments concern language models rather than robots, the paper is especially interesting for VLA post-training: it locates the intervention in the training distribution rather than the learning objective.

<figure>
  <img src="{{ '/assets/images/research-notes/finetuning-with-sampling-pipeline.svg' | relative_url }}" alt="An expert trajectory is rewritten through an expert-conditioned proposal, independently scored with the base model, then used for standard supervised fine-tuning." loading="lazy">
  <figcaption>Figure 1. Why the original demonstration is an information source rather than a mandatory imitation target. Original explanatory schematic based on Section 4 and Algorithm 1.</figcaption>
</figure>

## 1. The distribution, not just the loss

For question $$q$$, a frozen language model defines a distribution over token sequences $$x=(x_1,\ldots,x_T)$$:

$$
p_b(x\mid q)=\prod_{t=1}^{T}p_b(x_t\mid q,x_{<t}).
$$

A dataset contains question–expert pairs $$(q,x^E)$$. Standard SFT minimizes the negative log-likelihood averaged over the demonstrations:

$$
\mathcal L_{\mathrm{SFT}}(\theta)=\mathbb E_{(q,x)\sim\mathcal D}[-\log p_\theta(x\mid q)].
$$

For a vocabulary of size $$V$$, the model emits logits $$Z\in\mathbb R^{T\times V}$$. Selecting the observed token in each row of the log-softmax gives $$T$$ log-probabilities; their sum is the conditional sequence log-likelihood. This makes explicit why the likelihood of an entire solution, rather than its individual words in isolation, is relevant.

The paper defines an information-equivalence set $$\mathcal C_q$$ of valid responses, e.g. alternative reasoning traces leading to the correct result. Distinct chains of thought can be valid; superficial similarity to the expert is not required. The ideal data distribution is the information projection

$$
p^*=\arg\min_{r:\,r(\mathcal C_q)=1}D_{\mathrm{KL}}(r\|p_b).
$$

Assuming $$Z_q=p_b(\mathcal C_q\mid q)>0$$, its unique solution is

$$
p^*(x\mid q)=\frac{p_b(x\mid q)\mathbf1[x\in\mathcal C_q]}{Z_q}.
$$

The key identity (paper Proposition 1) follows by substituting $$p_b=Z_qp^*$$ inside $$\mathcal C_q$$:

$$
D_{\mathrm{KL}}(r\|p_b)=D_{\mathrm{KL}}(r\|p^*)-\log Z_q.
$$

Only the first term depends on $$r$$. The minimum is therefore attained at $$r=p^*$$, and the unavoidable KL cost of the constraint is $$\log(1/Z_q)$$. In the high-success regime, simply drawing from the base and rejecting wrong answers would produce this same conditional distribution. If success is rare with probability $$Z_q$$, the expected number of independent attempts for one success is $$1/Z_q$$. The expert becomes particularly useful when $$Z_q$$ is small, though positive base support is still necessary.

## 2. Metropolis–Hastings: theoretical target vs. actual algorithm

For a current sequence $$x$$, construct a candidate $$y$$ by modifying a suffix with an expert-conditioned proposal $$K(y\mid x,x^E,q)$$. Exact MH accepts a proposal with probability

$$
\alpha(x,y)=\min\left(1,\frac{p_b(y\mid q)\mathbf1[y\in\mathcal C_q]K(x\mid y,x^E,q)}{p_b(x\mid q)\mathbf1[x\in\mathcal C_q]K(y\mid x,x^E,q)}\right).
$$

A rejected candidate leaves the current chain state unchanged. Under a stationary, irreducible, aperiodic chain on the valid set, exact MH targets $$p^*$$. Its transition kernel $$M$$ satisfies $$Mp^*=p^*$$. Applying the data-processing inequality gives

$$
D_{\mathrm{KL}}(Mr\|Mp^*)\le D_{\mathrm{KL}}(r\|p^*).
$$

Together with the constant-shift identity, this yields paper Proposition 3, $$D_{\mathrm{KL}}(r_{k+1}\Vert p_b)\le D_{\mathrm{KL}}(r_k\Vert p_b)$$. This is a distribution-level result. It does not prove that each accepted sequence increases likelihood, that real-world proposals are irreducible, or that a finite run has mixed.

Algorithm 1 grows a partial response block by block. Within each growing prefix it picks a uniformly random cut point, preserves the prefix before that point, and resamples the suffix with the expert solution in context. The base-model likelihood is then evaluated with the question alone. Thus the generator gets extra information that the eventual learned model is not given at inference.

A crucial detail: the implementation is not exact MH. Appendix C.2 deliberately skips the reverse-proposal correction and accepts only when base likelihood improves. The released [boost_sci.py](https://github.com/aakaran/finetuning-with-sampling/blob/main/boost_sci.py) makes the distinction even sharper:

- `proposal_vLLM` uses the expert solution and current prefix in the prompt, sampling at temperature 0.6 with repetition penalty 1.05.
- `get_logprobs_vLLM` gathers generated-answer token log-probabilities under the original question prompt and returns their **mean**, not their sum.
- `proj_samp_vLLM` grows a response, chooses a random suffix cut, and swaps only when the new mean score is strictly higher. The candidate may vary in length because EOS can end generation early.

The source-level behavior is therefore greedy length-normalized score improvement, not a proof of exact stationary sampling.

```python
# Explanatory pseudocode of the released chemistry implementation.
# Not a verbatim copy and not exact MH.
x = []
for block in blocks:
    x = expert_conditioned_extend(question, expert, x, block)
    score = mean_base_token_logprob(question, x)
    for _ in range(mcmc_steps):
        cut = random_index(len(x))
        y = expert_conditioned_extend(question, expert, x[:cut], len(x)-cut)
        new_score = mean_base_token_logprob(question, y)
        if new_score > score:
            x, score = y, new_score
    if eos_in(x):
        break
return x
```

The final response is graded, and the repository saves accepted-candidate history and correctness in JSONL. The paper reports 94.33% retained accuracy on Qwen chemistry, 93.94% on Olmo chemistry, 95.33% on math, and 95.86% on medical data. These are strong but imperfect information preservation; a prompt is not a hard semantic constraint.

### Computational budget

For fixed block size $$B$$, maximum response length $$T$$, and $$N$$ inner iterations, the paper estimates resampled tokens at approximately $$\vert \mathcal D\vert NT^2/(4B)$$. The source code separately names the number of blocks `block_num`, with block length `max_new_tokens // block_num`; do not conflate block count and width. The paper lists 1856 maximum tokens, 32 blocks and 10 iterations. SFT uses AdamW, cosine scheduling, gradient clipping at 1 and a hyperparameter sweep; the released README suggests LR $$5\times10^{-5}$$, two epochs, batch 16 for chemistry and math. Compute is moved to dataset construction, not removed.

## 3. What the experiments establish

<figure>
  <img src="{{ '/assets/images/research-notes/finetuning-with-sampling-results.svg' | relative_url }}" alt="Published results compare task accuracy and average prior-capability accuracy on chemistry, mathematics and medical tasks." loading="lazy">
  <figcaption>Figure 2. Redrawn from Table 1 of Karan et al. (2026), using percentages. Math task score is the average of four math benchmarks; the other task scores use their corresponding test set. This is published evidence, not a new experiment.</figcaption>
</figure>

The most informative comparison is not only SFT against RL, but **rewrite SFT against sampling SFT**. In chemistry (Qwen2.5-7B-Instruct), sampling reaches 66.0% versus 61.8% vanilla SFT and 61.3% a single rewrite. Mean prior accuracy is 58.6%, close to the base's 59.7%, whereas vanilla SFT drops to 52.0%.

On Qwen2.5-3B, the average of four math tests increases from 31.8% to 53.4%, above GRPO (45.7%) and UFT (45.2%); an additional RL stage reaches 56.7%. The MATH(3–5) test itself is 49.5% for sampling SFT, versus 45.7% GRPO and 47.0% UFT.

Medical question-answering is more nuanced: sampling SFT reaches 45.8%, below OPSD's 46.6%, but its mean prior-capability score is 51.6% vs. 50.1% for OPSD and 35.3% vanilla SFT. The medical evaluator is GPT-5-mini, not human clinical verification. Olmo chemistry likewise provides a mixed result: 58.3% vs. 59.7% OPSD, with stronger prior retention (61.7% vs. 60.0%).

A useful causal control is learner mismatch (Appendix B): when Qwen is fine-tuned using traces modified for Olmo, chemistry accuracy drops to 57.33%; mixing Qwen-targeted traces with original data yields 62.14%. These comparisons support the hypothesis that the alignment should be **learner-specific**, rather than generic expert rewriting.

The authors also report pass-at-$$k$$ curves for Olmo chemistry, with sampling SFT remaining above the base at larger sample budgets (Figure 4), and lower estimated KL as sampling steps increase (Figure 5). This motivates more than mere inference-time sharpening, but finite pass-at-$$k$$ cannot prove that the base model assigned exactly zero probability to solutions.

## 4. What changes in robotic action space?

An action chunk for a VLA is naturally a matrix $$A\in\mathbb R^{H\times d_a}$$, where $$H$$ is the prediction horizon and $$d_a$$ is the action dimension. A complete rollout is a sequence $$\tau=(o_0,a_0,o_1,a_1,\ldots,o_T)$$ under environment transitions and the language goal $$g$$. In a hypothetical exact extension,

$$
q^*(\tau\mid g)=\frac{p_b(\tau\mid g)\mathbf1[S(\tau,g)=1]}{\Pr_{p_b}(S=1\mid g)}.
$$

Unlike language, the next observation depends physically on the previous action. Changing a suffix requires rolling out the environment, not just changing action tokens in a recorded array. Also, a flow-matching action head typically does not expose normalized action likelihood with the same ease as an autoregressive token model. A surrogate energy $$E_b(A,o,g)$$ can motivate a new sampling target, but is not automatically $$-log p_b(A\mid o,g)$$.

The paper is therefore a strong motivation for data alignment but not a ready-made VLA algorithm. A clean follow-on study should separately test physical success, compatibility with the frozen reference, diversity, rollout cost, and held-out task success after SFT. Compare expert replay, independent successful base rollouts, expert-conditioned samples, and a compute-matched RL baseline. A constrained target must preserve task success; a low action energy alone cannot certify it. No robotic result is claimed in this review.

## References and reproducibility

- Karan, Chen & Du, [Finetuning with Sampling: SFT Learns Better Than You Think](https://arxiv.org/html/2610.02140v1), arXiv 2026. Sections 4–5, Propositions 1–3, Algorithm 1, Table 1, Appendix B–C.
- [Official PyTorch implementation](https://github.com/aakaran/finetuning-with-sampling), specifically [boost_sci.py](https://github.com/aakaran/finetuning-with-sampling/blob/main/boost_sci.py) and README. Code inspected, not executed for reproduction.
- Projection sampling uses autoregressive probabilities; the continuous-control extension in Section 4 above is interpretation, not a result of the paper.
