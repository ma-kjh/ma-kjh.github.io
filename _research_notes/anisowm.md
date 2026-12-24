---
layout: research-notes
title: "A World Model Can Predict Well and Still Pick the Wrong Plan"
subtitle: "How AnisoWM changes the geometry of JEPA planning"
note_authors:
  - name: "Jeonghyeon Kim"
    url: "https://ma-kjh.github.io/"
date: 2026-12-23
kind: "Paper Review"
topic: "World Model"
math: true
summary: "Why the variance of a JEPA representation changes how its planner ranks actions."
tags: ["World Models", "JEPA", "Planning"]
permalink: /notes/world-models/anisowm/
---

Suppose a robot can push a block almost to its target in two different ways. Its world model correctly predicts where both pushes end. Can it still pick the worse push? Yes, if the planner measures distance in a representation that makes the worse endpoint look closer.

This is the question behind [Anisotropic Representations Improve Planning in JEPA World Models](https://arxiv.org/abs/2609.37441), a September 2026 preprint by Mingu Kang, Yoori Oh, Sookyung Kim, and Joonseok Lee. I focus on what changes relative to LeWorldModel and what the reported experiments actually test.

<figure id="figure-1">
  <img src="{{ '/assets/images/research-notes/anisowm-training.svg' | relative_url }}" alt="Actual Reacher starting and goal images illustrate the visual planning task. AnisoWM learns a bounded anisotropic target and still scores candidate paths by Euclidean distance in the latent space.">
  <figcaption><small><strong>Figure 1.</strong> AnisoWM changes the training target but keeps the same planner. The Reacher views come from the paper; the candidate paths are schematic.</small></figcaption>
</figure>

## What does the planner measure?

[LeWorldModel](https://arxiv.org/abs/2603.19312) encodes the current image and the goal image into vectors. Its action-conditioned predictor rolls out each candidate action sequence in that vector space. It chooses a sequence with a small predicted terminal distance to the goal:

$$
J_z(U) = \left\|\hat z_H(U)-z_g\right\|_2^2,
\qquad z_g=f_\theta(o_g).
$$

This distance is Euclidean **in the representation**, not necessarily in the state. With a linear encoder $$z=Ax$$ and exact terminal prediction, the same score is $$e^\top A^\top A e$$ for physical terminal error $$e=x_H-x_g$$. The encoder sets the metric even when the predictor makes no mistake.

## How does LeWorldModel compute its loss?

The training loss has two parts. First, the predictor takes the current representation and the action and predicts the next representation. Its prediction loss is the mean squared error against the encoded next image. Second, the regularizer checks that the representations across the batch have not collapsed to the same point.

**SIGReg checks many one-dimensional views of the batch.** Pick a random unit vector $$u$$ and project every latent $$z_n$$ onto it: $$s_n=u^\top z_n$$. For an isotropic target $$\mathcal N(0,I)$$, any unit direction has the same target distribution $$\mathcal N(0,1)$$. A collapsed batch yields nearly identical projections, rather than the expected spread.

<figure id="figure-2">
  <img src="{{ '/assets/images/research-notes/anisowm-loss.svg' | relative_url }}" alt="A batch of latent points is projected onto a unit direction. LeWM uses a standard Gaussian reference. AnisoWM assigns different target variances to different directions in raw coordinates and applies the same standard Gaussian test after rescaling. The test integrates the weighted squared characteristic-function gap, averages over directions, and adds to prediction MSE.">
  <figcaption><small><strong>Figure 2.</strong> How the losses differ. The gray ticks show projected samples. The curves show the two Gaussian targets for one direction, not the quantities subtracted in the loss.</small></figcaption>
</figure>

Rather than fit a histogram or compare sample variances, [LeWorldModel’s SIGReg](https://arxiv.org/html/2603.19312#A1) compares characteristic functions. At a frequency $$t$$, each projected sample contributes a point on the complex unit circle, $$e^{its_n}$$. Average those points and compare the result with the standard Gaussian’s value $$e^{-t^2/2}$$:

$$
\widehat\phi_u(t)=\frac{1}{N}\sum_{n=1}^N e^{its_n},
\qquad
\operatorname{EP}(u)=N\int_{-\infty}^{\infty}
\left|\widehat\phi_u(t)-e^{-t^2/2}\right|^2 w(t)\,dt.
$$

The [released LeWM implementation](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/module.py) uses a Gaussian window, trapezoidal quadrature, and the batch-size factor shown here. The paper’s Appendix A writes the integral without that fixed-batch scale. The result is averaged across the directions. Matching the variance alone does not make this gap small: for example, a two-point distribution concentrated at $$-1$$ and $$+1$$ has variance one but characteristic function $$\cos t$$, not $$e^{-t^2/2}$$.

### One batch, worked out by hand

Think of the batch as a spreadsheet. Each row belongs to one observation. Each column is one number produced by the encoder. A direction vector gives one weight per column. To project a row, multiply its two entries by those weights and add. The first row below gives $$1/\sqrt2+1/\sqrt2=\sqrt2$$. The second row sums to zero.

<figure id="figure-3">
  <img src="{{ '/assets/images/research-notes/anisowm-worked.svg' | relative_url }}" alt="Worked toy calculations with four latent row vectors, one 45-degree projection, a diagonal Gaussian target, and one characteristic-function frequency.">
  <figcaption><small><strong>Figure 3.</strong> A toy batch worked out by hand. These are not measured model features or losses.</small></figcaption>
</figure>

The diagonal target says how much spread to expect in each column. In the horizontal direction the target variance is 1.5, so dividing the projected values by $$\sqrt{1.5}$$ makes the target variance one. At 45° the two columns contribute equally. The target variance is $$(1.5+0.5)/2=1$$, so that raw projection already has unit target variance. Neither statement says the four observed samples are Gaussian.

**The implementation rescales before projecting.** It divides the first column by $$\sqrt{1.5}$$ and the second by $$\sqrt{0.5}$$. The first row becomes $$(\sqrt{2/3},\sqrt2)$$. Its new 45° projection is $$1+1/\sqrt3\approx1.58$$. This is not the same as taking the old 45° projection and dividing it by one. The raw directional variance is a way to understand the target; the implementation tests many directions in the rescaled coordinates.

For the LeWM projection in the figure, choose just one frequency $$t=\pi/(2\sqrt2)$$. The projected samples rotate around the unit circle to $$i$$, $$1$$, $$1$$, and $$-i$$. The real parts average to 0.5 and the imaginary parts cancel. The standard normal gives about 0.540 at this frequency. The loss squares this gap and combines it with gaps at the other frequencies. It then averages over directions and adds the result, multiplied by $$\lambda$$, to the prediction loss.

## How can correct prediction still give the wrong ranking?

LeWorldModel uses SIGReg to encourage a noncollapsed representation that resembles an isotropic Gaussian. Suppose the training states have covariance $$\Sigma$$ and an invertible linear encoder exactly whitens them. Then $$A\Sigma A^\top=I$$, so

$$
A^\top A = \Sigma^{-1},
\qquad
J_z(U) = e^\top\Sigma^{-1}e.
$$

A direction with little variation in the training data then costs more per unit of error. For example, if $$\Sigma=\operatorname{diag}(4,1)$$, a horizontal error is weighted one fourth as much as an equal vertical error. When the goal is not reachable exactly, this can reverse the ranking of two feasible endpoints.

<figure id="figure-4">
  <img src="{{ '/assets/images/research-notes/anisowm-ranking.svg' | relative_url }}" alt="Two candidate errors are shown relative to the same goal: A equals 1.1 horizontally, B equals 0.8 vertically. Physical cost prefers B (0.64 against 1.21); inverse-covariance latent cost prefers A (0.3025 against 0.64).">
  <figcaption><small><strong>Figure 4.</strong> A two-dimensional illustration. The predicted endpoints are the same. Changing the metric reverses which plan wins.</small></figcaption>
</figure>

The paper goes beyond the whitening identity. In a linear Gaussian setting with small process noise, it analyzes global minima of the **joint** prediction and regularization objective. In the limit the isotropic target selects $$A^\top A \to q\Sigma^{-1}$$ for a positive constant $$q$$. The constant does not affect ordering. The authors construct cases with positive planning regret even when conditional-mean prediction is exact. That is an existence result under specific assumptions. It is not a claim that SIGReg always hurts planning.

## What does AnisoWM change?

AnisoWM keeps the predictor architecture, prediction loss, and Euclidean planner. It changes the regularizer. Instead of matching the features to $$\mathcal N(0,I)$$, it learns a diagonal target $$\mathcal N(0,\Lambda)$$ with a fixed total variance and a bounded ratio between the largest and smallest coordinate variances:

$$
\Lambda = \operatorname{diag}(v_1,\ldots,v_D),\qquad
\sum_{i=1}^{D}v_i=D,\qquad
\frac{\max_i v_i}{\min_i v_i}\le\kappa,\qquad v_i>0.
$$

In the original latent coordinates, a unit direction $$u$$ now has target variance $$u^\top\Lambda u$$. The implementation does not directly swap out the characteristic function on each raw projection. It rescales the batch of latent features $$Z$$ by $$\Lambda^{-1/2}$$ and then runs the same standard-normal test:

$$
\mathcal L = \mathcal L_{\mathrm{pred}} +
\lambda \, \widehat{\mathcal R}_{\mathrm{SIGReg}}\!\left(\Lambda^{-1/2}Z\right).
$$

Only this branch sees the scaled features. Prediction and planning still use the original $$z$$. The target is initialized at $$I$$ and updated through the regularizer. Once training is done, $$\Lambda$$ is discarded. The authors give an equivalent bounded-logit parameterization in [Section 4.2](https://arxiv.org/html/2609.37441v1#S4.SS2).



### Implementation: what changes, and what is not publicly available

The [authors' public project repository](https://github.com/rkdrn79/AnisoWM-page/tree/7a6ee417f1f11e05c88e21262e353377739a6b54) contains the project page and visual materials, not the training implementation. I could not verify a complete released AnisoWM training repository. Therefore the following walkthrough is **adapted pseudocode from [Appendix F.1, Algorithm 1](https://arxiv.org/html/2609.37441v1#A6.SS1)**, combined with the verified [official LeWM SIGReg implementation](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/module.py#L10-L36), not an excerpt from an executed AnisoWM training script.

The paper parameterizes the diagonal via learnable logits initialized to zero. Applying a softmax times $$D$$ keeps the total variance at $$D$$. The authors specify clipping the logits after every optimizer update, so their largest possible difference is $$\log\kappa$$. Exponentiating this difference bounds the largest-to-smallest variance ratio by $$\kappa$$.

```python
# Adapted pseudocode: the target has D trainable coordinates.
alpha = nn.Parameter(torch.zeros(D))
# Include alpha in the optimizer, with weight_decay=0.

# In each forward pass:
variance = D * torch.softmax(alpha, dim=0)
z_standardized = z * variance.rsqrt()
loss = pred_loss(z, actions) + 0.09 * sigreg(z_standardized)

# Immediately after optimizer.step():
with torch.no_grad():
    alpha.clamp_(-0.5 * math.log(kappa), 0.5 * math.log(kappa))
```

The point is **where the transformed tensor goes**. The prediction loss and terminal planning cost operate on unstandardized embeddings. Only the regularizer uses standardized coordinates. The optimizer applies the same learning-rate schedule to the logits, but no weight decay. Setting $$\kappa=1$$ projects all logits to zero, recovering the isotropic target.

For distributed training the published algorithm also synchronizes the sketch directions by seeding them with the global step, averages the empirical characteristic function across equal-sized workers, and uses the global batch size. This differs from the inspected LeWM source, which is explicitly single-GPU. A detail to check when reproducing the regularizer: the released LeWM code doubles interior quadrature weights on the positive half-grid for symmetry, while Algorithm 1 as written integrates the nonnegative grid with `trapz`. The printed pseudocode alone does not establish whether the original experiment used that same multiplicative convention. I would keep an explicit record of it rather than assume identical effective regularization weights.

<details>
<summary>What determines the learned weighting?</summary>
<p>In the paper’s small-noise analysis, the induced metric approaches $q\Sigma^{-1/2}L\Sigma^{-1/2}$, where $L$ is the learned target expressed in state-whitened coordinates. It minimizes $\operatorname{tr}(LR)$ over the allowed target family, with $R=\Sigma^{-1/2}W\Sigma^{-1/2}$ and $W$ the process-noise covariance shape. This can favor predictable directions. It does not guarantee a match to the task metric: the right allocation must be both feasible and selected by prediction. See <a href="https://arxiv.org/html/2609.37441v1#S4.SS3">Proposition 2 and Equation 14</a>.</p>
</details>

## Does the new geometry help in practice?

The authors report higher planning success on all four visual-control tasks at $$\kappa=2$$. The difference against the published LeWorldModel reference is 6 points on TwoRoom, 3 on Reacher, 1 on PushT, and 5 on Cube. The comparison uses the published LeWorldModel reference, not the independently reproduced baseline also discussed in the [OpenReview submission](https://openreview.net/forum?id=SDTfkFAJrF).

<figure id="figure-5">
  <img src="{{ '/assets/images/research-notes/anisowm-success.svg' | relative_url }}" alt="Reported planning success in percent for published LeWorldModel then AnisoWM: TwoRoom 87 and 93, Reacher 86 and 89, PushT 96 and 97, Cube 74 and 79.">
  <figcaption><small><strong>Figure 5.</strong> Planning success reported in <a href="https://arxiv.org/html/2609.37441v1#S5.F2">Figure 2 of arXiv v1</a>. Values are from the paper, not a new run.</small></figcaption>
</figure>



### How the reported evaluation is controlled

Appendix F.1 specifies 15 training epochs and three seeds (3072, 1234, 42). The model and regularizer use 192 latent dimensions, batch size 128, AdamW with peak learning rate $$5\times10^{-5}$$ and weight decay $$10^{-3}$$ for model parameters, 1,024 sketches and 17 quadrature knots. The usual bound is $$\kappa=2$$. CEM evaluates 300 sampled sequences with 30 elites for 30 iterations, then assesses 50 recorded start–goal pairs per environment and seed, with goals 25 environment steps ahead and a 50-step budget. The reported AnisoWM success rates aggregate those three seed runs; they are not a fresh evaluation from this note.

The ordering experiment in [Appendix F.2](https://arxiv.org/html/2609.37441v1#A6.SS2) is separate from that planning-success experiment. Both checkpoints score the same recorded candidate sequences, after excluding sequences generated by either checkpoint. Cases with fewer than eight eligible candidates or identical realized outcomes are removed. Pairwise cost ties count as one half; case-level accuracies are averaged equally. This detail matters because it avoids favoring a checkpoint that generated easier candidates, and it defines a different quantity from success rate.

The more informative diagnostic for me is [Table 1](https://arxiv.org/html/2609.37441v1#S5.T1). Both models score the **same recorded action sequences**. The authors ask whether a lower latent cost is assigned to the sequence that actually reached the better outcome. They score realized images with $$J_{\mathrm{enc}}$$ to isolate the encoder, and predicted terminal latents with $$J_{\mathrm{pred}}$$ to include rollout error. For Reacher, the realized-image agreement rises from 0.790 to 0.893 in the arXiv comparison. For PushT, it changes from 0.647 to 0.641. This is why I would not read the table as evidence that the encoder improves the ordering on every task.

The simulator image crops in Figures 1 and 5 come from [Kang et al., arXiv v1, Appendix F](https://arxiv.org/html/2609.37441v1#A6) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). They illustrate the published tasks and are not new rollouts.

The authors’ [project page](https://rkdrn79.github.io/AnisoWM-page/) shows side-by-side rollouts. These are illustrations. The quantitative comparisons are the better reference for evaluating the method. Larger $$\kappa$$ was not consistently better, and the headline result does not isolate learned allocation from all fixed anisotropic alternatives.

## What to check when changing the representation

I would measure prediction error and planning agreement separately. A representation that is easier to predict can still be a poor measure of task progress. I would first compare realized-endpoint rankings on the same actions, then ask whether the planner’s predicted rankings and actual success improve too.

[Paper and appendices](https://arxiv.org/html/2609.37441v1) · [Project page](https://rkdrn79.github.io/AnisoWM-page/) · [ICLR 2027 submission](https://openreview.net/forum?id=SDTfkFAJrF)
