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

<style>
.note-body .math-inline mjx-container { display: inline !important; overflow: visible !important; max-width: none !important; vertical-align: baseline !important; }
.note-body .math-inline { white-space: nowrap; }
@media (max-width: 600px) { .note-body .math-display mjx-container { font-size: 93% !important; } .note-body table th:first-child, .note-body table td:first-child { white-space: nowrap; } }
</style>

Suppose a robot can push a block almost to its target in two different ways. Its world model correctly predicts where both pushes end. Can it still pick the worse push? Yes, if the planner measures distance in a representation that makes the worse endpoint look closer.


<figure id="planning-distance-mismatch">
  <img src="{{ '/assets/images/research-notes/anisowm-planning-mismatch.png' | relative_url }}" alt="In physical space endpoint A is one unit from the goal and B is two units away. In the learned representation A is 2.5 units from the goal and B is 0.9 units away, reversing the preferred plan.">
  <figcaption><small><strong>Conceptual illustration.</strong> A is closer to the goal in physical space (1.0 &lt; 2.0), but the ordering reverses in the learned representation (2.5 &gt; 0.9). The planner chooses B despite predicting both outcomes correctly. The numbers are illustrative, not experimental measurements. <a href="{{ '/assets/images/research-notes/anisowm-planning-mismatch.excalidraw' | relative_url }}">Editable Excalidraw source</a>.</small></figcaption>
</figure>

This is the question behind [Anisotropic Representations Improve Planning in JEPA World Models](https://arxiv.org/abs/2609.37441), a September 2026 preprint by Mingu Kang, Yoori Oh, Sookyung Kim, and Joonseok Lee. I focus on what changes relative to LeWorldModel and what the reported experiments actually test.

<figure id="figure-1">
  <img src="{{ '/assets/images/research-notes/anisowm-training.svg' | relative_url }}" alt="Actual Reacher starting and goal images illustrate the visual planning task. AnisoWM learns a bounded anisotropic target and still scores candidate paths by Euclidean distance in the latent space.">
  <figcaption><small><strong>Figure 1.</strong> AnisoWM changes the training target but keeps the same planner. The Reacher views come from the paper; the candidate paths are schematic.</small></figcaption>
</figure>


## Reading Figure 1 as an implementation: training versus planning

The starting and goal images in Figure 1 illustrate the inputs to **planning**, not a training pair. Training draws consecutive observations and actions from recorded trajectories. AnisoWM keeps the LeWorldModel encoder and action-conditioned predictor, modifying only the coordinates passed to the regularizer.

### Input tensors and prediction loss

The paper and released LeWM code specify a batch size of 128, an observation sequence length of four, a context length of three, and a latent dimension of 192. The CLS token from ViT-Tiny is passed through a projection MLP to produce one 192-dimensional vector per observation.

| Tensor | Shape | Meaning |
| :--- | :--- | :--- |
| pixels | (128, 4, 3, 224, 224) | Preprocessed image sequence |
| z | (128, 4, 192) | Original latent sequence |
| a | (128, 4, action_emb_dim) | Action embeddings |
| pred | (128, 3, 192) | Predicted next embeddings |
| target | (128, 3, 192) | Encoded next observations |

<details markdown="1" class="code-toggle">
<summary>Show prediction tensor code</summary>

```python
output = model.encode(batch)
z = output["emb"]      # [128, 4, 192]
a = output["act_emb"]  # [128, 4, action_emb_dim]

context = z[:, :3]
target = z[:, 1:4]

pred = model.predict(context, a[:, :3])
loss_pred = F.mse_loss(pred, target)
```

</details>

The causal predictor produces a next-step embedding at each context position. Its mean squared error is averaged over the three positions, batch, and latent dimensions:

<div class="math-display" markdown="0">
\[
\mathcal L_{\mathrm{pred}}
=\frac{1}{3BD}\sum_{b=1}^{B}\sum_{t=0}^{2}
\left\|\hat z_{b,t+1}-z_{b,t+1}\right\|_2^2.
\]
</div>

The released LeWM training step does not apply a separate stop-gradient to the target embedding, so the encoder and predictor are optimized jointly.

### What does a target variance of one mean?

Imagine encoding 128 different images, each as a vector of 192 numbers. This produces a 128-by-192 matrix. **Variance is measured across the 128 values in a single column, not across the 192 coordinates of one embedding.** The released LeWM implementation checks the sample distribution across the batch at each time position.

<figure id="isotropic-gaussian-target">
  <img src="{{ '/assets/images/research-notes/anisowm-isotropic-target.png' | relative_url }}" alt="Four observation embeddings have coordinate variances 1 and 4. A circular target contour illustrates the standard isotropic Gaussian with variance one along both axes.">
  <figcaption><small><strong>Conceptual illustration.</strong> The observed points on the left have unequal coordinate spread. The right-hand circle is an equal-density contour of the isotropic Gaussian target, not observed data or a measured result.</small></figcaption>
</figure>

For the four artificial embeddings in the illustration,

<div class="math-display" markdown="0">
\[
Z=\begin{bmatrix}
-1&amp;-2\\
-1&amp;2\\
1&amp;-2\\
1&amp;2
\end{bmatrix},\qquad \mu=(0,0),
\]
</div>

<div class="math-display" markdown="0">
\[
\begin{aligned}
\operatorname{Var}_{N}(Z_{:,1})&amp;=\frac{1+1+1+1}{4}=1,\\
\operatorname{Var}_{N}(Z_{:,2})&amp;=\frac{4+4+4+4}{4}=4.
\end{aligned}
\]
</div>

<details markdown="1" class="code-toggle">
<summary>Show the variance calculation</summary>

```python
z = torch.tensor([
    [-1., -2.],
    [-1.,  2.],
    [ 1., -2.],
    [ 1.,  2.],
])
z.mean(dim=0)                # tensor([0., 0.])
z.var(dim=0, correction=0)  # tensor([1., 4.])
```

</details>

The second coordinate has twice the standard deviation and four times the variance of the first. LeWM's regularizer encourages the encoded distribution to resemble a standard multivariate Gaussian with zero mean, unit coordinate variance and zero cross-coordinate covariance:

<div class="math-display" markdown="0">
\[
\begin{gathered}
z\sim\mathcal N(0,I_D),\\
\mathbb E[z_i]=0,\quad \operatorname{Var}(z_i)=1,\\
\operatorname{Cov}(z_i,z_j)=0\ (i\ne j).
\end{gathered}
\]
</div>

> **Important:** This is neither a request to set each individual latent coordinate to one nor to force each embedding to have unit L2 norm. The variance computation above is a diagnostic illustration. SIGReg instead compares projected distributions with a Gaussian across many directions, testing differences in distributional shape even when the mean and covariance agree.

### SIGReg step by step: projection, characteristic function, Epps–Pulley loss

Why can SIGReg be nonzero even when the projected samples already have mean zero and variance one? The next illustration follows its actual computation rather than comparing only moments.

<figure id="sigreg-calculation">
  <img src="{{ '/assets/images/research-notes/anisowm-sigreg-calculation.png' | relative_url }}" alt="Four embeddings project to plus or minus one, then are rotated onto the complex unit circle at frequency 1.875. The empirical characteristic function mean is minus 0.300 and the Gaussian reference is 0.172; the gap is integrated across 17 frequencies and averaged across 1,024 directions.">
  <figcaption><small><strong>SIGReg calculation.</strong> One projection direction yields four scalars. At one of the 17 frequencies, the scalars are mapped to complex unit-circle points and averaged. The empirical characteristic function is compared against the Gaussian characteristic function. The imaginary component happens to vanish in this symmetric toy example; both components enter the general loss.</small></figcaption>
</figure>

**1. Project the batch onto a random unit direction.**

The implementation samples 1,024 Gaussian vectors in the latent space and normalizes each to unit length. Suppose that one direction is the first coordinate axis:

<div class="math-display" markdown="0">
\[
\begin{gathered}
u=\begin{bmatrix}1\\0\end{bmatrix},\quad
Z=\begin{bmatrix}-1&amp;-2\\-1&amp;2\\1&amp;-2\\1&amp;2\end{bmatrix},\\
p=Zu=\begin{bmatrix}-1\\-1\\1\\1\end{bmatrix}.
\end{gathered}
\]
</div>

These four projected values have mean zero and variance one, but are concentrated only at minus and plus one, not spread continuously like a standard normal distribution.

**2. Map each projected value to a point on the complex unit circle.**

Rather than estimate a PDF or histogram, SIGReg calculates the empirical characteristic function (ECF). At frequency <span class="math-inline" markdown="0">\(t\)</span>, each projected value contributes

<div class="math-display" markdown="0">
\[
e^{itp_n}=\cos(tp_n)+i\sin(tp_n).
\]
</div>

Here <span class="math-inline" markdown="0">\(t\)</span> denotes frequency, not a trajectory time index. The official code uses 17 evenly spaced frequencies from zero to three. At the actual grid knot <span class="math-inline" markdown="0">\(t=1.875\)</span>:

<div class="math-display" markdown="0">
\[
\begin{array}{c|c}
p_n &amp; e^{itp_n}\\ \hline
-1 &amp; -0.2995-0.9541i\\
-1 &amp; -0.2995-0.9541i\\
+1 &amp; -0.2995+0.9541i\\
+1 &amp; -0.2995+0.9541i
\end{array}
\]
</div>

The imaginary parts cancel, leaving

<div class="math-display" markdown="0">
\[
\begin{aligned}
\widehat\phi_u(t)&amp;=\frac1N\sum_{n=1}^{N}e^{itp_n}\\
&amp;=\cos(t)\approx-0.2995+0i.
\end{aligned}
\]
</div>

**3. Compare the empirical characteristic function with the Gaussian reference.**

Projecting a standard multivariate Gaussian onto any unit direction gives a standard univariate Gaussian. Its characteristic function is known analytically:

<div class="math-display" markdown="0">
\[
\begin{gathered}
\phi_{\mathcal N(0,1)}(t)=e^{-t^2/2},\\
\phi_{\mathcal N(0,1)}(1.875)\approx0.1724+0i.
\end{gathered}
\]
</div>

The squared complex gap includes both real and imaginary components:

<div class="math-display" markdown="0">
\[
E_u(t)=\left|\widehat\phi_u(t)-e^{-t^2/2}\right|^2,
\]
</div>

<div class="math-display" markdown="0">
\[
\begin{aligned}
E_u(1.875)&amp;\approx(-0.2995-0.1724)^2+0^2\\
&amp;\approx0.2227.
\end{aligned}
\]
</div>

The variance already equals one, but **the error is not zero**: the distributional shape differs from the Gaussian.

**4. Integrate the errors across the 17 frequencies and average across directions.**

The computation is repeated at every frequency, weighted by a Gaussian window and integrated using trapezoidal quadrature. The released LeWM implementation exploits symmetry on the positive half-grid and scales by the batch size:

<div class="math-display" markdown="0">
\[
\operatorname{EP}_u\approx
2B\int_0^3 E_u(t)e^{-t^2/2}\,dt.
\]
</div>

It computes this statistic at each time location and for each of the 1,024 directions, then averages:

<div class="math-display" markdown="0">
\[
\mathcal L_{\mathrm{SIGReg}}=
\frac1{TM}\sum_{\tau=1}^{T}
\sum_{m=1}^{M}\operatorname{EP}_{\tau,u_m}.
\]
</div>

Here <span class="math-inline" markdown="0">\(T\)</span> represents the observation sequence length and <span class="math-inline" markdown="0">\(M\)</span> is the number of random projection directions. The value 0.2227 was the squared gap at one frequency, not the final loss.

**5. A runnable PyTorch version of the numerical example**

<details markdown="1" class="code-toggle">
<summary>Show the numerical SIGReg example</summary>

```python
import torch

z_demo = torch.tensor([
    [-1., -2.], [-1., 2.],
    [ 1., -2.], [ 1., 2.]
])
u = torch.tensor([1., 0.])
p = z_demo @ u                 # [4]
freq = torch.linspace(0, 3, 17)

angle = p[:, None] * freq       # [4, 17]
real = angle.cos().mean(dim=0)  # [17]
imag = angle.sin().mean(dim=0)  # [17]
target = torch.exp(-freq.square() / 2)

error = (real - target).square() + imag.square()
weighted_error = error * target

print(freq[10])    # 1.875
print(real[10])    # -0.29953
print(imag[10])    # 0.0
print(target[10])  # 0.17242
print(error[10])   # 0.22274

# One direction; symmetric integration over [-3, 3].
ep = 2 * len(p) * torch.trapezoid(weighted_error, freq)
# approx. 0.41132
```

</details>

**6. The same calculation for a full LeWM batch**

The following single-GPU teaching implementation expresses the [released SIGReg implementation](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/module.py#L10-L36) using explicit tensor dimensions.

<details markdown="1" class="code-toggle">
<summary>Show the full-batch SIGReg implementation</summary>

```python
import torch
import torch.nn.functional as F

def sigreg_explicit(z):
    # Input z: [B, T, D] = [128, 4, 192]
    zt = z.transpose(0, 1).float()
    T, B, D = zt.shape

    M, K = 1024, 17
    U = torch.randn(D, M, device=zt.device)
    U = F.normalize(U, dim=0)

    projected = zt @ U          # [T, B, M]
    freq = torch.linspace(0, 3, K, device=zt.device)

    angle = projected[..., None] * freq
    # [T, B, M, K] = [4, 128, 1024, 17]

    re = angle.cos().mean(dim=1)  # [T, M, K]
    im = angle.sin().mean(dim=1)  # [T, M, K]

    target = torch.exp(-freq.square() / 2)
    gap2 = (re - target).square() + im.square()

    # Gaussian weighting, symmetric half-grid integration
    ep = 2 * B * torch.trapezoid(
        gap2 * target, freq, dim=-1
    )                            # [T, M]

    return ep.mean()             # scalar
```

</details>

Notice that this function never calls <code>torch.var()</code>. Gradients propagate through the projection, trigonometric functions, batch means, complex gap, and quadrature back to the encoder. I checked the example numbers by directly evaluating the formula; the reconstructed PyTorch code has not been used here to train a new model. AnisoWM's change is to feed the function a coordinate-rescaled latent instead of the original one. The Epps–Pulley calculation itself stays the same.

### Adding the learnable target

AnisoWM parameterizes the 192 target coordinate variances with trainable logits:

<div class="math-display" markdown="0">
\[
\begin{gathered}
\alpha\in\mathbb R^D,\\
v_i=D\frac{\exp(\alpha_i)}{\sum_{j=1}^{D}\exp(\alpha_j)},\\
\Lambda=\operatorname{diag}(v_1,\ldots,v_D).
\end{gathered}
\]
</div>

<details markdown="1" class="code-toggle">
<summary>Show the variance-logit parameterization</summary>

```python
alpha = nn.Parameter(torch.zeros(D, device=device))
v = D * alpha.softmax(dim=0)  # [192]
```

</details>

Multiplication by <span class="math-inline" markdown="0">\(D\)</span> fixes the total target variance. Initializing the logits to zero recovers the isotropic target:

<div class="math-display" markdown="0">
\[
\sum_{i=1}^{D}v_i=D,\qquad
\alpha=\mathbf 0\Longrightarrow\Lambda=I_D.
\]
</div>

Only before the regularizer is each latent coordinate divided by its target standard deviation:

<div class="math-display" markdown="0">
\[
\tilde Z=Z\Lambda^{-1/2},\qquad
\tilde z_{b,t,i}=\frac{z_{b,t,i}}{\sqrt{v_i}}.
\]
</div>

<details markdown="1" class="code-toggle">
<summary>Show latent rescaling</summary>

```python
z_reg = z / v.sqrt()  # [128, 4, 192], broadcast
loss_reg = sigreg(z_reg.transpose(0, 1))
```

</details>

Encouraging the rescaled latents to resemble a standard Gaussian encourages the original latents to resemble a diagonal-covariance Gaussian. It is a distributional target, not a guarantee of exact matching.

### A complete training step: the minimal modification to LeWM

<details markdown="1" class="code-toggle">
<summary>Show the reconstructed training step</summary>

```python
import math
import torch
from torch import nn
from torch.nn import functional as F
from module import SIGReg

D = 192
kappa = 2.0
lambda_reg = 0.09

# model and device come from the existing LeWM setup.
alpha = nn.Parameter(torch.zeros(D, device=device))
sigreg = SIGReg(knots=17, num_proj=1024).to(device)

optimizer = torch.optim.AdamW([
    {"params": model.parameters(), "weight_decay": 1e-3},
    {"params": [alpha], "weight_decay": 0.0}
], lr=5e-5)

def training_step(batch):
    batch["action"] = torch.nan_to_num(batch["action"], 0.0)
    output = model.encode(batch)
    z, a = output["emb"], output["act_emb"]

    # Prediction branch: original latent
    pred = model.predict(z[:, :3], a[:, :3])
    loss_pred = F.mse_loss(pred, z[:, 1:])

    # Regularization branch: learnable target
    v = D * alpha.softmax(dim=0)
    z_reg = z * v.rsqrt()
    loss_reg = sigreg(z_reg.transpose(0, 1))

    # Joint optimization
    loss = loss_pred + lambda_reg * loss_reg
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # Project the logits back into the allowed range.
    bound = 0.5 * math.log(kappa)
    with torch.no_grad():
        alpha.clamp_(-bound, bound)

    return loss
```

</details>

<div class="math-display" markdown="0">
\[
\mathcal L=\mathcal L_{\mathrm{pred}}+
\lambda\mathcal L_{\mathrm{SIGReg}}(Z\Lambda^{-1/2}).
\]
</div>

Clipping the logits guarantees the allowed variance ratio:

<div class="math-display" markdown="0">
\[
\begin{gathered}
-\frac{\log\kappa}{2}\leq\alpha_i\leq\frac{\log\kappa}{2}\\
\Longrightarrow
\frac{\max_i v_i}{\min_i v_i}\leq\kappa.
\end{gathered}
\]
</div>

**Implementation caveat.** This is a reconstruction combining [LeWM train.py](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/train.py), its [SIGReg implementation](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/module.py), and the coordinate transform in [AnisoWM Appendix F.1, Algorithm 1](https://arxiv.org/html/2609.37441v1#A6.SS1). LeWM uses a (T, B, D) input and computes the empirical characteristic function over the batch at each time index. The paper's pseudocode uses (N, D), so flattening time and batch cannot be assumed equivalent. DDP, the learning-rate schedule, and the paper's quadrature-scale convention are omitted here. This is teaching code, not an independent reproduction.

### Planning: candidate actions are scored in the original latent space

The learned target variance is not used at planning time. Each candidate action sequence is rolled out, and the squared Euclidean distance between its predicted terminal embedding and the goal embedding is evaluated:

<details markdown="1" class="code-toggle">
<summary>Show candidate planning cost</summary>

```python
# predicted: [B, num_candidates, horizon, D]
# goal_z:    [B, D]

terminal = predicted[:, :, -1, :]
cost = (terminal - goal_z[:, None, :]).square().sum(-1)
best_candidate = cost.argmin(dim=1)
```

</details>

<div class="math-display" markdown="0">
\[
\begin{gathered}
U^*=\arg\min_U\left\|\hat z_H(U)-z_g\right\|_2^2,\\
z_g=f_\theta(o_g).
\end{gathered}
\]
</div>

The code scores a batch of candidates. In the actual CEM optimizer, these scores determine the elite set used to repeatedly update the sampling distribution. The rollout and criterion are available in the released [jepa.py](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/jepa.py).

> **The research question:** The variance logits receive their direct gradient only through the regularization loss; the prediction loss influences the allocation indirectly through the encoder. No objective directly supervises physical task distance. The resulting geometry therefore need not match the task metric. This distinction is central to interpreting the paper's theory and ranking diagnostic.

## 1. What does the planner measure?

[LeWorldModel](https://arxiv.org/abs/2603.19312) encodes the current image and the goal image into vectors. Its action-conditioned predictor rolls out each candidate action sequence in that vector space. It chooses a sequence with a small predicted terminal distance to the goal:

<div class="math-display" markdown="0">
\[
J_z(U) = \left\|\hat z_H(U)-z_g\right\|_2^2,
\qquad z_g=f_\theta(o_g).
\]
</div>

This distance is Euclidean **in the representation**, not necessarily in the state. With a linear encoder <span class="math-inline" markdown="0">\(z=Ax\)</span> and exact terminal prediction, the same score is <span class="math-inline" markdown="0">\(e^\top A^\top A e\)</span> for physical terminal error <span class="math-inline" markdown="0">\(e=x_H-x_g\)</span>. The encoder sets the metric even when the predictor makes no mistake.

## 2. How does LeWorldModel compute its loss?

The training loss has two parts. First, the predictor takes the current representation and the action and predicts the next representation. Its prediction loss is the mean squared error against the encoded next image. Second, the regularizer checks that the representations across the batch have not collapsed to the same point.

**SIGReg checks many one-dimensional views of the batch.** Pick a random unit vector <span class="math-inline" markdown="0">\(u\)</span> and project every latent <span class="math-inline" markdown="0">\(z_n\)</span> onto it: <span class="math-inline" markdown="0">\(s_n=u^\top z_n\)</span>. For an isotropic target <span class="math-inline" markdown="0">\(\mathcal N(0,I)\)</span>, any unit direction has the same target distribution <span class="math-inline" markdown="0">\(\mathcal N(0,1)\)</span>. A collapsed batch yields nearly identical projections, rather than the expected spread.

<figure id="figure-2">
  <img src="{{ '/assets/images/research-notes/anisowm-loss.svg' | relative_url }}" alt="A batch of latent points is projected onto a unit direction. LeWM uses a standard Gaussian reference. AnisoWM assigns different target variances to different directions in raw coordinates and applies the same standard Gaussian test after rescaling. The test integrates the weighted squared characteristic-function gap, averages over directions, and adds to prediction MSE.">
  <figcaption><small><strong>Figure 2.</strong> How the losses differ. The gray ticks show projected samples. The curves show the two Gaussian targets for one direction, not the quantities subtracted in the loss.</small></figcaption>
</figure>

Rather than fit a histogram or compare sample variances, [LeWorldModel’s SIGReg](https://arxiv.org/html/2603.19312#A1) compares characteristic functions. At a frequency <span class="math-inline" markdown="0">\(t\)</span>, each projected sample contributes a point on the complex unit circle, <span class="math-inline" markdown="0">\(e^{its_n}\)</span>. Average those points and compare the result with the standard Gaussian’s value <span class="math-inline" markdown="0">\(e^{-t^2/2}\)</span>:

<div class="math-display" markdown="0">
\[
\begin{gathered}
\widehat\phi_u(t)=\frac{1}{N}\sum_{n=1}^N e^{its_n},\\
\operatorname{EP}(u)=N\int_{-\infty}^{\infty}
\left|\widehat\phi_u(t)-e^{-t^2/2}\right|^2 w(t)\,dt.
\end{gathered}
\]
</div>

The [released LeWM implementation](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/module.py) uses a Gaussian window, trapezoidal quadrature, and the batch-size factor shown here. The paper’s Appendix A writes the integral without that fixed-batch scale. The result is averaged across the directions. Matching the variance alone does not make this gap small: for example, a two-point distribution concentrated at <span class="math-inline" markdown="0">\(-1\)</span> and <span class="math-inline" markdown="0">\(+1\)</span> has variance one but characteristic function <span class="math-inline" markdown="0">\(\cos t\)</span>, not <span class="math-inline" markdown="0">\(e^{-t^2/2}\)</span>.

### 2.1 One batch, worked out by hand

Think of the batch as a spreadsheet. Each row belongs to one observation. Each column is one number produced by the encoder. A direction vector gives one weight per column. To project a row, multiply its two entries by those weights and add. The first row below gives <span class="math-inline" markdown="0">\(1/\sqrt2+1/\sqrt2=\sqrt2\)</span>. The second row sums to zero.

<figure id="figure-3">
  <img src="{{ '/assets/images/research-notes/anisowm-worked.svg' | relative_url }}" alt="Worked toy calculations with four latent row vectors, one 45-degree projection, a diagonal Gaussian target, and one characteristic-function frequency.">
  <figcaption><small><strong>Figure 3.</strong> A toy batch worked out by hand. These are not measured model features or losses.</small></figcaption>
</figure>

The matrix formulation makes the shapes explicit:

<div class="math-display" markdown="0">
\[
\begin{gathered}
Z=\begin{bmatrix}1&amp;1\\1&amp;-1\\-1&amp;1\\-1&amp;-1\end{bmatrix}
\in\mathbb R^{4\times2},\\
u=\frac1{\sqrt2}\begin{bmatrix}1\\1\end{bmatrix}
\in\mathbb R^{2\times1}.
\end{gathered}
\]
</div>

<div class="math-display" markdown="0">
\[
p=Zu=\begin{bmatrix}\sqrt2\\0\\0\\-\sqrt2\end{bmatrix}
\in\mathbb R^{4\times1}.
\]
</div>

The illustrative anisotropic target is

<div class="math-display" markdown="0">
\[
\Lambda=\begin{bmatrix}1.5&amp;0\\0&amp;0.5\end{bmatrix}.
\]
</div>

The diagonal target says how much spread to expect in each column. In the horizontal direction the target variance is 1.5, so dividing the projected values by <span class="math-inline" markdown="0">\(\sqrt{1.5}\)</span> makes the target variance one. At 45° the two columns contribute equally. The target variance is <span class="math-inline" markdown="0">\((1.5+0.5)/2=1\)</span>, so that raw projection already has unit target variance. Neither statement says the four observed samples are Gaussian.

**The implementation rescales before projecting.** It divides the first column by <span class="math-inline" markdown="0">\(\sqrt{1.5}\)</span> and the second by <span class="math-inline" markdown="0">\(\sqrt{0.5}\)</span>. The first row becomes <span class="math-inline" markdown="0">\((\sqrt{2/3},\sqrt2)\)</span>. Its new 45° projection is <span class="math-inline" markdown="0">\(1+1/\sqrt3\approx1.58\)</span>. This is not the same as taking the old 45° projection and dividing it by one. The raw directional variance is a way to understand the target; the implementation tests many directions in the rescaled coordinates.

For the LeWM projection in the figure, choose just one frequency <span class="math-inline" markdown="0">\(t=\pi/(2\sqrt2)\)</span>. The projected samples rotate around the unit circle to <span class="math-inline" markdown="0">\(i\)</span>, <span class="math-inline" markdown="0">\(1\)</span>, <span class="math-inline" markdown="0">\(1\)</span>, and <span class="math-inline" markdown="0">\(-i\)</span>. The real parts average to 0.5 and the imaginary parts cancel. The standard normal gives about 0.540 at this frequency. The loss squares this gap and combines it with gaps at the other frequencies. It then averages over directions and adds the result, multiplied by <span class="math-inline" markdown="0">\(\lambda\)</span>, to the prediction loss:

<div class="math-display" markdown="0">
\[
\begin{gathered}
\widehat\phi(t)=0.5+0i,\\
\phi_{\mathrm{target}}(t)=e^{-t^2/2}\approx0.540.
\end{gathered}
\]
</div>

## 3. How can correct prediction still give the wrong ranking?

LeWorldModel uses SIGReg to encourage a noncollapsed representation that resembles an isotropic Gaussian. Suppose the training states have covariance <span class="math-inline" markdown="0">\(\Sigma\)</span> and an invertible linear encoder exactly whitens them. Then <span class="math-inline" markdown="0">\(A\Sigma A^\top=I\)</span>, so

<div class="math-display" markdown="0">
\[
A^\top A = \Sigma^{-1},
\qquad
J_z(U) = e^\top\Sigma^{-1}e.
\]
</div>

A direction with little variation in the training data then costs more per unit of error. For example, if <span class="math-inline" markdown="0">\(\Sigma=\operatorname{diag}(4,1)\)</span>, a horizontal error is weighted one fourth as much as an equal vertical error. When the goal is not reachable exactly, this can reverse the ranking of two feasible endpoints.

<figure id="figure-4">
  <img src="{{ '/assets/images/research-notes/anisowm-ranking.svg' | relative_url }}" alt="Two candidate errors are shown relative to the same goal: A equals 1.1 horizontally, B equals 0.8 vertically. Physical cost prefers B (0.64 against 1.21); inverse-covariance latent cost prefers A (0.3025 against 0.64).">
  <figcaption><small><strong>Figure 4.</strong> A two-dimensional illustration. The predicted endpoints are the same. The physical squared costs for A=(1.1,0) and B=(0,0.8) are 1.21 and 0.64, whereas their inverse-covariance latent costs are 0.3025 and 0.64. The circle and ellipse are equal-cost contours; their relationships to the candidate points are intentional.</small></figcaption>
</figure>

The paper goes beyond the whitening identity. In a linear Gaussian setting with small process noise, it analyzes global minima of the **joint** prediction and regularization objective. In the limit the isotropic target selects <span class="math-inline" markdown="0">\(A^\top A \to q\Sigma^{-1}\)</span> for a positive constant <span class="math-inline" markdown="0">\(q\)</span>. The constant does not affect ordering. The authors construct cases with positive planning regret even when conditional-mean prediction is exact. That is an existence result under specific assumptions. It is not a claim that SIGReg always hurts planning.

## 4. What does AnisoWM change?

AnisoWM keeps the predictor architecture, prediction loss, and Euclidean planner. It changes the regularizer. Instead of matching the features to <span class="math-inline" markdown="0">\(\mathcal N(0,I)\)</span>, it learns a diagonal target <span class="math-inline" markdown="0">\(\mathcal N(0,\Lambda)\)</span> with a fixed total variance and a bounded ratio between the largest and smallest coordinate variances:

<div class="math-display" markdown="0">
\[
\begin{gathered}
\Lambda=\operatorname{diag}(v_1,\ldots,v_D),\\
\sum_{i=1}^{D}v_i=D,\qquad v_i&gt;0,\\
\frac{\max_i v_i}{\min_i v_i}\le\kappa.
\end{gathered}
\]
</div>

In the original latent coordinates, a unit direction <span class="math-inline" markdown="0">\(u\)</span> now has target variance <span class="math-inline" markdown="0">\(u^\top\Lambda u\)</span>. The implementation does not directly swap out the characteristic function on each raw projection. It rescales the batch of latent features <span class="math-inline" markdown="0">\(Z\)</span> by <span class="math-inline" markdown="0">\(\Lambda^{-1/2}\)</span> and then runs the same standard-normal test:

<div class="math-display" markdown="0">
\[
\mathcal L = \mathcal L_{\mathrm{pred}} +
\lambda \, \widehat{\mathcal R}_{\mathrm{SIGReg}}\!\left(\Lambda^{-1/2}Z\right).
\]
</div>

For column vectors this is written as <span class="math-inline" markdown="0">\(\Lambda^{-1/2}z\)</span>. In an N-by-D row-vector batch, the actual transformation is <span class="math-inline" markdown="0">\(Z\Lambda^{-1/2}\)</span>, which divides each column by its target standard deviation.

Only this branch sees the scaled features. Prediction and planning still use the original <span class="math-inline" markdown="0">\(z\)</span>. The target is initialized at <span class="math-inline" markdown="0">\(I\)</span> and updated through the regularizer. Once training is done, <span class="math-inline" markdown="0">\(\Lambda\)</span> is discarded. The authors give an equivalent bounded-logit parameterization in [Section 4.2](https://arxiv.org/html/2609.37441v1#S4.SS2).



### 4.1 Implementation: what changes, and what is not publicly available

The [authors' public project repository](https://github.com/rkdrn79/AnisoWM-page/tree/7a6ee417f1f11e05c88e21262e353377739a6b54) contains the project page and visual materials, not the training implementation. I could not verify a complete released AnisoWM training repository. Therefore the following walkthrough is **adapted pseudocode from [Appendix F.1, Algorithm 1](https://arxiv.org/html/2609.37441v1#A6.SS1)**, combined with the verified [official LeWM SIGReg implementation](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/module.py#L10-L36), not an excerpt from an executed AnisoWM training script.

The paper parameterizes the diagonal via learnable logits initialized to zero. Applying a softmax times <span class="math-inline" markdown="0">\(D\)</span> keeps the total variance at <span class="math-inline" markdown="0">\(D\)</span>. The authors specify clipping the logits after every optimizer update, so their largest possible difference is <span class="math-inline" markdown="0">\(\log\kappa\)</span>. Exponentiating this difference bounds the largest-to-smallest variance ratio by <span class="math-inline" markdown="0">\(\kappa\)</span>.

<details markdown="1" class="code-toggle">
<summary>Show the compact implementation pseudocode</summary>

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

</details>

The point is **where the transformed tensor goes**. The prediction loss and terminal planning cost operate on unstandardized embeddings. Only the regularizer uses standardized coordinates. The optimizer applies the same learning-rate schedule to the logits, but no weight decay. Setting <span class="math-inline" markdown="0">\(\kappa=1\)</span> projects all logits to zero, recovering the isotropic target.

For distributed training the published algorithm also synchronizes the sketch directions by seeding them with the global step, averages the empirical characteristic function across equal-sized workers, and uses the global batch size. This differs from the inspected LeWM source, which is explicitly single-GPU. A detail to check when reproducing the regularizer: the released LeWM code doubles interior quadrature weights on the positive half-grid for symmetry, while Algorithm 1 as written integrates the nonnegative grid with `trapz`. The printed pseudocode alone does not establish whether the original experiment used that same multiplicative convention. I would keep an explicit record of it rather than assume identical effective regularization weights.

### 4.2 What determines the learned weighting?

<details>
<summary>Small-noise analysis</summary>
<p>In the paper’s small-noise analysis, the induced metric approaches <span class="math-inline" markdown="0">\(q\Sigma^{-1/2}L\Sigma^{-1/2}\)</span>, where <span class="math-inline" markdown="0">\(L\)</span> is the learned target expressed in state-whitened coordinates. It minimizes <span class="math-inline" markdown="0">\(\operatorname{tr}(LR)\)</span> over the allowed target family, with <span class="math-inline" markdown="0">\(R=\Sigma^{-1/2}W\Sigma^{-1/2}\)</span> and <span class="math-inline" markdown="0">\(W\)</span> the process-noise covariance shape. This can favor predictable directions. It does not guarantee a match to the task metric: the right allocation must be both feasible and selected by prediction. See <a href="https://arxiv.org/html/2609.37441v1#S4.SS3">Proposition 2 and Equation 14</a>.</p>
</details>

## 5. Does the new geometry help in practice?

The authors report higher planning success on all four visual-control tasks at <span class="math-inline" markdown="0">\(\kappa=2\)</span>. The difference against the published LeWorldModel reference is 6 points on TwoRoom, 3 on Reacher, 1 on PushT, and 5 on Cube. The comparison uses the published LeWorldModel reference, not the independently reproduced baseline also discussed in the [OpenReview submission](https://openreview.net/forum?id=SDTfkFAJrF).

<figure id="figure-5">
  <img src="{{ '/assets/images/research-notes/anisowm-success.svg' | relative_url }}" alt="Reported planning success in percent for published LeWorldModel then AnisoWM: TwoRoom 87 and 93, Reacher 86 and 89, PushT 96 and 97, Cube 74 and 79.">
  <figcaption><small><strong>Figure 5.</strong> Planning success reported in <a href="https://arxiv.org/html/2609.37441v1#S5.F2">Figure 2 of arXiv v1</a>. Values are from the paper, not a new run.</small></figcaption>
</figure>

| Environment | LeWorldModel | AnisoWM | Difference |
| :--- | ---: | ---: | ---: |
| TwoRoom | 87% | 93% | +6 pp |
| Reacher | 86% | 89% | +3 pp |
| PushT | 96% | 97% | +1 pp |
| Cube | 74% | 79% | +5 pp |

### 5.1 How the reported evaluation is controlled

Appendix F.1 specifies 15 training epochs and three seeds (3072, 1234, 42). The model and regularizer use 192 latent dimensions, batch size 128, AdamW with peak learning rate <span class="math-inline" markdown="0">\(5\times10^{-5}\)</span> and weight decay <span class="math-inline" markdown="0">\(10^{-3}\)</span> for model parameters, 1,024 sketches and 17 quadrature knots. The usual bound is <span class="math-inline" markdown="0">\(\kappa=2\)</span>. CEM evaluates 300 sampled sequences with 30 elites for 30 iterations, then assesses 50 recorded start–goal pairs per environment and seed, with goals 25 environment steps ahead and a 50-step budget. The reported AnisoWM success rates aggregate those three seed runs; they are not a fresh evaluation from this note.

### 5.2 The ranking diagnostic

The ordering experiment in [Appendix F.2](https://arxiv.org/html/2609.37441v1#A6.SS2) is separate from that planning-success experiment. Both checkpoints score the same recorded candidate sequences, after excluding sequences generated by either checkpoint. Cases with fewer than eight eligible candidates or identical realized outcomes are removed. Pairwise cost ties count as one half; case-level accuracies are averaged equally. This detail matters because it avoids favoring a checkpoint that generated easier candidates, and it defines a different quantity from success rate.

The more informative diagnostic for me is [Table 1](https://arxiv.org/html/2609.37441v1#S5.T1). Both models score the **same recorded action sequences**. The authors ask whether a lower latent cost is assigned to the sequence that actually reached the better outcome. They score realized images with <span class="math-inline" markdown="0">\(J_{\mathrm{enc}}\)</span> to isolate the encoder, and predicted terminal latents with <span class="math-inline" markdown="0">\(J_{\mathrm{pred}}\)</span> to include rollout error. For Reacher, the realized-image agreement rises from 0.790 to 0.893 in the arXiv comparison. For PushT, it changes from 0.647 to 0.641. This is why I would not read the table as evidence that the encoder improves the ordering on every task.

The simulator image crops in Figures 1 and 5 come from [Kang et al., arXiv v1, Appendix F](https://arxiv.org/html/2609.37441v1#A6) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). They illustrate the published tasks and are not new rollouts.

The authors’ [project page](https://rkdrn79.github.io/AnisoWM-page/) shows side-by-side rollouts. These are illustrations. The quantitative comparisons are the better reference for evaluating the method. Larger <span class="math-inline" markdown="0">\(\kappa\)</span> was not consistently better, and the headline result does not isolate learned allocation from all fixed anisotropic alternatives.

## 6. What to check when changing the representation

I would measure prediction error and planning agreement separately. A representation that is easier to predict can still be a poor measure of task progress. I would first compare realized-endpoint rankings on the same actions, then ask whether the planner’s predicted rankings and actual success improve too.
 
**Takeaway:** AnisoWM is not simply about predicting the future more accurately. It changes the shape of the latent distribution encouraged during training, so that the same Euclidean planner can rank candidate actions more appropriately.

[Paper and appendices](https://arxiv.org/html/2609.37441v1) · [Project page](https://rkdrn79.github.io/AnisoWM-page/) · [ICLR 2027 submission](https://openreview.net/forum?id=SDTfkFAJrF)
