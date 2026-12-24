---
layout: research-notes
title: "How Does LeWorldModel Learn to Plan from Images?"
subtitle: "From a batch of video frames to a plan in latent space"
note_authors:
  - name: "Jeonghyeon Kim"
    url: "https://ma-kjh.github.io/"
date: 2026-12-23
kind: "Paper Review"
topic: "World Model"
math: true
summary: "An implementation-level walkthrough of LeWorldModel, from the next-latent training loss to goal-conditioned planning."
tags: ["World Models", "JEPA", "Planning"]
permalink: /notes/world-models/leworldmodel/
---

Imagine controlling a robot that has to push a T-shaped block into place. You have a camera view of where the block is now and a picture of where you want it to be. Instead of drawing every possible future image, LeWorldModel predicts how a short vector representing the scene will change under each candidate action.

[LeWorldModel](https://arxiv.org/abs/2603.19312) (LeWM), by Lucas Maes, Quentin Le Lidec, Damien Scieur, Yann LeCun, and Randall Balestriero, learns these vectors and the dynamics together. It trains from recorded images and actions. It does not need a reward signal, a pretrained vision encoder, or a pixel reconstruction loss. At test time it uses a goal image and searches for actions that make the predicted vector close to the goal vector.

<figure id="figure-1">
<img src="/assets/images/research-notes/lewm-overview.svg" alt="Authentic earlier and later Push-T observations illustrate the image inputs. The LeWM schematic shows next-embedding prediction plus SIGReg and goal-image planning through latent candidate rollouts.">
<figcaption><small><strong>Figure 1.</strong> LeWM learns to predict in a latent space. Planning then searches that space for a route to the goal. The two example images are frames 0 and 8 of the authors' <a href="https://le-wm.github.io/static/videos/planning/pusht/pusht_2_half.gif">published Push-T success demo #2</a> (left-hand observations, cropped from the paired video), not samples identified from the training set. The training and latent-rollout diagrams are schematic.</small></figcaption>
</figure>

## What actually goes into the model?

The [released model configuration](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/config/train/model/lewm.yaml) starts with a randomly initialized ViT-Tiny. It splits each 224 × 224 RGB frame into 14 × 14-pixel patches (a 16 × 16 grid). The vision transformer’s summary token goes through a projection MLP to produce a 192-dimensional vector. The same encoder processes every frame.

One training batch can contain 128 clips with four frames per clip. Call the batch size $$B$$, the number of frames $$T$$, and the embedding width $$D$$. The encoded tensor has shape $$[B,T,D]=[128,4,192]$$. Think of it as 128 short movies, with four rows of 192 numbers per movie. The data also carry action blocks: the paper groups five environment actions between subsampled observations.

The released predictor is an action-conditioned causal transformer with six blocks in its default configuration. It embeds the action block and uses it to condition the predictor at the corresponding time. A second MLP maps the transformer output back into the encoder’s embedding space. Causal masking lets it use the current and earlier inputs but not a future frame. In the four-frame, three-context example, it receives the first three embeddings and predicts their respective next embeddings.

<figure id="figure-2">
<img src="/assets/images/research-notes/lewm-training.svg?v=5353ced" alt="The shared encoder maps four frames to z0 through z3. The released three-context example predicts z1, z2, and z3 from causal action-conditioned inputs. The prediction loss aligns the shifted targets, while SIGReg regularizes batches at each time.">
<figcaption><small><strong>Figure 2.</strong> One batch through the training code. The three-frame history illustrates the released default rather than a fixed choice for every environment.</small></figcaption>
</figure>

In the [training code](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/train.py), the predicted and target tensors both have shape $$[B,3,D]$$ in this example. The prediction loss averages squared differences across all clips, predicted times, and coordinates. Both branches use the same trainable encoder. There is no separate target encoder or stop-gradient.

$$
\mathcal L_{\mathrm{pred}}=\operatorname{mean}\!\left[(\widehat Z-Z_{\mathrm{next}})^2\right].
$$



### A real batch in the released training code

I inspected the [official LeWM code at commit `8edfeb3`](https://github.com/lucas-maes/le-wm/tree/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac). The following are compact, variable-renamed code walkthroughs rather than a new implementation or reproduced experiment.

The [data configuration](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/config/train/data/pusht.yaml#L1-L5) sets the number of observations to history size plus prediction count. The [trainer](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/train.py#L17-L41) multiplies the action input width by the frame skip, normalizes non-image columns and replaces missing boundary actions with zeros. The [encoder](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/jepa.py#L29-L54) flattens the clip and time axes before applying the same ViT to every frame.

```python
# Condensed tensor flow from JEPA.encode and lejepa_forward
# example: B=128, T=4, D=192
frames = pixels.reshape(B*T, 3, 224, 224)
z = projector(vit(frames).last_hidden_state[:, 0])
z = z.reshape(B, T, D)
a = action_encoder(actions.nan_to_num(0.0))

prediction = predict(z[:, :3], a[:, :3])
target = z[:, 1:]                 # [B, 3, D], same encoder
loss_pred = (prediction - target).square().mean()
loss_reg = sigreg(z.transpose(0, 1))  # [T, B, D]
loss = loss_pred + 0.09 * loss_reg
```

The actual prediction layers in [`module.py`](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/module.py#L88-L111) use adaptive layer-normalization conditioning (AdaLN-Zero): the action embedding produces scale, shift and residual gates for the attention and MLP branches. The gate-generating layer starts at zero. This is more specific than simply concatenating an action token to an image token.

The release defaults to AdamW at a peak learning rate of $$5\times10^{-5}$$, weight decay $$10^{-3}$$, BF16, gradient clipping at 1, and a 90/10 split. The YAML permits up to 100 epochs; this is a **released default**, not a claim that each reported model trained for 100 epochs. See [`config/train/lewm.yaml`](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/config/train/lewm.yaml#L10-L43).

## Why is a prediction loss not enough?

If the encoder gives every frame the same vector, the predictor can always output that vector. The prediction loss is then zero, but the model has learned nothing that distinguishes two scenes. LeWM adds Sketched Isotropic Gaussian Regularization (SIGReg) to make this solution costly.

At a fixed time, the model has one vector from each clip. It samples random unit directions and asks whether the values projected onto each direction look like a standard normal. The test spans the batch, **not the four frames within one clip**. The released implementation transposes $$[B,T,D]$$ to $$[T,B,D]$$ and averages the statistic across sampled directions and clip times. A constant embedding would give identical values instead of the expected spread.

### One projection, worked out by hand

Take four vectors with two coordinates each. This gives a $$4\times2$$ matrix. A 45° unit vector is a $$2\times1$$ column. Multiplying them gives four scalar projection values. The first row adds two positive contributions. In the second and third rows the two contributions cancel.

<figure id="figure-3">
<img src="/assets/images/research-notes/lewm-sigreg.svg?v=5353ced" alt="Four toy latent rows projected in the 45-degree direction produce square root of two, zero, zero and negative square root of two. At one frequency the complex phase samples are i, 1, 1 and negative i, yielding a mean of 0.5 plus zero i. The standard Gaussian reference is about 0.540.">
<figcaption><small><strong>Figure 3.</strong> A toy batch at one time and one frequency. These are not activations measured from a trained LeWM.</small></figcaption>
</figure>

The name *characteristic function* sounds more complicated than the operation. At a frequency $$s$$, rotate one point around the unit circle by $$s$$ times each projected value. Average the resulting points. At the frequency in Figure 3, the upward and downward imaginary parts cancel and the average lands at 0.5 on the real axis. A standard normal would give about 0.540 at that frequency.

If $$p_b$$ is the projected value from row $$b$$, the released code computes the same gap using cosines for real parts and sines for imaginary parts:

$$
\widehat\phi(s)=\frac1B\sum_{b=1}^B e^{isp_b},
\qquad
\operatorname{err}(s)=\left|\widehat\phi(s)-e^{-s^2/2}\right|^2.
$$

The [official SIGReg implementation](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/module.py) uses 1,024 random directions and 17 frequency knots from 0 to 3 by default. It applies a Gaussian window and trapezoidal weighting, using symmetry for negative frequencies. It multiplies each statistic by the batch size and averages over directions and times. This is a distribution comparison, not a penalty that only matches means and variances.

$$
\mathcal L = \mathcal L_{\mathrm{pred}}+\lambda\,\operatorname{SIGReg}(Z).
$$

The released default is $$\lambda=0.09$$. The two losses ask different questions: *Did we predict the next vector?* and *Do the vectors still carry enough variation to distinguish observations?*



<details><summary>How SIGReg reduces the axes in code</summary>
<p>From the released <a href="https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/module.py#L10-L36">SIGReg module</a>, the sketch matrix has shape $[D,1024]$ and its columns have unit norm. The phase tensor has shape $[T,B,1024,17]$. Averaging along the batch axis gives a cosine and sine value for each direction and frequency. After weighting and summing the 17 frequencies, the final mean is over time and directions. The sketch directions are newly sampled on each call. The source explicitly describes this implementation as single-GPU.</p>
<pre><code class="language-python"># Condensed code; phi and weights are prepared once
directions = torch.randn(D, 1024, device=z.device)
directions = directions / directions.norm(dim=0)
phase = (z @ directions)[..., None] * frequencies
error = (phase.cos().mean(dim=1) - phi).square()
error += phase.sin().mean(dim=1).square()
statistic = (error @ weights) * B
sigreg_loss = statistic.mean()</code></pre>
<p>Here <code>z</code> has the transposed shape $[T,B,D]$. The factors in <code>weights</code> implement a symmetric trapezoidal integral with the Gaussian window. The reduction is not over feature coordinates independently.</p>
</details>

## How does the trained model choose an action?

Encode the current observation or history and the goal image. For a proposed sequence $$U$$, the predictor imagines future embeddings one step at a time. It feeds predicted embeddings back into the context, without generating RGB pixels. The planner scores the final predicted embedding:

$$
J(U)=\left\|\widehat z_H(U)-z_g\right\|_2^2.
$$

The Cross-Entropy Method (CEM) samples action sequences, rolls them out, then refits the action distribution to the lowest-cost sequences. The paper’s Appendix D specifies 300 candidates and 30 elites per iteration, with a five-step horizon. Five model steps correspond to 25 environment steps with the reported frame skip. The paper’s setup executes the selected sequence before observing and replanning. Iteration counts and solver settings can vary by task and configuration.

<figure id="figure-4">
<img src="/assets/images/research-notes/lewm-planning.svg" alt="CEM samples multiple five-step action sequences, ranks predicted terminal latents against the encoded goal and refits the sampler. Below, actual Push-T observations at GIF frames 0, 8 and 16 show a gray T-shaped object moved by the blue agent; the separate right-hand goal image shows the target outcome.">
<figcaption><small><strong>Figure 4.</strong> The predictor scores candidate actions. CEM is the search procedure; it is not a learned policy. Below the schematic is an actual execution from the official LeWM <a href="https://le-wm.github.io/#planning">project-page demonstration</a>: left-hand frames 0, 8 and 16 of <a href="https://le-wm.github.io/static/videos/planning/pusht/pusht_2_half.gif">Push-T success #2</a>, with the right-hand goal image from frame 0. These are executed environment observations, not decoded latent predictions or a new reproduction. The authors classify the demonstration as successful; the final observation need not match the goal pixel for pixel.</small></figcaption>
</figure>



### What the evaluation code actually executes

In [`JEPA.rollout`](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/jepa.py#L61-L110), the code encodes the initial image history only once, broadcasts those embeddings to all candidate sequences, flattens the batch/candidate axes and repeatedly predicts the next embedding using the last three tokens of context. Thus 300 choices do not need 300 independent image-encoding passes. The [terminal criterion](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/jepa.py#L112-L126) computes squared error for only the last predicted state and sums the remaining non-batch/non-candidate axes, yielding one cost per candidate.

```python
# Condensed terminal readout for a candidate batch
# imagined: [B, S, T_rollout, D], goal: [B, S, D]
cost = (imagined[:, :, -1] - goal).square().sum(dim=-1)
# cost.shape == [B, S]; smaller is better
```

The [released CEM YAML](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/config/eval/solver/cem.yaml) uses 30 refinement iterations, 300 samples and 30 elites. For PushT, [the evaluation configuration](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/config/eval/pusht.yaml#L21-L32) gives 50 initial–goal pairs, 25 environment steps between recorded start and goal, and a 50-step evaluation budget. The [evaluation script](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/eval.py#L84-L150) filters out starting rows that cannot reach the specified time offset before sampling them, freezes the loaded model, and delegates planning to `stable_worldmodel`. The CEM loop itself is supplied by that external package rather than implemented in this repository.

## What did the authors actually show?

The authors report competitive goal-conditioned control with a model of about 15 million parameters. Their [Figure 6](https://arxiv.org/html/2603.19312#S4.F6) shows stronger performance than DINO-WM and PLDM on PushT and Reacher in this comparison. LeWM was not best on every environment: DINO-WM performed better on OGBench-Cube, and both baselines were ahead in TwoRoom. These are the paper’s results, not a new run.

<details><summary>See the original planning plots</summary><figure id="figure-5"><div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,240px),1fr));gap:8px">
<img src="/assets/images/research-notes/lewm-results-two-room.svg" alt="Published planning performance plot for TwoRoom.">
<img src="/assets/images/research-notes/lewm-results-reacher.svg" alt="Published planning performance plot for Reacher.">
<img src="/assets/images/research-notes/lewm-results-push-t.svg" alt="Published planning performance plot for PushT.">
<img src="/assets/images/research-notes/lewm-results-ogbench-cube.svg" alt="Published planning performance plot for OGBench-Cube.">
</div><figcaption><small><strong>Figure 5.</strong> Original planning plots from <a href="https://arxiv.org/html/2603.19312v3#S4.F6">Maes et al., Figure 6</a>, reproduced under <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. Panels are stacked on narrow screens.</small></figcaption></figure></details>

One point I would keep in mind is that prediction and planning use the same latent space for different purposes. SIGReg helps stop the encoder from mapping everything to one point. It does not explicitly train the distance between two embeddings to rank candidate outcomes the way the task would. That is the distinction AnisoWM investigates.

[Paper and appendices](https://arxiv.org/html/2603.19312) · [Official code](https://github.com/lucas-maes/le-wm)
