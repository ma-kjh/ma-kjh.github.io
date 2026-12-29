---
layout: research-notes
title: "When Instructions Retrieve Trajectories: Instruction-Action Binding and ECT"
subtitle: "Diagnosing LIBERO-PRO failures, training on counterfactual demonstrations, and results after PPO"
note_authors:
  - name: "Jeonghyeon Kim"
    url: "https://ma-kjh.github.io/"
date: 2026-12-29
kind: "Research Note"
topic: "VLA"
math: true
summary: "A paper that diagnoses why VLAs fail on LIBERO-PRO Swap and Task, and proposes ECT: training on demonstrations where the same instruction requires different actions. Includes the LIBERO-PRO results after PPO."
tags: ["VLA", "LIBERO-PRO", "ECT", "SFT", "PPO", "pi0.5"]
permalink: /notes/ect-instruction-action-binding/
---
**Source:** Chen et al., *When Instructions Retrieve Trajectories: Diagnosing and Mitigating Generalization Failures in VLA Models*, 2026. [Paper](https://arxiv.org/abs/2609.39971)

A VLA (vision-language-action) policy $$\pi_\theta(a \mid s, \ell)$$ takes an observation $$s$$ (camera images and robot state) and a language instruction $$\ell$$ as input and outputs robot actions $$a$$. The paper analyzes **how** VLAs fine-tuned on LIBERO fail on LIBERO-PRO, and proposes **ECT** (Equivariant Counterfactual Training), which changes the training data and the batch construction to reduce these failures.

The numbers in this note are copied from the tables in the paper's TeX source. I did not reproduce them. Interpretations that are mine and not the authors' are marked "my reading".

## Summary {#summary}

| Question | The paper's answer |
| --- | --- |
| What fails? | Swap (exchanged positions) and Task (changed goal), where the required action changes. For the official $$\pi_{0.5}$$, both are more than 42 points below the original tasks in all four suites |
| How does it fail? | Not by collapsing. Of 381 rollouts, 69% execute a behavior seen in training, and only 4% fail without a coherent trajectory |
| Why? | In the training data the instruction alone nearly determines the action, so a solution that ignores the scene can also reach a low loss |
| What is the fix? | Add demonstrations where the same instruction requires a different action (ECT data), and train each pair in the same batch (ECT loss) |
| Does it work? | Mean LIBERO-PRO Swap 36% → 59%, mean Task 21% → 28% ($$\pi_{0.5}$$, Frozen LM) |
| Does PPO solve it? | After 40 epochs of PPO on LIBERO, Swap and Task of the standard SFT model changed by less than 4 points |

## Evaluation setup {#evaluation-setup}

### The four LIBERO-PRO variants {#four-cells}

**Source:** Zhou et al., *LIBERO-PRO*, 2025. [Paper](https://arxiv.org/abs/2510.03827) · [Code](https://github.com/Zxy-MLlab/LIBERO-PRO). The file structure is described in the [LIBERO benchmark note](/notes/libero-benchmarks/).

The paper groups the variants by whether the action required for success changes.

| Name in the paper | What changes | Required action | Group |
| --- | --- | --- | --- |
| ID | Nothing (original LIBERO) | Same | Reference |
| Sem. (Semantic) | The instruction is paraphrased | Same | Nuisance |
| Obj. (Object) | The appearance of objects | Mostly the same | Nuisance |
| **Swap** (Position) | Positions of objects or destinations are exchanged | **Changes** | Counterfactual |
| **Task** | The instruction and the goal | **Changes** | Counterfactual |

- **Suite names and variant names are different things.** The Object suite is a set of tasks; the Obj. variant changes the appearance of objects. In this note, "Object-Swap" means the Swap variant of the Object suite.
- The fifth variant, Environment, has no numbers in the paper because its assets are missing from the public release.
- Each cell has 500 episodes, 10 tasks × 50 trials. Success is the simulator's condition at the end of the episode.

### The instruction delivery problem {#instruction-delivery}

LIBERO-PRO writes the changed instruction into the `:language` block of the BDDL file, but the released evaluation code reads the instruction from the **file name**. The policy then receives the original instruction while the simulator grades the changed goal. The authors follow the fix from an [issue](https://github.com/Zxy-MLlab/LIBERO-PRO/issues/14) in the official repository and read the Sem. and Task instructions from `:language`. Goals and success conditions are unchanged.

They check the fix with a scripted oracle that reads the target object from the delivered instruction and moves it using the true coordinates. On Object-Task the oracle succeeds in 90/100 episodes, while the official $$\pi_{0.5}$$ reaches 11.0% on the same cell. The tasks are executable and the instruction arrives.

### Models compared {#models}

| Name | Trained parts | Trained parameters | Role |
| --- | --- | ---: | --- |
| Official $$\pi_{0.5}$$ (`pi05_libero`) | All (Full FT) | 3,353.4M | Diagnosis, reference |
| **Standard** | Vision encoder + action expert (Frozen LM) | 844.9M | Control of the matched comparison. Original demonstrations only |
| **ECT data** | Same as Standard | 844.9M | Adds counterfactual demonstrations, sampled independently |
| **ECT data + ECT loss** | Same as Standard | 844.9M | Trains counterfactual demonstrations in pairs (full method) |
| GR00T-N1.7 | Projector + action head (ECT models) | – | Tests a different architecture |

Frozen LM keeps the PaliGemma language model (2,508.5M) fixed. The three Frozen-LM models match in steps (30k) and examples per update (64), and their results are means over three seeds (0, 1, 42). The official checkpoints were trained under different conditions and are not matched controls.

## Diagnosis: what fails, and how {#diagnosis}

### Success rates {#success-rates}

<figure style="margin: 24px 0;" id="figure-1">
  <img src="{{ '/assets/images/research-notes/ect-official.webp' | relative_url }}" alt="LIBERO-PRO success rates of the official pi0.5 and GR00T-N1.7 by suite and variant">
  <figcaption><small><strong>Figure 1.</strong> Success rates (%) of the official checkpoints. Rows are suites, columns are variants. 500 episodes per cell. Redrawn from Table 7 of the paper.</small></figcaption>
</figure>

For both models and in every suite, each nuisance cell is higher than each counterfactual cell. Swap and Task are at least 42 points below ID. GR00T-N1.7 is close to 0% on Swap. A single average over the variants hides this difference.

### What the robot does when it fails {#what-the-robot-does}

A success rate only says that the policy failed. The authors changed instructions or scenes by fixed rules, and a person compared each of 381 rollouts with the original behavior, the requested behavior, and the behaviors of other training tasks.

| Label | Meaning | Official $$\pi_{0.5}$$ |
| --- | --- | ---: |
| Source retrieval | Executes the original task's behavior | 200 (52%) |
| Other-task retrieval | Executes **another** task seen in training | 59 (15%) |
| Hybrid | Joins pieces of familiar trajectories | 5 (1%) |
| Correct / near-correct | Follows the changed requirement, exactly or nearly | 101 (27%) |
| Collapse | No coherent trajectory | 16 (4%) |

The first three together are called **retrieval-like**, 69.3%. A second annotator labeled 117 rollouts independently, and agreement on the retrieval-like distinction is Cohen's $$\kappa = 0.78$$. Without the two rules where a familiar behavior can still be correct (a 10 cm shift and a reworded location), the share rises to 87% of 291.

The failures look different from rule to rule.

| Suite | Rule | Result |
| --- | --- | --- |
| Goal | Change the verb | 27 of 33 execute the original task |
| Goal | Change several fields together | 21 of 30 execute **another training task** |
| Spatial | Change the destination | All 30 go to the original destination |
| Object | Exchange the target with another object | 25 of 30 go to the original place |
| Object | Shift the target by 10 cm | 25 of 30 follow the object |
| Object | Exchange and shift by 10 cm | All 9 follow **the other object standing at the original place** |

The last two rows matter. The policy does not replay fixed coordinates: when an object moves a little, it follows visually. But it chooses the wrong thing to follow.

### Instruction-action binding {#instruction-action-binding}

The authors call this failure **instruction-action binding**.

- The instruction acts as a key that selects a family of familiar trajectories.
- Vision adjusts the details while the selected trajectory is executed.
- The policy does not use the instruction and the scene **together** to choose the required action.

This differs from "the policy ignores language". If it ignored language, a changed instruction would leave the original behavior in place, but on Goal many rollouts switch to another training task.

<figure style="margin: 24px 0;" id="figure-2">
  <img src="{{ '/assets/images/research-notes/ect-binding.webp' | relative_url }}" alt="Actions chosen by a grounded policy and a lookup policy in training, Swap, and Task">
  <figcaption><small><strong>Figure 2.</strong> An example that explains the two policies (not a real task). In the training scene both act the same, so the demonstrations cannot tell them apart. On Task, the lookup policy can keep the original task or switch to another training task; the figure shows the first case.</small></figcaption>
</figure>

## Why it happens: conditional action support {#why-it-happens}

### Two kinds of policy {#two-policies}

Let $$T$$ be the task. In the LIBERO training data the instruction nearly identifies the task, and outside Goal the scene does too.

$$
H(T \mid \ell) \approx 0, \qquad H(T \mid s) \approx 0.
$$

$$H(T \mid x)$$ is the uncertainty about the task that remains after seeing a cue $$x$$ (conditional entropy). The paper compares two extremes.

$$
\pi_{\text{ground}}(a \mid s, \ell) = \pi\big(a \mid g(s, r(\ell))\big), \qquad
\pi_{\text{lookup}}(a \mid s, \ell) = \pi\big(a \mid k(\ell)\big),
$$

$$
k(\ell) = \arg\min_j\, d_\ell\big(f_\ell(\ell), f_\ell(\ell_j)\big).
$$

- $$r(\ell)$$: what the instruction refers to. $$g(s, r(\ell))$$ is that referent found in the current scene
- $$f_\ell$$, $$d_\ell$$: a representation of instructions and a distance between representations
- $$k(\ell)$$: the index of the nearest training instruction. The scene $$s$$ does not enter

Two indicators describe a perturbation. $$\Delta_k$$ says whether the selected key changes, and $$\Delta_a$$ whether the required action changes.

$$
\Delta_k = \mathbf{1}\big[k(\ell') \neq k(\ell)\big], \qquad
\Delta_a = \mathbf{1}\big[a^*(s', \ell') \neq a^*(s, \ell)\big].
$$

| Variant | $$\Delta_k$$ | $$\Delta_a$$ | Result for a lookup policy |
| --- | :---: | :---: | --- |
| Sem., Obj. | 0 | 0 | The familiar action is still correct |
| Swap | 0 | 1 | Same key, old action. Fails |
| Task | 0 or 1 | 1 | Keeps the original task or switches to another. Fails |

### Why the flow matching loss cannot tell them apart {#flow-matching}

$$\pi_{0.5}$$ and GR00T-N1.7 are trained with flow matching. From $$a_t = (1-t)a_0 + ta$$, a mix of noise $$a_0$$ and the expert action $$a$$, the model predicts the velocity $$a - a_0$$.

$$
\mathcal{L}_{\text{FM}}(\theta) = \mathbb{E}_{(s,\ell,a),\,t,\,a_0}\Big[\big\| v_\theta(a_t, t \mid s, \ell) - (a - a_0) \big\|_2^2\Big].
$$

The minimizer of the squared error is a conditional expectation. If the key $$k(\ell)$$ nearly determines the expert trajectory, replacing the condition $$(s, \ell)$$ with $$k(\ell)$$ barely changes the target.

$$
v^*(a_t, t \mid s, \ell) = \mathbb{E}\big[a - a_0 \mid a_t, t, s, \ell\big] \approx \mathbb{E}\big[a - a_0 \mid a_t, t, k(\ell)\big].
$$

A policy that does not use the scene to choose its action can therefore also reach a low loss. More demonstrations of the same kind do not change this. What is missing is not sample count but **conditional action support**: the range of actions that appear under one instruction and depend on the scene.

The derivation holds only when $$k(\ell)$$ nearly determines the action. It shows that a solution ignoring the scene is **possible**, not that training must reach it (my reading).

## Evidence from internal states {#internal-evidence}

Readouts and interventions test whether the wrong choice is visible inside the model. For $$\pi_{0.5}$$ the object of study is the **prefix KV**, the keys and values of the image and instruction tokens that the action expert attends to.

**Readout.** The authors take 45 Goal rollouts that executed another training task. With the scene fixed, they compute the prefix KV for ten candidate instructions and rank them by cosine distance to the perturbed input. The executed task ranks first in 34/45 cases and in the top three in 43/45. A TF-IDF comparison of the instruction words alone ranks it first in 22/45.

**Intervention.** They use all 50 task pairs of the Object suite whose target object is present in the source scene. The scene and instruction stay fixed, and at every inference the internal state is replaced by that of another task.

| Model | Replaced state | Arm ends nearer the other task's object | Control without replacement | Original task completed |
| --- | --- | ---: | ---: | ---: |
| $$\pi_{0.5}$$ | Prefix KV | 109/200 | 0/200 | 200/200 → 0/200 |
| GR00T-N1.7 | Backbone features | 121/200 | 0/200 | 200/200 → 0/200 |

Replacing the internal state redirects the arm. The injected task itself is completed in 0/200 rollouts for both models, because the injected state is fixed at the first observation and does not follow the live scene. The experiment shows a **change of direction**, not task completion.

## Method: ECT {#method}

<figure style="margin: 24px 0;" id="figure-3">
  <img src="{{ '/assets/images/research-notes/ect-method.webp' | relative_url }}" alt="ECT data builds a mirrored scene for the same instruction, and the ECT loss trains both demonstrations in the same update">
  <figcaption><small><strong>Figure 3.</strong> The two parts of ECT. Left: building the data. Right: training.</small></figcaption>
</figure>

### ECT data {#ect-data}

The unit of ECT is a pair of demonstrations that share one instruction.

$$
e = (\ell, s, s', a, a').
$$

Both $$(s, \ell, a)$$ and $$(s', \ell, a')$$ are valid demonstrations that succeed in their own scene. The instruction is the same and the required action differs.

On LIBERO, the second demonstration is built by transforming the first.

$$
s' = M_s(s), \qquad a' = \text{Replay}_{s'}\big(M_a(a)\big).
$$

1. $$M_s$$ mirrors the scene left-right, front-back, or both, or shifts objects.
2. $$M_a$$ transforms the end-effector path and the rotation command in the same way. The gripper command is kept.
3. A tracking controller executes the path in the new scene and records the **achieved motion** as the translation action.
4. Only replays that succeed at the task are kept.

The robot base is not mirrored, so the arm reaches the same points in a different joint configuration. $$a'$$ is therefore not an exact mirror image of $$a$$. Despite the word "Equivariant" in the name, the method does not impose equivariance on the architecture or the actions.

| Suite | Transformation |
| --- | --- |
| Spatial, Goal | Mirror |
| Object | Left-right mirror, or mirror + shift |
| Long | A mix that includes shifts |

### The scenes must be distinguishable {#visual-separability}

A different action alone does not make a useful pair. On Object, a front-back mirror changes the required action but leaves the main objects in similar image regions, so the policy cannot tell which action is right. The table shows LoRA diagnostics run separately from the main experiments (success rate, %).

| Object data construction (paired) | ID | Sem. | Obj. | Swap |
| --- | ---: | ---: | ---: | ---: |
| No ECT | 94.2 | 94.8 | 84.4 | 0.0 |
| **Front-back mirror** | **23.8** | 22.6 | 25.4 | 3.0 |
| Left-right mirror | 93.2 | 96.4 | 85.0 | 1.0 |
| All mirrors | 29.0 | 21.8 | 20.2 | 12.0 |
| Front-back mirror + shift | 97.4 | 99.2 | 95.8 | 1.6 |
| Both mirrors + shift | 95.6 | 98.6 | 91.4 | 7.6 |

A useful pair meets two conditions: $$a \neq a'$$, and the observation shows which of the two applies. In these diagnostics Swap stayed at 7.6% or lower even with distinguishable scenes. The large Object-Swap gain appears in the main experiments, which train on all four suites together.

### ECT loss {#ect-loss}

$$
\mathcal{L}_{\text{ECT}}(\theta) = \mathbb{E}_{e \sim \mathcal{E}}\Big[L_\theta(s, \ell, a) + L_\theta(s', \ell, a')\Big].
$$

$$L_\theta$$ is the usual imitation loss. **There is no new loss term.** What changes is the batch: the two demonstrations of a pair always enter the same update. In the $$\pi_{0.5}$$ implementation they also share the flow matching noise $$a_0$$ and time $$t$$. Image augmentations are drawn separately. A batch of 64 is 32 pairs.

### Overlap with the evaluation layouts {#leakage}

ECT data are built only from LIBERO training demonstrations. For each of 500 Swap evaluation scenes per suite, the authors measure the mean object distance to the nearest transformed scene. The closest is still 6.4 cm away (Long). For comparison, the 90th percentile of the distance from ID scenes to the original demonstrations is 0.3 to 1.7 cm. These distances compare whole layouts and do not mean that each object's position is new.

## LIBERO-PRO results {#libero-pro-results}

### Contributions of the data and the loss {#decomposition}

<figure style="margin: 24px 0;" id="figure-4">
  <img src="{{ '/assets/images/research-notes/ect-decomp.webp' | relative_url }}" alt="Swap and Task success rates of Standard, ECT data, and ECT data + ECT loss by suite">
  <figcaption><small><strong>Figure 4.</strong> Swap and Task success rates of the Frozen-LM $\pi_{0.5}$ models. Means over three training seeds, 500 episodes per cell and seed. Error bars are seed standard deviations, drawn only for the full method because the paper gives them for every cell only there.</small></figcaption>
</figure>

| Swap (%) | Spatial | Object | Goal | Long |
| --- | ---: | ---: | ---: | ---: |
| Standard | 52.7 | 38.3 | 41.3 | 12.7 |
| ECT data | 72.1 | **71.1** | 51.8 | 29.5 |
| ECT data + ECT loss | **74.4** | 70.8 | **55.5** | **34.7** |
| Added by the data | +19.4 | +32.8 | +10.5 | +16.8 |
| Added by the loss | +2.3 | −0.3 | +3.7 | +5.2 |

Task shows a different pattern.

| Task (%) | Spatial | Object | Goal | Long |
| --- | ---: | ---: | ---: | ---: |
| Standard | 22.3 | 23.0 | 20.6 | 19.5 |
| ECT data | 18.5 | **37.3** | **40.7** | 22.3 |
| ECT data + ECT loss | 22.1 | 31.3 | 35.7 | **22.5** |

- **Most of the Swap gain comes from the data.** The loss adds 2 to 5 points on Spatial, Goal, and Long.
- **Task rises on Object and Goal although it is not trained directly.** ECT data never change the instruction. Pairing has no consistent effect here, and on Object and Goal the ECT data alone score higher.
- **ID is kept.** ID of the full method is 0.9 points below Standard on Long and higher elsewhere. On the Object suite, the Obj. variant falls from 83.5% to 78.5%.
- **The problem is not solved.** After ECT, Swap and Task are still below ID in every suite.

### Official checkpoints and another architecture {#other-models}

| Model | Spatial Swap / Task | Object Swap / Task | Goal Swap / Task | Long Swap / Task |
| --- | ---: | ---: | ---: | ---: |
| Official $$\pi_{0.5}$$ (Full FT) | 46.6 / 53.0 | 18.2 / 11.0 | 34.2 / 21.2 | 9.4 / 17.0 |
| ECT data + loss (Full FT) | 72.8 / 53.2 | 40.8 / 28.4 | 35.8 / 26.6 | 26.6 / 26.6 |
| Official GR00T-N1.7 | 1.2 / 51.4 | 0.0 / 9.0 | 2.2 / 10.0 | 0.2 / 10.2 |
| GR00T, ECT data (four suites) | 38.2 / 64.0 | 7.0 / 10.2 | 17.4 / 10.6 | 16.2 / 13.2 |

This table is not a controlled comparison. The official and ECT models were trained under different conditions, and for GR00T the scope also changed from one suite per model to four suites.

**Which parts are trained also matters.** Spatial-Task is about 53% with Full FT and about 22% with Frozen LM. In the other direction, Standard scores higher on Object-Swap (38.3%) than the official model (18.2%).

### Do more original demonstrations help? {#data-sweep}

<figure style="margin: 24px 0;" id="figure-5">
  <img src="{{ '/assets/images/research-notes/ect-sweep.webp' | relative_url }}" alt="ID, Swap, and Task success rates by suite when training on 25%, 50%, and 100% of the original demonstrations">
  <figcaption><small><strong>Figure 5.</strong> Success rates of the Standard model by amount of original demonstrations. 32 examples per update, 30k steps, one training seed, 500 episodes per cell.</small></figcaption>
</figure>

No. From 25% to 100% of the demonstrations, every Swap and Task cell stays at least 34.6 points below ID. Object-Swap even falls from 39.6% to 23.8%. The number of steps is fixed, so with more demonstrations each one is seen fewer times. The experiment therefore does not answer **how long SFT should run** (my reading).

## Does LIBERO-PRO improve after PPO? {#after-ppo}

**Source:** Appendix G.5 and Table 26 of the paper. The RL method is Chen et al., *π_RL*, 2025. [Paper](https://arxiv.org/abs/2510.25889) · [Code](https://github.com/RLinf/RLinf). PPO itself is covered in the notes on [PPO for VLA policies](/notes/ppo-vla-pi0/) and the [RLinf code](/notes/ppo-pi05-code/).

### Setup {#ppo-setup}

| Item | Value |
| --- | --- |
| Training environment | **Original LIBERO instructions and scenes.** LIBERO-PRO is used only for evaluation |
| Reward | Task success |
| Implementation | Stock PPO recipe of $$\pi_{\text{RL}}$$ in RLinf |
| Data | 64 environments, eight 240-step rollouts per update |
| Batch, flow steps | 2048, three steps with stochastic sampling |
| Length | 40 PPO epochs, one seed per model |
| Start models | Three Frozen-LM models trained on four suites |

The start models are Standard (the 100% model of the data sweep), ECT data, and ECT data + ECT loss (seed 42). Success during training rises from about 80% to 88% for all three.

### Results {#ppo-results}

<figure style="margin: 24px 0;" id="figure-6">
  <img src="{{ '/assets/images/research-notes/ect-ppo.webp' | relative_url }}" alt="Swap and Task success rates by suite before and after 40 PPO epochs">
  <figcaption><small><strong>Figure 6.</strong> Success rates before (open circles) and after PPO (filled circles). Numbers are changes in points. For the ECT data model the paper gives no separate values before PPO, so only the values after it are drawn (squares). 500 episodes per cell, one training seed.</small></figcaption>
</figure>

The paper's table lists only the values after PPO. I took the "before" values below from Table 25 (data sweep) and Table 27 (results by seed), using the start models named in the text.

| Suite | Variant | Standard, before → after | ECT data, after | ECT data + loss, before → after |
| --- | --- | ---: | ---: | ---: |
| Spatial | ID | 90.0 → 96.0 | 95.0 | 98.0 → 96.4 |
| | **Swap** | 55.4 → 55.4 | 69.4 | 72.8 → 75.0 |
| | **Task** | 21.2 → 20.2 | 28.2 | 15.6 → 15.2 |
| Object | ID | 97.8 → 98.0 | 99.2 | 98.8 → 99.4 |
| | **Swap** | 23.8 → 22.4 | 68.6 | 67.4 → 68.4 |
| | **Task** | 16.6 → 16.8 | 39.0 | 29.6 → 30.6 |
| Goal | ID | 93.6 → 93.0 | 91.8 | 95.8 → 95.0 |
| | **Swap** | 40.2 → 40.4 | 45.8 | 55.0 → 54.6 |
| | **Task** | 19.4 → 16.4 | 31.4 | 40.8 → 38.0 |
| Long | ID | 94.4 → 91.8 | 94.2 | 92.2 → 91.0 |
| | **Swap** | 15.2 → 16.0 | 27.0 | **31.6 → 23.6** |
| | **Task** | 15.0 → 18.8 | 22.8 | 26.6 → 27.8 |

1. **PPO did not repair the PRO failures of the standard SFT model.** All eight Swap and Task cells of Standard changed by less than 4 points.
2. **PRO after PPO follows the start model.** After the same PPO, Object-Swap is 22.4% or 68.6%. Both ECT models beat Standard on Swap in every suite.
3. **PPO can also lower it.** Long-Swap of the full method falls from 31.6% to 23.6%. The paper states that it also falls for the ECT data model.
4. **There is one exception.** On Spatial-Task, ECT data + ECT loss (15.2%) is below Standard (20.2%). Its start model, seed 42, was already low at 15.6%.

PPO is rewarded only in the original scenes. Familiar behavior succeeds there, so the reward cannot distinguish lookup from grounded behavior. This has the same structure as the flow matching argument above and fits the results, but the paper does not prove it for PPO (my reading).

### What this experiment does not answer {#ppo-limits}

- **No values within the 40 epochs.** Whether PRO rose and then fell is unknown.
- **No longer PPO run.**
- **One seed.** Changing only the SFT seed gives Object-Swap of Standard a standard deviation of 7.3 points. Changes of 1 to 3 points across PPO should not be read as real differences (my reading).
- **No test of how the length or data of SFT changes the PPO result.** Of the data sweep models, only the 100% model was trained with PPO.
- **No fair comparison between ECT data and ECT data + ECT loss.** Their SFT batches differ: 32 examples per update for the first and 64 for the second.
- **No RL directly on PRO scenes.** The result reads "this RL on original LIBERO did not raise PRO", not "RL cannot raise PRO".

## Does the behavior change after ECT? {#behavior-after-ect}

<figure style="margin: 24px 0;" id="figure-7">
  <img src="{{ '/assets/images/research-notes/ect-probes.webp' | relative_url }}" alt="Shares of behavior labels for the official pi0.5, GR00T-N1.7, and pi0.5 trained with ECT">
  <figcaption><small><strong>Figure 7.</strong> Shares of human behavior labels under the same 381 conditions. The ECT model is Frozen LM, seed 42, so its fine-tuning recipe also differs from the official model.</small></figcaption>
</figure>

The share that follows the changed requirement rises from 27% to 48%, and the share that retrieves a familiar behavior falls from 69% to 47%. The effect is limited to distinctions that the data teach.

- **Spatial instructions with a new destination:** placement at the original destination falls from 29/30 to 3/30. In the four-suite ECT data, the same destination appears at different places.
- **Spatial instructions with a new object name:** both models still pick up the bowl. Every Spatial instruction names the same black bowl, so nothing in the data requires reading the object word.

The practical conclusion is that **whatever the policy should distinguish (object, destination, relation) must actually vary in the data**.

## Beyond LIBERO {#beyond-libero}

<figure style="margin: 24px 0;" id="figure-8">
  <img src="{{ '/assets/images/research-notes/ect-beyond.webp' | relative_url }}" alt="Success rates of the UR5e real robot by condition, and completion of consecutive tasks on CALVIN">
  <figcaption><small><strong>Figure 8.</strong> (a) UR5e real robot. Numbers above the bars are successes; the numbers of trials are 40, 20, 10, 40, 10, and 20 from left to right, except 14 for ECT data on Swap. (b) Completion of consecutive tasks (%) on CALVIN ABC→D. 1,000 evaluation sequences, one training seed. The vertical axis starts at 50%.</small></figcaption>
</figure>

**UR5e.** The budget is fixed at 400 demonstrations. Standard uses 100 per object in one layout, and ECT uses 25 per object in each of four layouts. On unseen positions, success rises from 3/40 to 35/40, while ID goes from 40/40 to 37/40. The ECT models in the Swap cell were trained separately without the layout that coincides with the evaluation layout.

**CALVIN.** The original data already contain demonstrations with the same instruction, different scenes, and different actions. Pairing them with the ECT loss, with no new demonstrations, raises completion of five tasks in a row from 57.6% to 75.6%. This is higher than with constructed data added (70.6%), but the amounts of data and epochs differ, so the two are hard to compare directly.

## Limitations and cautions {#limitations}

**Stated by the authors**

- Swap and Task remain below ID in every suite after ECT.
- The effect of the ECT loss mixes three things: seeing both halves together, the ratio of original to transformed examples, and the shared noise and time. Which one works is unknown.
- Three seeds are used only for the Frozen-LM comparison. PPO, the data sweep, and CALVIN use one.
- The official checkpoints are not matched controls.
- Only policies after task-specific fine-tuning are studied. Contact-rich and mobile manipulation were not tested.

**Further cautions (my reading)**

- **There are two "Standard" models.** In the main comparison, Standard has batch size 64 and three seeds. In the data sweep and PPO experiments it has batch size 32 and one seed. Their Object-Swap is 38.3% and 23.8%. The tables should not be mixed.
- **ECT data need a simulator.** Scenes are mirrored, replayed, and checked for success. On the real robot, people collected new demonstrations in the new layouts.
- **I found no link to ECT code or data in the paper.**

## Terms {#glossary}

| Term | Meaning |
| --- | --- |
| Nuisance / counterfactual | A change that keeps the required action / a change that alters it |
| Retrieval-like | A rollout that executes the original task, another training task, or pieces of them. It names the observed behavior and makes no claim about the internal mechanism |
| Conditional action support | The range of expert trajectories that the data contain under one instruction |
| Frozen LM / Full FT | Training with the language model fixed / training all parameters |
| Prefix KV | Keys and values of the image and instruction tokens that the action expert attends to |

## References and reproducibility {#references-and-reproducibility}

- Paper: [arXiv 2609.39971](https://arxiv.org/abs/2609.39971). I read the TeX source of the main text and the appendix. Table numbers follow the arXiv PDF.
- Benchmark: [LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO). RL: [π_RL](https://arxiv.org/abs/2510.25889), [RLinf](https://github.com/RLinf/RLinf).
- Related notes: [LIBERO benchmarks](/notes/libero-benchmarks/), [fine-tuning π₀.₅ on LIBERO](/notes/pi05-libero-sft/), [SFT policies as initial policies for RL](/notes/sft-init-for-rl/).
- All figures are new. The plots use values from the paper's tables. Plot style and colors follow [figures4papers](https://github.com/ChenLiu-1996/figures4papers) (CC BY-NC 4.0); the drawing code is new.
