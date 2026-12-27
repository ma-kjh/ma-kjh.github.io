---
layout: research-notes
title: "Understanding LIBERO, LIBERO-PRO, LIBERO-Plus, and LIBERO-Pro 2.0"
subtitle: "Training data, evaluation protocol, and file contents"
note_authors:
  - name: "Jeonghyeon Kim"
    url: "https://ma-kjh.github.io/"
date: 2026-12-27
kind: "Research Note"
topic: "VLA"
math: true
summary: "Training data, evaluation protocol, task definition, and stored metadata of LIBERO, LIBERO-PRO, LIBERO-Plus, and LIBERO-Pro 2.0."
tags: ["VLA", "LIBERO", "LIBERO-PRO", "LIBERO-Plus", "LIBERO-Pro 2.0", "Benchmark"]
permalink: /notes/libero-benchmarks/
---

LIBERO, LIBERO-PRO, LIBERO-Plus, and LIBERO-Pro 2.0 are simulation benchmarks for robot manipulation. They are widely used to evaluate vision-language-action (VLA) policies. A VLA policy $$\pi_\theta$$ takes camera images and a language instruction as input and outputs robot actions:

$$
a_{t:t+H-1} \sim \pi_\theta(\,\cdot \mid o_t, \ell\,), \qquad o_t = (I_t^{\text{main}},\, I_t^{\text{wrist}},\, q_t), \qquad a_t \in \mathbb{R}^7.
$$

- $$I_t^{\text{main}}, I_t^{\text{wrist}}$$: RGB images from the fixed camera and the wrist camera
- $$q_t$$: robot state, such as the end-effector pose and gripper position; some policies do not use it
- $$\ell$$: language instruction
- $$a_t$$: action with end-effector translation (3), rotation (3), and gripper command (1)
- $$H$$: number of actions predicted at once (action chunk)

This note covers the training data, the evaluation protocol, the task definition, and the metadata stored in the files. Task 0 of LIBERO-10 is the running example. I read the field names and numbers from the released files and rendered the scenes in the simulator.

## The four benchmarks

### LIBERO

**Source:** Liu et al., *LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning*, 2023. [Paper](https://arxiv.org/abs/2306.03310) · [Code](https://github.com/Lifelong-Robot-Learning/LIBERO) · [Data](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets)

LIBERO contains 130 manipulation tasks with human-teleoperated demonstrations. It was designed for lifelong learning, where a robot learns tasks in sequence. VLA studies usually use it as a multi-task imitation learning benchmark instead, with four suites of 10 tasks each.

| Suite | Tasks | What differs between tasks | Step limit |
| --- | ---: | --- | ---: |
| LIBERO-Spatial | 10 | Spatial arrangement of the objects | 220 |
| LIBERO-Object | 10 | Object to manipulate | 280 |
| LIBERO-Goal | 10 | Goal, with the same objects and layout | 300 |
| LIBERO-10 (Long) | 10 | Long-horizon tasks, many with two subgoals | 520 |
| LIBERO-90 | 90 | Diverse short-horizon tasks | 400 |

The step limits come from the [OpenPI evaluation script](https://github.com/Physical-Intelligence/openpi/blob/main/examples/libero/main.py), not from the LIBERO paper.

### LIBERO-PRO

**Source:** Zhou et al., *LIBERO-PRO: Towards Robust and Fair Evaluation of Vision-Language-Action Models Beyond Memorization*, 2025. [Paper](https://arxiv.org/abs/2510.03827) · [Code](https://github.com/Zxy-MLlab/LIBERO-PRO) · [Data](https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro)

LIBERO evaluates a policy on its training tasks, so a high success rate does not separate generalization from memorization. LIBERO-PRO modifies the instruction, goal, object positions, object assets, or environment of the same 40 tasks.

### LIBERO-Plus

**Source:** Fei et al., *LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models*, 2025. [Paper](https://arxiv.org/abs/2510.13626) · [Code](https://github.com/sylvestf/LIBERO-plus) · [Assets](https://huggingface.co/datasets/Sylvest/LIBERO-plus) · [Training data](https://huggingface.co/datasets/Sylvest/libero_plus_lerobot)

LIBERO-Plus measures robustness to seven categories of perturbation: camera viewpoint, robot initial state, object layout, light, background texture, sensor noise, and language. It provides 10,030 task variants, almost all with a difficulty level from 1 to 5.

### LIBERO-Pro 2.0

**Source:** Zhou et al., *LIBERO-Pro2.0: A Benchmark for Evaluating the Robustness of Embodied Foundation Models*, 2026. [Paper](https://arxiv.org/abs/2610.24587) · [Code](https://github.com/LIBERO-Pro-Team/LIBERO-Pro2.0) · [Evaluation files](https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro2.0-Eval) · [Training data](https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro2.0-Train)

LIBERO-Pro 2.0 is a separate benchmark by the authors of LIBERO-PRO. It adds perturbations that occur **during** the episode. It has 42 perturbation types on the same 40 tasks: 22 static types, set at the start of the episode, and 20 runtime types, started by an event such as the gripper approaching an object.

## Training data and evaluation protocol

<figure style="margin: 24px 0;" id="figure-1">
  <img src="{{ '/assets/images/research-notes/libero-traintest.webp' | relative_url }}" alt="Training on LIBERO demonstrations, followed by evaluation in simulation on the four benchmarks.">
  <figcaption><small><strong>Figure 1.</strong> The common protocol. One policy is trained on LIBERO demonstrations and evaluated in simulation on each benchmark.</small></figcaption>
</figure>

**Training is offline.** The training data are demonstrations: recorded trajectories of images, robot states, and expert actions, each paired with an instruction. The policy is trained by imitation learning to predict the expert actions. This stage needs neither the simulator nor the reward.

**Evaluation is closed-loop.** The policy controls the robot in the simulator, and every action changes the next observation. The test "dataset" is only a list of task files and initial states. It contains no images and no action labels. The metric is the success rate:

$$
\text{success rate} = \frac{\#\,\text{successful episodes}}{\#\,\text{episodes}}.
$$

| | Training data | Evaluation |
| --- | --- | --- |
| LIBERO | 50 demonstrations per task | The training tasks from 50 stored initial states, 1 episode each |
| LIBERO-PRO | None in the original release; policies are trained on LIBERO | Modified tasks, 50 episodes per task and variant |
| LIBERO-Plus | Optional, more than 20,000 demonstrations according to the paper | 10,030 variants, 1 episode each |
| LIBERO-Pro 2.0 | Optional, 40,470 stored demonstrations on 32 tasks | 331 perturbed task instances on the other 8 tasks |

The 8 test tasks of LIBERO-Pro 2.0 are held out only from its own training data. They belong to the 40 LIBERO tasks, so a policy trained on LIBERO has seen their unperturbed versions. The parts of the paper and the repository that I read do not state the number of episodes per instance behind the published scores.

The four suites used for VLA give 40 tasks and 2,000 demonstrations. Many projects train on a filtered version of this data, with no-op steps removed and images re-rendered at 256 × 256. My copy contains 1,693 demonstrations.

<figure style="margin: 24px 0;" id="figure-2">
  <img src="{{ '/assets/images/research-notes/libero-length.webp' | relative_url }}" alt="Length of each training demonstration in four suites and the step limit of each suite.">
  <figcaption><small><strong>Figure 2.</strong> Length distribution of the 1,693 filtered demonstrations. Boxes show the median and interquartile range (IQR), and whiskers show the minimum and maximum. Dashed lines mark the step limits. In every suite, the step limit exceeds the longest demonstration.</small></figcaption>
</figure>

For task 0 of LIBERO-10, I compared the initial states of the 50 demonstrations with the 50 evaluation initial states. None match. For the closest pair, the largest difference in an object's x or y position is 1.7 cm.

## One evaluation episode

<figure style="margin: 24px 0;" id="figure-3">
  <img src="{{ '/assets/images/research-notes/libero-episode.webp' | relative_url }}" alt="Loop of one evaluation episode: initialize, observe, infer, execute, and check the goal.">
  <figcaption><small><strong>Figure 3.</strong> One episode with the settings of the OpenPI script. The camera images are taken from a demonstration for illustration.</small></figcaption>
</figure>

1. **Initialize.** Create the environment from the task file and load one stored initial state. Run 10 no-op steps so that the objects come to rest.
2. **Observe.** Read the two camera images and the robot state, and pair them with the instruction $$\ell$$.
3. **Infer.** The policy outputs an action chunk $$a_{t:t+H-1}$$.
4. **Execute.** Apply the first five actions, one per simulation step at 20 Hz. The controller interprets each action as a relative end-effector motion.
5. **Check.** After every step, test whether the goal condition is satisfied. If it is, the episode is a success. If the step limit is reached first, it is a failure.

```python
env.reset()
obs = env.set_init_state(init_states[i])
for _ in range(10):                      # no-op steps
    obs, _, done, _ = env.step([0, 0, 0, 0, 0, 0, -1])
for t in range(520):                     # step limit of LIBERO-10
    if t % 5 == 0:                       # new action chunk every 5 steps
        actions = policy(obs, instruction)
    obs, reward, done, info = env.step(actions[t % 5])
    if done:                             # goal condition satisfied
        break
```

## Task definition: BDDL and MuJoCo

BDDL and MuJoCo are different things. **BDDL** (Behavior Domain Definition Language) is a text format that *specifies* a task: which objects exist, where they start, and which condition counts as success. **MuJoCo** is the physics engine that *simulates* it. BDDL contains no physics, and MuJoCo knows nothing about instructions or goals. The LIBERO code, built on the robosuite library, connects the two.

<figure style="margin: 24px 0;" id="figure-4">
  <img src="{{ '/assets/images/research-notes/libero-bddl.webp' | relative_url }}" alt="A BDDL text file is parsed by LIBERO and robosuite into a MuJoCo model; the goal in the BDDL file is checked against the MuJoCo state.">
  <figcaption><small><strong>Figure 4.</strong> From text to simulation. LIBERO parses the BDDL file and builds a MuJoCo model. After every step, it evaluates the <code>:goal</code> condition on the MuJoCo state.</small></figcaption>
</figure>

These are the main parts of the BDDL file for the example task:

```
(:language put both the alphabet soup and the tomato sauce in the basket)
(:init (On alphabet_soup_1 living_room_table_alphabet_soup_init_region) ...)
(:goal (And (In alphabet_soup_1 basket_1_contain_region)
            (In tomato_sauce_1  basket_1_contain_region)))
```

- **`:language`** is the instruction $$\ell$$ given to the policy.
- **`:init`** assigns each object to a rectangular region on the table. In this task, the regions are 5 cm × 5 cm, except for the basket (2 cm × 2 cm).
- **`:goal`** is a logical formula over predicates such as `In`, `On`, `Open`, and `TurnOn`. LIBERO computes each predicate from the MuJoCo state. `In` combines a contact check with a containment check. The containment check uses only the origin of the object: it must lie inside the box that represents the inside of the basket.

For evaluation, object positions are not sampled again from the regions. LIBERO provides 50 stored initial states per task in a `.pruned_init` file. Each one is a full MuJoCo state, so the array has shape (50, 123) for this task.

<figure style="margin: 24px 0;" id="figure-5">
  <img src="{{ '/assets/images/research-notes/libero-layout.webp' | relative_url }}" alt="Top view of the table with the BDDL region and stored initial positions of each object.">
  <figcaption><small><strong>Figure 5.</strong> Top view of the table. Boxes are BDDL regions. (a) Dots are the object positions in the 50 stored initial states, all inside their regions. (b) LIBERO-PRO Position changes four entries of <code>:init</code>, which swaps two pairs of objects.</small></figcaption>
</figure>

## Demonstration files

LIBERO stores the demonstrations of each task in one HDF5 file. The example file contains 50 demonstrations with 14,700 time steps in total. Their length ranges from 230 to 388 steps, with a median of 285.5.

<figure style="margin: 24px 0;" id="figure-6">
  <img src="{{ '/assets/images/research-notes/libero-demo.webp' | relative_url }}" alt="Images, end-effector height and gripper action of one demonstration, and the layout of the 123-dimensional simulator state.">
  <figcaption><small><strong>Figure 6.</strong> Contents of <code>demo_0</code>. (a) Images, end-effector height, and gripper action over time. (b) Layout of the simulator state vector.</small></figcaption>
</figure>

| `data/demo_0/...` | Shape | Contents |
| --- | --- | --- |
| `actions` | (388, 7) | Translation (3), rotation (3), gripper (1), all in [−1, 1]. Gripper: −1 opens, +1 closes. |
| `states` | (388, 123) | Full MuJoCo state: time, joint positions, object poses, velocities |
| `robot_states` | (388, 9) | Gripper (2), end-effector position (3), end-effector quaternion (4) |
| `rewards`, `dones` | (388,) | `rewards` is 1 only at the last step |
| `obs/agentview_rgb`, `obs/eye_in_hand_rgb` | (388, 128, 128, 3) | Fixed and wrist camera images, **vertically flipped** |
| `obs/ee_pos`, `obs/ee_ori`, `obs/ee_states` | (388, 3), (388, 3), (388, 6) | End-effector position, orientation, and their concatenation |
| `obs/joint_states`, `obs/gripper_states` | (388, 7), (388, 2) | Arm joint angles, gripper finger positions |

Metadata is stored as HDF5 attributes:

| Where | Attribute | Contents |
| --- | --- | --- |
| `data` | `problem_info` | Instruction and problem name |
| `data` | `env_args` | Environment configuration: robot (Panda), controller (OSC_POSE), controller gains |
| `data` | `bddl_file_name`, `num_demos`, `total` | BDDL path, 50 demonstrations, 14,700 steps |
| each demo | `model_file` | MuJoCo XML of the scene (65,366 characters in `demo_0`) |
| each demo | `init_state`, `num_samples` | Initial MuJoCo state, number of steps |

### Converted formats

VLA training code usually reads a converted copy rather than the HDF5 files. The conversion drops the simulator state and the scene model.

| | Original HDF5 | RLDS copy for OpenVLA | LeRobot copy of the LIBERO-Plus training data |
| --- | --- | --- | --- |
| Demos | 50 per task | 1,693 in four suites | 15,874 in four suites |
| Images | 128 × 128, vertically flipped | 256 × 256, JPEG | 256 × 256, video |
| Robot state | Joints, end effector, gripper | End-effector pose (6), gripper (2) | 8 values |
| Action | 7 values | 7 values | 7 values |
| MuJoCo state | **Yes** (`states`) | No | No |
| Scene model | **Yes** (`model_file`) | No | No |
| No-op steps | Included | Removed | Not checked |

Only the original HDF5 files allow the exact scene to be restored at any time step. For LIBERO-Plus, the paper reports more than 20,000 training demonstrations, but the LeRobot files that I downloaded contain 15,874. Their metadata does not record the perturbation applied to each demonstration.

## How the variants are implemented

<figure style="margin: 24px 0;" id="figure-7">
  <img src="{{ '/assets/images/research-notes/libero-family.webp' | relative_url }}" alt="One LIBERO task, four LIBERO-PRO variants, and seven LIBERO-Plus variants.">
  <figcaption><small><strong>Figure 7.</strong> Variants of the example task. In LIBERO, circles mark the goal objects and the basket. In the variants, they mark what changed; the large circle under Position covers two swapped objects. The Robot pose image was rendered without <code>set_init_state()</code>, which would overwrite the pose (see below).</small></figcaption>
</figure>

### LIBERO-PRO: edited BDDL files

LIBERO-PRO keeps the file name and edits the BDDL contents. The folder name identifies the variant, for example `libero_10_swap`.

| Variant | Edited fields | Example task |
| --- | --- | --- |
| Language (`_lan`) | `:language` | "place alphabet soup and tomato sauce into basket" |
| Task (`_task`) | `:language`, `:goal`, `:obj_of_interest` | Cream cheese replaces alphabet soup as a goal object |
| Position (`_swap`) | `:init` | Alphabet soup ↔ ketchup, tomato sauce ↔ orange juice |
| Object (`_object`) | Object names in `:objects`, `:regions`, `:init`, `:goal` | `bigger_alphabet_soup`, `yellow_tomato_sauce`, `red_basket` |

I compared all 160 BDDL files (4 variants × 40 tasks) with their originals. Language changes only `:language`, and Position changes only `:init`, in every file.

The release also contains:

- **Environment:** the scene is replaced, for example the table and the room.
- **Seven-case extension:** 280 BDDL files (7 × 40) for visual noise and glare, camera view, object motion during the episode, object texture, occlusion, object shape, and initial object pose.

### LIBERO-Plus: parameters in the file name

For camera, robot pose, and noise, there is no separate BDDL file. The environment code parses the parameters from the file name. For example, `_view_15_15_100_0_0_initstate_0_noise_35` means:

| Part | Parameter |
| --- | --- |
| `view_15` | Horizontal orbit of the main camera, in degrees |
| `15` | Vertical orbit of the main camera, in degrees |
| `100` | Camera distance scale, in percent |
| `0`, `0` | Rotation of the main camera in place, in degrees: horizontal, vertical |
| `initstate_0` | Index of the initial robot pose; 0 is the original |
| `noise_35` | Noise type and severity; here fog, severity 5 of 10 |

The noise index encodes type and severity: 1–10 motion blur, 11–20 Gaussian blur, 21–30 zoom blur, 31–40 fog, 41–50 glass blur. Noise is applied only to the main camera image. **The wrist image is not perturbed.**

Layout variants change the scene itself. For example, `_add_10` adds two objects, so the state dimension increases from 123 to 149: 7 pose values and 6 velocity values per object.

<figure style="margin: 24px 0;" id="figure-8">
  <img src="{{ '/assets/images/research-notes/libero-plus.webp' | relative_url }}" alt="Number of LIBERO-Plus variants by category and suite, and the distribution of difficulty levels.">
  <figcaption><small><strong>Figure 8.</strong> All 10,030 variants, counted from <code>task_classification.json</code>. (a) Variants per category and suite. (b) Share of each difficulty level, rounded; 11% of the Light variants have none.</small></figcaption>
</figure>

The file `task_classification.json` stores the category and difficulty of each variant:

```json
{"id": 2061, "name": "..._add_10",
 "category": "Objects Layout", "difficulty_level": 3}
```

- The categories differ in size. The success rate over all variants is therefore not the mean of the seven category success rates.
- The 121 Light variants of LIBERO-Goal have no difficulty level (`null`).

### LIBERO-Pro 2.0: a configuration block in the BDDL file

Each instance is one BDDL file, for example `D08__<task>.bddl`. The perturbation is described in an additional block, `:perturbation_config`, which the simulator of LIBERO-Pro 2.0 reads:

```
(:perturbation_config
  (:case_id D08) (:case_kind dynamic)
  (:perturbations
    (D08 (:operator observation_fault)
         (:targets agentview robot0_eye_in_hand)
         (:trigger task_phase)
         (:params (:event_duration_steps 50) ...))))
```

The goal is meant to stay the same in every variant. The perturbations fall into six dimensions:

| <span style="white-space: nowrap;">Dimension</span> | Types (S: static, D: runtime) |
| --- | --- |
| <span style="white-space: nowrap;">Condition</span> | S01–S05, S07–S09: object and receiver pose, receiver height, position swap, restricted path, geometry, size, opening clearance<br>D01–D06: object or receiver moves, receiver blocked, occlusion, path obstacle, distractors move |
| <span style="white-space: nowrap;">Environment</span> | S06, S10–S14, S22: other object instance, clutter, distractors, occlusion, color, scene brightness, table texture<br>D07–D09: camera offset, camera dropout, dark image |
| <span style="white-space: nowrap;">Observation</span> | S15, S16, S19: camera pose, field of view and distortion, image noise<br>D10–D13: frozen frames, frozen observation, delayed observation, arm-gripper delay |
| <span style="white-space: nowrap;">Execution</span> | S20: fixed delay<br>D14–D16: repeated command, stale action chunk, action takeover |
| <span style="white-space: nowrap;">Robot</span> | S17, S18: initial joints, calibration offset<br>D17–D19: failed grasp, object drop, joint displacement |
| <span style="white-space: nowrap;">Language</span> | S21: paraphrase<br>D20: instruction restated |

<figure style="margin: 24px 0;" id="figure-9">
  <img src="{{ '/assets/images/research-notes/libero-pro2-types.webp' | relative_url }}" alt="Four static perturbations and three runtime perturbations of the example task, rendered in the LIBERO-Pro 2.0 simulator.">
  <figcaption><small><strong>Figure 9.</strong> Static and runtime perturbations of the example task, rendered with the released simulator. Circles mark what changed.</small></figcaption>
</figure>

**Number of instances.** The files at commit `74826c4` contain 1,688 instances: 40 unperturbed, 863 static, and 785 runtime. Not every type applies to every task, so there are 1,648 perturbed instances instead of 42 × 40 = 1,680.

**Trigger and duration.** I replayed ten LIBERO demonstrations of the example task under all 42 types and read the event log of the simulator. These ten demonstrations succeed without a perturbation.

<figure style="margin: 24px 0;" id="figure-10">
  <img src="{{ '/assets/images/research-notes/libero-pro2-events.webp' | relative_url }}" alt="Start step and duration of the 20 runtime perturbations, and the number of successful replays out of ten.">
  <figcaption><small><strong>Figure 10.</strong> Runtime perturbations in ten replays of the example task. (a) Dots are the steps at which the event started. Bars start at the median; solid bars show the duration, pale bars show changes that remain until the end of the episode. (b) Number of replays, out of 10, that still reach the goal when the recorded actions are repeated without feedback.</small></figcaption>
</figure>

- The start depends on the behavior of the robot, not on a fixed time. A policy that never comes close to the object may never trigger the event.
- Types with 9 or 10 successful replays, such as occlusion or camera dropout, leave the path of the robot free. They are difficult only because the policy sees wrong or missing input.
- Types with few successful replays change the scene or the executed actions. The policy has to react in order to succeed.
- Object and receiver changes are teleports. In the replayed episode of Figure 9, D01 moved the can by 8.3 cm and D02 moved the basket by 15.0 cm.

**Reading the published scores.** The paper evaluates 17 policies, and all of them score lower under both kinds of perturbation than without. The reported average weights each perturbation type equally, not each dimension: I could reproduce it from the category scores to within 0.2 points. Condition covers 8 of the 22 static types and Language only one. Report the six dimensions together with the average.

## Implementation pitfalls

**LIBERO-PRO: instruction source.** `task.language` is derived from the file name, which LIBERO-PRO does not change. For the Language and Task variants, it therefore returns the original instruction. The OpenPI script uses `task.language`. Use `env.language_instruction`, which is read from the BDDL file.

**LIBERO-Plus: overwritten robot pose.** `env.reset()` applies the perturbed robot pose. The next call, `set_init_state()`, loads a complete MuJoCo state from the original task, including the original joint angles.

<figure style="margin: 24px 0;" id="figure-11">
  <img src="{{ '/assets/images/research-notes/libero-pose.webp' | relative_url }}" alt="End-effector distance from the original task at three moments for 41 robot pose variants.">
  <figcaption><small><strong>Figure 11.</strong> End-effector distance between each of the 41 robot pose variants and the original task, for the first stored initial state.</small></figcaption>
</figure>

In all 41 variants, the end effector was at its original position right after `set_init_state()`. During the 10 no-op steps, it moved partly back toward the perturbed pose, probably because the controller still targets that pose. The median distance was 10.3 cm after `reset()` and 3.9 cm at the start of the policy rollout. The policy therefore faces a smaller perturbation than intended. I tested one task and did not measure the effect on the success rate.

**LIBERO-Pro 2.0: the robot pose is reapplied but shrinks.** The simulator applies static perturbations again after `set_init_state()`, so S17 (initial joints) is not overwritten. The 10 no-op steps still move the arm back toward its original pose. Over the 40 tasks, the median end-effector distance to the unperturbed task was 11.6 cm before these steps and 8.5 cm at the start of the policy rollout.

**LIBERO-Pro 2.0: instruction during the episode.** D20 changes `env.language_instruction` in the middle of an episode, here to "Please continue: put both the alphabet soup …". A script that reads the instruction only once does not test D20.

**LIBERO-Pro 2.0: meaning of S20.** S20 delays both the observations and the actions by 7 steps for the whole episode. It is the only static type in the Execution dimension. In the paper, 15 of the 17 policies score 5% or less on it.

**LIBERO-Pro 2.0: numbers differ between sources.** Cite the commit you used.

| Quantity | Paper | Repository and data |
| --- | --- | --- |
| Perturbed instances | 1,648 | 1,648 in the task files, 1,646 in the README |
| Training / test instances | 1,313 / 335 | 1,317 / 331, plus 32 / 8 unperturbed |
| Demonstrations | 39,390 | 40,470 stored, 37,396 unique |
| Origin of the demonstrations | Models and humans | Scripted oracle with access to the simulator state |

**Checklist**

1. Read the instruction from `env.language_instruction`; for LIBERO-Pro 2.0, before every inference.
2. For robot pose variants, verify the end-effector position after the no-op steps, and report how the initial state was loaded.
3. Apply the same image transform in training and evaluation. The OpenPI script rotates the simulator images by 180°.
4. Run 50 episodes per task for LIBERO and LIBERO-PRO, and 1 per variant for LIBERO-Plus. For LIBERO-Pro 2.0, report the number of episodes and the commit.
5. Report the training data, including any use of LIBERO-Plus or LIBERO-Pro 2.0 demonstrations.

## Choosing a benchmark

| Question | Benchmark |
| --- | --- |
| Does the policy solve its training tasks from other initial states? | LIBERO |
| Does it follow a changed goal or a changed layout? | LIBERO-PRO Task, Position |
| Is it robust to paraphrased instructions? | LIBERO-PRO Language, LIBERO-Plus Language |
| Is it robust to camera, light, texture, or image noise? | LIBERO-Plus |
| How does success change with perturbation strength? | LIBERO-Plus, by difficulty level |
| Does it react to a change during the episode? | LIBERO-Pro 2.0, runtime types |
| Is it robust to delays and execution errors? | LIBERO-Pro 2.0, Execution and D10–D13 |

## References and reproducibility

- Papers, code, and data of the four benchmarks are linked at the start of each section above. I used LIBERO-Plus commit `4976dc3`; its README specifies one episode per variant.
- LIBERO-Pro 2.0: commit `74826c4`, with ten demonstrations of LIBERO-10 task 0 (`demo_1`, `2`, `5`, `6`, `7`, `8`, `10` to `13`) and seed 142. I replayed recorded actions and did not evaluate a policy. The environment used robosuite 1.4.1 instead of the pinned 1.4.0.
- Evaluation loop and step limits: [OpenPI LIBERO script](https://github.com/Physical-Intelligence/openpi/blob/main/examples/libero/main.py).
- Plot style and palette: [figures4papers](https://github.com/ChenLiu-1996/figures4papers) (CC BY-NC 4.0). The drawing code is new.
