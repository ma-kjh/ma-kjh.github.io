---
layout: research-notes
title: "π₀.₅의 PPO A to Z: 행동 청크 하나로 따라가는 RLinf 코드"
math_title: '$\pi_{0.5}$의 PPO A to Z: 행동 청크 하나로 따라가는 RLinf 코드'
subtitle: "설정 파일부터 가중치 업데이트까지, 단계마다 실제 숫자로"
note_authors:
  - name: "Jeonghyeon Kim"
    url: "https://ma-kjh.github.io/"
date: 2026-12-28
kind: "연구 노트"
topic: "VLA"
math: true
summary: "LIBERO에서 π₀.₅를 PPO로 파인튜닝하는 과정을 코드 수준에서 따라간다. 롤아웃, 보상, 마스크, GAE, 로그 확률, 클리핑 손실, 옵티마이저, 평가, 그리고 CPU에서 도는 한 파일짜리 구현."
tags: ["VLA", "PPO", "Reinforcement Learning", "Flow Matching", "RLinf", "π₀.₅", "LIBERO"]
lang: ko
translation_of: /notes/ppo-pi05-code/
permalink: /notes/ko/ppo-pi05-code/
---

**PPO(Proximal Policy Optimization)**는 정책 $$\pi_\theta$$와 환경을 입력으로 받아, 기대 누적 보상이 더 큰 새 가중치 $$\theta$$를 출력하는 알고리즘이다. 여기서 정책은 SFT(supervised fine-tuning)를 마친 $$\pi_{0.5}$$이고, 환경은 LIBERO 시뮬레이터다.

$$
a_{t:t+9} \sim \pi_\theta(\,\cdot \mid I_t^{\text{main}}, I_t^{\text{wrist}}, \ell\,), \qquad a \in \mathbb{R}^{10 \times 7}.
$$

- $$I_t^{\text{main}}, I_t^{\text{wrist}}$$: 고정 카메라와 손목 카메라의 이미지
- $$\ell$$: 언어 지시문
- $$a_{t:t+9}$$: **행동 청크(action chunk)**. 행동 10개이고, 행동 하나는 숫자 7개다 (이동 3, 회전 3, 그리퍼 1)

이 노트는 **행동 청크 하나**가 공개 코드 RLinf 안에서 설정 파일부터 가중치 업데이트까지 어떻게 처리되는지 따라가며, 단계마다 숫자를 적는다. 숫자는 RLinf의 함수를 직접 호출해서 얻었다. Flow-SDE 식의 유도, 다른 방법인 Flow-Noise, 논문의 결과는 [VLA 정책을 위한 PPO](/notes/ko/ppo-vla-pi0/)에 있다.

## 출처 {#sources}

**방법:** Chen et al., *$$\pi_{\texttt{RL}}$$: Online RL Fine-tuning for Flow-based Vision-Language-Action Models*, 2025. [Paper](https://arxiv.org/abs/2510.25889)

**코드:** RLinf, 커밋 `6bdb3a9`. [Repository](https://github.com/RLinf/RLinf/tree/6bdb3a99864dc93bb5076e5167118ca78e97d066) · [Config](https://github.com/RLinf/RLinf/blob/6bdb3a99864dc93bb5076e5167118ca78e97d066/examples/embodiment/config/libero_10_ppo_openpi_pi05.yaml)

**알고리즘:** Schulman et al., *Proximal Policy Optimization Algorithms*, 2017. [Paper](https://arxiv.org/abs/1707.06347) · Schulman et al., *High-Dimensional Continuous Control Using Generalized Advantage Estimation*, 2015. [Paper](https://arxiv.org/abs/1506.02438)

## 용어: 에피소드 하나로 보기 {#the-terms-on-one-episode}

과제는 LIBERO-Long의 "put both moka pots on the stove"다. 로봇이 한 번 시도하는 것이 **에피소드(episode)** 하나다.

| 용어 | 뜻 | 이 에피소드에서 |
| --- | --- | --- |
| 관측 $$o_t$$ | 정책의 입력 | 이미지 2장과 지시문 |
| 행동 청크 $$a_t$$ | 정책의 출력 | 차례로 실행하는 행동 10개 |
| 보상 $$r_t$$ | 청크에 대한 환경의 피드백 | 과제가 성공한 청크에서 1, 나머지는 0 |
| Return | 앞으로 받을 보상의 할인 합 | $$k$$개 청크 뒤에 성공하면 $$0.99^{k}$$ |
| 가치 $$V(o_t)$$ | Critic이 $$o_t$$에서 예측한 return | 0.5: 성공과 실패가 반반 |
| Advantage $$A_t$$ | 청크가 critic의 예상보다 얼마나 좋았는가 | 성공 가능성이 올라갔으면 양수 |
| 롤아웃(rollout) | 정책을 실행해 에피소드를 모으는 일 | 에피소드당 최대 48청크 (행동 480개) |

SFT에는 관측마다 정답 행동이 필요하다. PPO에는 필요 없다. 청크를 하나 샘플링하고, 결과가 예상보다 좋았는지 나빴는지 본 뒤, 그 청크가 나올 확률을 높이거나 낮춘다.

## PPO에 확률이 필요한 이유 {#why-ppo-needs-a-probability}

이 절은 청크의 숫자 **70개 중 하나**만 따라간다.

### PPO가 묻는 것 {#the-question-that-ppo-asks}

업데이트를 한 뒤 PPO는 이렇게 묻는다. *같은* 청크가 전보다 더 잘 나오게 됐는가, 덜 나오게 됐는가? 그 답이 비율이다.

$$
\rho = \frac{\pi_{\theta}(a_t \mid o_t)}{\pi_{\theta_{\text{old}}}(a_t \mid o_t)}.
$$

$$\rho = 1.1$$이면 10% 더 잘 나오고, $$\rho = 0.9$$면 10% 덜 나온다는 뜻이다. $$\rho$$를 계산하려면 두 확률을 모두 숫자로 알아야 한다.

### 모델은 확률을 출력하지 않는다 {#the-model-does-not-output-a-probability}

<figure style="margin: 24px 0;" id="figure-1">
  <img src="{{ '/assets/images/research-notes/ppo-pi05-code-output.webp' | relative_url }}" alt="언어 모델은 단어마다 확률을 출력한다. 행동 모델은 시작 노이즈를 받아 0.358이라는 값만 출력한다.">
  <figcaption><small><strong>그림 1.</strong> 언어 모델은 단어마다 확률을 준다 (퍼센트는 설명을 위해 정한 값). 행동 모델은 값만 주고 확률은 주지 않는다.</small></figcaption>
</figure>

$$\pi_{0.5}$$는 무작위 노이즈에서 시작해 5단계에 걸쳐 노이즈를 없앤다. 각 단계는 정해진 계산이라, 시작 노이즈가 같으면 행동도 항상 같다. 여기서 결과는 0.358이다. 시작 노이즈가 무작위이므로 0.358이 나올 확률은 존재하지만, 5단계를 모두 거쳐 그것을 계산하기는 어렵다.

### 해결: 한 단계에 크기를 아는 노이즈를 더한다 {#the-solution-add-a-known-noise-in-one-step}

<figure style="margin: 24px 0;" id="figure-2">
  <img src="{{ '/assets/images/research-notes/ppo-pi05-code-onestep.webp' | relative_url }}" alt="0.800에서 0.320까지의 디노이징 5단계. 확률적 단계에서 모델이 평균 0.455를 계산하고, -0.6 곱하기 0.274의 노이즈를 더해 다음 값이 0.291이 된다.">
  <figcaption><small><strong>그림 2.</strong> 노이즈에서 행동까지의 값. 네 단계는 정해진 계산이다. 빨간 단계에서는 모델이 평균만 내고, 코드가 노이즈를 더한다.</small></figcaption>
</figure>

RLinf는 5단계 중 한 단계를 확률적으로 만든다. 이 단계에서 모델은 0.455를 계산하고, 코드는 표준편차가 0.274인 가우시안 노이즈를 더한다. 뽑힌 난수가 $$-0.6$$이므로 다음 값은 $$0.455 - 0.6 \times 0.274 = 0.291$$이다.

따라서 0.291은 평균도 **알고** 표준편차도 **아는** 가우시안에서 뽑은 값이다. 확률 밀도는 식에 넣으면 나온다.

$$
p(0.291) = \frac{1}{0.274\sqrt{2\pi}}\,\exp\Big(-\frac{(0.291-0.455)^2}{2 \times 0.274^2}\Big) = 1.217.
$$

노이즈를 코드가 직접 더했으므로 그 확률도 코드가 안다. 나머지 네 단계는 정해진 계산이라 더할 것이 없다. 노이즈의 역할은 하나 더 있다. 로봇이 조금씩 다른 행동을 시도하게 만든다.

### 업데이트는 평균을 옮긴다 {#the-update-moves-the-mean}

<figure style="margin: 24px 0;" id="figure-3">
  <img src="{{ '/assets/images/research-notes/ppo-pi05-code-move.webp' | relative_url }}" alt="저장된 값 0.291과 옛 곡선, 새 곡선. 결과가 좋으면 평균이 가까워지고 비율은 1.106이다. 결과가 나쁘면 멀어지고 비율은 0.869다.">
  <figcaption><small><strong>그림 3.</strong> 저장된 값 0.291은 그대로다. 점선은 옛 모델의 곡선이다. 새 평균 0.400과 0.510은 설명을 위해 고른 값이다.</small></figcaption>
</figure>

업데이트를 하면 가중치가 바뀌고, 모델이 계산하는 평균이 바뀐다. 저장된 0.291은 바뀌지 않는다.

- **결과가 좋았을 때** ($$A > 0$$): 평균이 0.291 쪽으로 간다. 밀도가 1.217에서 1.345로 커지고 $$\rho = 1.106$$이 된다.
- **결과가 나빴을 때** ($$A < 0$$): 평균이 0.291에서 멀어진다. 밀도가 1.057로 작아지고 $$\rho = 0.869$$가 된다.

"청크의 확률을 높인다"는 말의 실제 계산이 이것이다. 좋은 청크는 $$\rho$$가 1.2를 넘으면, 나쁜 청크는 0.8 아래로 내려가면 더 밀지 않는다. 손실이 이것을 어떻게 하는지는 5단계에서 다룬다.

실제 청크에는 이런 숫자가 70개 있다. 로그 밀도를 모두 더하므로 $$\rho = \exp(\log \pi_\theta - \log \pi_{\theta_{\text{old}}})$$이다. PPO에서 flow 정책만의 특별한 부분은 이 확률적 단계뿐이다. $$\rho$$를 구한 다음은 보통의 PPO와 같다.

## 한 iteration {#one-iteration}

<figure style="margin: 24px 0;" id="figure-4">
  <img src="{{ '/assets/images/research-notes/ppo-pi05-code-loop.webp' | relative_url }}" alt="PPO 한 iteration의 순환: 롤아웃, 마스크와 advantage, 섞은 배치, 저장한 디노이징 단계의 재계산, 손실, 옵티마이저, 가중치 동기화와 텐서 모양.">
  <figcaption><small><strong>그림 4.</strong> LIBERO-Long 설정의 한 iteration. 청크와, 그 청크를 다시 채점하는 데 필요한 것을 롤아웃 때 저장한다. 업데이트에서는 행동을 새로 샘플링하지 않는다.</small></figcaption>
</figure>

`examples/embodiment/train_embodied_agent.py`가 워커(worker) 세 그룹을 띄우고, `EmbodiedRunner`가 이 순환을 최대 1,000번 반복한다. 아래 경로는 모두 `rlinf/` 안에 있다.

| 단계 | 파일 | 함수 |
| --- | --- | --- |
| 전체 순환 | `runners/embodied_runner.py` | `_run_steps` |
| 청크 샘플링 | `models/embodiment/openpi/tasks/rl.py` | `_predict_train` |
| 노이즈와 로그 확률 | `models/embodiment/openpi/sampling/rl_sampler.py` | `sample_mean_var`, `gaussian_logprob` |
| 실행과 보상 | `envs/sim/libero/libero_env.py` | `chunk_step`, `_calc_step_reward` |
| 마스크 | `utils/utils.py` | `compute_trajectory_loss_mask` |
| Advantage | `algorithms/advantages.py` | `compute_gae_advantages_and_returns` |
| 배치, 업데이트 반복 | `workers/actor/embodied_fsdp_actor_worker.py` | `_order_training_batch`, `_run_policy_updates` |
| 청크 다시 채점 | `models/embodiment/openpi/tasks/rl.py` | `default_forward` |
| 손실 | `algorithms/losses.py` | `compute_ppo_actor_loss`, `compute_ppo_critic_loss` |

## 설정 파일 {#the-config}

값은 `libero_10_ppo_openpi_pi05.yaml`과 `model/pi0_5.yaml`에서 가져왔다. 파일 이름의 "10"은 과제가 10개인 LIBERO-Long을 뜻한다.

```yaml
# iteration마다 모으는 데이터의 양
rollout_epoch: 8              # 환경마다 에피소드 8개
total_num_envs: 64            # 시뮬레이터 64개 병렬 -> 에피소드 512개
max_episode_steps: 480        # 행동 10개짜리 청크 48개
# 데이터를 쓰는 방법
update_epoch: 4               # 데이터를 4번 반복해서 쓴다
global_batch_size: 2048       # 옵티마이저 한 스텝에 쓰는 행 수
micro_batch_size: 128         # forward 한 번에 쓰는 행 수, 그래디언트는 누적
# PPO
gamma: 0.99
gae_lambda: 0.95
clip_ratio_low: 0.2           # 비율을 [0.8, 1.2]로 클리핑
clip_ratio_high: 0.2
value_clip: 0.2
huber_delta: 10.0
entropy_bonus: 0
logprob_type: chunk_level     # 비율은 숫자마다가 아니라 청크마다 하나
reward_type: chunk_level
# 옵티마이저
lr: 5.0e-6                    # action expert
value_lr: 1.0e-4              # value head, 20배 크다
clip_grad: 1.0
# flow 정책
num_steps: 5                  # 디노이징 단계 수
noise_method: flow_sde
noise_level: 0.5
value_after_vlm: True         # critic은 VLM의 출력을 읽는다
```

한 iteration의 계산은 이렇다.

$$
\begin{aligned}
64 \times 8 = 512\ \text{episodes}, &\qquad 512 \times 48 = 24{,}576\ \text{chunks}, \\
24{,}576 / 2{,}048 = 12\ \text{batches}, &\qquad 12 \times 4 = 48\ \text{optimizer steps}.
\end{aligned}
$$

## 1단계. 롤아웃 {#step-1-rollout}

### 관측에서 모델 입력까지 {#from-observation-to-model-input}

`openpi/policies/libero_policy.py`가 입력을 만든다. 이미지 자리는 3개인데, 고정 카메라와 손목 카메라가 2개를 채운다. 나머지 하나는 0으로 채우고 마스크로 가린다. 지시문은 토큰이 된다.

**로봇 상태는 입력이 아니다.** 원래 $$\pi_{0.5}$$는 상태를 글자로 바꿔 프롬프트에 넣는다. LIBERO 설정은 `discrete_state_input=False`이고, $$\pi_{0.5}$$에는 상태가 들어갈 다른 경로가 없다. 모델의 작은 복제본에서 프롬프트를 고정하고 시험하면, 상태를 5만큼 바꿔도 로그 확률의 변화는 정확히 0이었다. 정책과 critic은 팔의 자세를 이미지에서 읽어야 한다.

### 노이즈에서 행동까지 {#from-noise-to-action}

`_predict_train`은 VLM(vision-language model)을 한 번 실행해 key-value 캐시를 저장하고, 작은 action expert를 5번 호출한다. 줄인 코드는 다음과 같다.

```python
# VLM, 한 번. Critic은 이 출력을 읽는다
prefix_out, prefix_mask, kv_cache = self.build_prefix_cache(obs)
value = value_from_prefix(self.value_head, prefix_out, prefix_mask)

chosen = random.randint(0, num_steps - 1)       # 배치 전체에 하나
x_t, chains = noise, [noise]                    # noise: [B, 10, 32]
for idx in range(num_steps):                    # t = 1.0, ..., 0.2
    method = "flow_sde" if idx == chosen else "flow_ode"
    v_t = velocity(x_t, t[idx], kv_cache)       # action expert
    mean, std = sample_mean_var(x_t, v_t, idx, noise_method=method, ...)
    x_t = mean + torch.randn_like(x_t) * std    # 선택 안 된 단계는 0
    chains.append(x_t)
logp = gaussian_logprob(chains[chosen + 1], mean_c, std_c)
prev_logprobs = logp[:, :10, :7]
```

`mean_c`와 `std_c`는 선택된 단계의 값이다. 신경망은 속도 $$v$$를 예측한다. 코드는 여기서 예측한 깨끗한 행동 $$\hat{x}_0 = x_t - t\,v$$와 예측한 노이즈 $$\hat{x}_1 = x_t + (1-t)\,v$$를 구하고, 둘을 섞어 다음 시각 $$t - \delta$$로 간다. $$\delta = 0.2$$다.

$$
\text{mean} = \big(1-(t-\delta)\big)\,\hat{x}_0 + \Big((t-\delta) - \frac{\sigma_t^2\,\delta}{2t}\Big)\hat{x}_1, \qquad \text{std} = \sigma_t\sqrt{\delta}, \qquad \sigma_t = 0.5\sqrt{\frac{t}{1-t}}.
$$

결정론적 단계에서는 $$\sigma_t = 0$$이다. $$t = 1$$에서는 0으로 나누지 않도록 $$1-t$$를 0.2로 바꾼다.

### 실제 숫자 {#the-numbers}

청크의 숫자 70개 중 하나, 첫 행동의 첫 이동 값이다. 확률적 단계로 2번이 뽑혔다. 속도는 신경망 대신 식으로 계산했다. 행동이 평균 0.30, 표준편차 0.15인 가우시안일 때의 정확한 flow다.

| 단계 | $$t$$ | $$x_t$$ | $$v$$ | mean | std | 다음 $$x$$ |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 1.0 | 0.8000 | 0.5000 | 0.7000 | 0 | 0.7000 |
| 1 | 0.8 | 0.7000 | 0.4944 | 0.6011 | 0 | 0.6011 |
| **2** | **0.6** | **0.6011** | **0.4820** | **0.4551** | **0.2739** | **0.2908** |
| 3 | 0.4 | 0.2908 | −0.0453 | 0.2998 | 0 | 0.2998 |
| 4 | 0.2 | 0.2998 | −0.0998 | 0.3198 | 0 | 0.3198 |

2번 단계에서 뽑은 난수는 −0.60이고, 다음 값은 $$0.4551 - 0.60 \times 0.2739 = 0.2908$$이다. 최종 행동은 0.3198이다. 노이즈가 없었다면 0.3580이었다. 이 차이가 탐색(exploration)이다.

<figure style="margin: 24px 0;" id="figure-5">
  <img src="{{ '/assets/images/research-notes/ppo-pi05-code-chunk.webp' | relative_url }}" alt="확률적 단계가 있을 때와 없을 때 행동 값 하나가 디노이징 5단계를 지나는 모습, 확률적 단계별로 노이즈 표준편차에 대한 mean의 이동.">
  <figcaption><small><strong>그림 5.</strong> <strong>a</strong> 표의 예시. 빨간 도형은 2번 단계가 값을 뽑는 가우시안이고, 빨간 점이 뽑힌 값이다. <strong>b</strong> 속도가 1만큼 바뀔 때 mean이 움직이는 거리를 노이즈 크기로 나눈 값. 청크를 다시 채점하는 절에서 쓴다.</small></figcaption>
</figure>

이 난수의 로그 확률은 다음과 같다.

$$
-\log 0.2739 - \tfrac{1}{2}\log 2\pi - \tfrac{1}{2}(-0.60)^2 = 1.295 - 0.919 - 0.180 = 0.196.
$$

확률이 아니라 확률 밀도의 로그이므로 양수가 될 수 있다. 이 청크의 숫자 $$10 \times 7$$개를 모두 더하면 **−12.981**이다. 이것이 $$\log \pi_{\theta_{\text{old}}}$$다.

모델은 행동 하나를 숫자 32개로 다루고 LIBERO는 그중 7개를 쓴다. 노이즈는 32개 모두에 들어가지만, 로그 확률에는 앞의 7개만 들어간다.

### 저장하는 것 {#what-is-stored}

| 텐서 | 모양 | 업데이트에서의 쓰임 |
| --- | --- | --- |
| `chains` | [B, 6, 10, 32] | 노이즈부터 행동까지 모든 중간 상태 |
| `denoise_inds` | [B, 5] | 확률적이었던 단계 (여기서는 2) |
| `prev_logprobs` | [B, 10, 7] | $$\log \pi_{\theta_{\text{old}}}$$ |
| `prev_values` | [B, 1] | $$V_{\text{old}}(o_t)$$ |
| 이미지, 토큰 | | 신경망을 다시 실행할 때 쓴다 |

### 실행과 보상 {#execute-and-reward}

시뮬레이터는 새 이미지를 보지 않고 행동 10개를 실행한다. 그다음 `_calc_step_reward`가 보상을 준다.

$$
r = c_r \times (\text{success now} - \text{success before}),
$$

$$c_r$$은 `reward_coef`이고 여기서는 1.0이다. 그래서 보상은 처음 성공하는 순간 한 번만 +1이다. 목표에 가까워졌다고 주는 보상은 없다. 성공하지 못한 에피소드의 보상은 모두 0이다.

## 2단계. 마스크와 advantage {#step-2-mask-and-advantage}

Advantage는 청크마다 한 가지를 묻는다. **이 청크 때문에 성공 가능성이 critic의 예상보다 올라갔는가, 내려갔는가?** 그림 6은 냄비가 하나인 단순한 과제로 이를 보여 준다.

<figure style="margin: 24px 0;" id="figure-6">
  <img src="{{ '/assets/images/research-notes/ppo-pi05-code-episode.webp' | relative_url }}" alt="로봇 만화로 그린 두 에피소드. A에서는 로봇이 냄비를 스토브에 올리고 advantage가 모두 양수다. C에서는 냄비를 놓치고 냄비가 넘어지며 advantage가 모두 음수다.">
  <figcaption><small><strong>그림 6.</strong> 아래 표의 숫자를 쓴 두 에피소드. 파란 막대는 청크를 실행하기 전에 critic이 매긴 가치다. 시뮬레이터 화면이 아니라 설명용 그림이다. C는 청크 1, 3, 5만 그렸다.</small></figcaption>
</figure>

에피소드 A에서 냄비에 다가가자 예상이 0.50에서 0.60으로 올랐다. 좋은 쪽의 놀라움이고, 뒤에 두 번 더 이어지므로 이 청크는 +0.452를 받는다. 에피소드 C에서는 냄비를 놓치자 예상이 0.50에서 0.45로 내려갔고 계속 떨어졌다. 이 청크는 −0.451을 받는다. 두 청크 모두 환경이 준 **보상은 0**이었다. 마지막에 한 번 나오는 보상을 모든 청크의 신호로 바꿔 주는 것이 critic이다.

환경은 에피소드가 성공해도 초기화되지 않는다. 모든 환경이 48청크를 끝까지 실행하고, 첫 성공 이후의 청크는 마스크로 가린다. 표는 청크 5개짜리 짧은 에피소드 3개다. A는 3번 청크에서, B는 5번 청크에서 성공하고, C는 시간이 끝난다.

| | 청크 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- |
| **A** 보상 | 0 | 0 | 1 | | |
| $$V$$ | 0.50 | 0.60 | 0.80 | 마스크 | 마스크 |
| $$A_t$$ | 0.452 | 0.380 | 0.200 | | |
| 정규화 후 | 0.955 | 0.755 | 0.251 | | |
| **B** 보상 | 0 | 0 | 0 | 0 | 1 |
| $$V$$ | 0.50 | 0.40 | 0.50 | 0.60 | 0.90 |
| $$A_t$$ | 0.389 | 0.524 | 0.456 | 0.385 | 0.100 |
| 정규화 후 | 0.780 | 1.158 | 0.968 | 0.769 | −0.029 |
| **C** 보상 | 0 | 0 | 0 | 0 | 0 |
| $$V$$ | 0.50 | 0.45 | 0.30 | 0.20 | 0.10 |
| $$A_t$$ | −0.451 | −0.422 | −0.285 | −0.195 | −0.100 |
| 정규화 후 | −1.570 | −1.488 | −1.107 | −0.854 | −0.588 |

GAE(generalized advantage estimation)는 에피소드를 뒤에서부터 계산한다.

$$
\delta_t = r_t + 0.99\,V_{t+1} - V_t, \qquad A_t = \delta_t + 0.99 \times 0.95\,A_{t+1}.
$$

에피소드 A를 끝에서부터 계산하면 이렇다.

- 3번 청크는 마지막이라 다음 가치가 없다. $$\delta_3 = 1 - 0.80 = 0.200$$이고 $$A_3 = 0.200$$이다.
- 2번 청크: $$\delta_2 = 0.99 \times 0.80 - 0.60 = 0.192$$, $$A_2 = 0.192 + 0.9405 \times 0.200 = 0.380$$.
- 1번 청크: $$\delta_1 = 0.99 \times 0.60 - 0.50 = 0.094$$, $$A_1 = 0.094 + 0.9405 \times 0.380 = 0.452$$.

코드도 한 줄씩 같은 일을 한다. 주석은 로봇이 냄비를 들어 올리는 에피소드 A의 2번 청크다.

```python
for step in reversed(range(T)):
    alive = ~dones[step + 1]  # True: 에피소드가 계속된다
    # 놀라움: 0 + 0.99*0.80 - 0.60 = 0.192
    next_v = values[step + 1] * alive
    delta = rewards[step] + gamma * next_v - values[step]
    # 뒤의 놀라움을 더한다: 0.192 + 0.9405*0.200 = 0.380
    gae = delta + gamma * gae_lambda * alive * gae
    # critic의 목표값: 0.380 + 0.60 = 0.980
    returns[step] = gae + values[step]
advantages = returns - values[:-1]
```

`returns`는 critic의 목표값이다. A에서는 0.952, 0.980, 1.000이다. 그다음 마스크되지 않은 모든 청크에 대해 advantage를 **정규화**한다. 평균을 빼고 표준편차로 나눈다.

두 가지가 중요하다.

- **B의 마지막 청크는 성공한 청크인데도 정규화 후 −0.029다.** Critic이 이미 0.90을 예상했으므로 이 청크가 더한 것은 적다. 공은 예상 결과가 바뀐 청크에 돌아간다.
- **시간 초과는 가치 0으로 끝난 것으로 친다** (`auto_reset: False`). C는 성공 1초 전이었더라도 실패로 처리된다.

## 3단계. 배치 만들기 {#step-3-batches}

[48, 512, …] 모양의 텐서를 24,576행으로 펴고 한 번 섞는다. 이를 2,048행짜리 배치 12개로 나누고, 배치마다 128행짜리 마이크로배치 16개로 나눈다. 4번의 epoch은 같은 배치 12개를 같은 순서로 쓴다. 한 에피소드에서 이웃한 청크들이 서로 다른 배치로 흩어지므로 그래디언트의 상관이 줄어든다.

마스크된 행도 배치에 남는다. Forward 계산은 하지만 손실에는 들어가지 않는다. 모든 에피소드가 절반 지점에서 성공했다면 계산의 절반이 이런 행에 쓰인다.

## 4단계. 같은 청크를 다시 채점하기 {#step-4-score-the-same-chunk-again}

로봇은 이미 그 청크를 해 봤다. 업데이트가 묻는 것은 이것이다. **새 가중치라면 같은 행동을 더 자주 할까, 덜 할까?**

<figure style="margin: 24px 0;" id="figure-7">
  <img src="{{ '/assets/images/research-notes/ppo-pi05-code-ratio.webp' | relative_url }}" alt="저장된 값 0.291이 같은 두 종 모양 곡선. 그 높이는 옛 가중치에서 1.217, 새 가중치에서 1.345다.">
  <figcaption><small><strong>그림 7.</strong> 확률적 단계에서 숫자 70개 중 하나. 왼쪽: 로봇이 옛 가중치의 종 모양 곡선에서 0.291을 뽑았다. 오른쪽: 업데이트가 곡선을 그 값 쪽으로 옮겼다 (새 평균 0.400은 설명을 위해 고른 값). 빨간 선은 저장된 값의 확률 밀도다.</small></figcaption>
</figure>

저장된 숫자 0.291은 그대로 있고, 곡선이 움직인다. 0.291에서의 높이가 1.217에서 1.345로 커졌으므로 $$\rho = 1.345 / 1.217 = 1.106$$이다. 이 값이 10.6% 더 잘 나오게 됐다는 뜻이다. 나쁜 청크라면 곡선이 저장된 값에서 멀어지고 $$\rho$$는 1보다 작아진다. 실제 청크에는 이런 숫자가 70개 있고, 청크의 비율은 70개 비율의 곱이다.

업데이트에서는 샘플링을 하지 않는다. `default_forward`는 `chains`에서 확률적 단계 직전과 직후의 상태를 꺼내, *현재* 신경망이 이 이동에 얼마의 확률을 주는지 계산한다.

```python
x_before = chains[row, denoise_ind]            # 예시에서 0.6011
x_after  = chains[row, denoise_ind + 1]        # 0.2908
v_t = velocity(x_before, t[denoise_ind], kv_cache)  # 현재 가중치
mean, std = sample_mean_var(x_before, v_t, denoise_ind, ...)
logprobs = gaussian_logprob(x_after, mean, std)[:, :10, :7]
```

이 한 단계만 계산하므로, 업데이트에서는 action expert를 5번이 아니라 1번 호출한다.

첫 옵티마이저 스텝 전에는 가중치가 그대로이므로 비율이 1이어야 한다. RLinf의 클래스와 작은 트랜스포머로 시험하면, 저장한 로그 확률과 다시 계산한 로그 확률의 최대 차이는 정확히 0이었다. **PPO를 구현하면 이것부터 확인해야 한다.** 값이 다르면 이미지, 정규화, dropout, 수치 정밀도 중 하나가 롤아웃과 업데이트에서 다르다는 뜻이다.

업데이트를 몇 번 하면 신경망이 예측하는 속도가 조금 달라진다. 예시의 모든 속도가 크기 0.02의 무작위 값만큼 바뀌면 새 로그 확률은 −13.036이고,

$$
\rho = \exp(-13.036 + 12.981) = 0.946.
$$

숫자 70개의 작은 변화가 모여 비율이 5% 바뀐다. 크기가 0.05면 비율은 0.829로, 한계인 0.8에 가깝다.

### 확률적 단계에 따라 비율의 민감도가 다르다 {#the-random-step-decides-how-strongly-the-ratio-reacts}

속도가 $$\Delta v$$만큼 바뀌면 mean은 $$c\,\Delta v$$만큼 움직인다. 비율에 중요한 것은 노이즈 크기에 대한 이 이동의 비, $$\lvert c\rvert/\text{std}$$다.

| 확률적 단계 | $$t$$ | std | $$\lvert c\rvert$$ | $$\lvert c\rvert/\text{std}$$ | 최종 행동의 퍼짐 |
| --- | --- | --- | --- | --- | --- |
| 0 | 1.0 | 0.500 | 0.200 | 0.40 | 0.045 |
| 1 | 0.8 | 0.447 | 0.225 | 0.50 | 0.054 |
| 2 | 0.6 | 0.274 | 0.225 | 0.82 | 0.049 |
| 3 | 0.4 | 0.183 | 0.225 | 1.23 | 0.060 |
| 4 | 0.2 | 0.112 | 0.225 | 2.01 | 0.112 |

마지막 열은 확률적 단계의 노이즈만 바꿨을 때 예시의 최종 행동이 갖는 표준편차다 (샘플 20,000개). 이 열은 예시에 따라 달라진다. 나머지 열은 설정만으로 정해진다.

신경망이 똑같이 변해도, 4번이 확률적 단계였을 때 로그 비율은 0번일 때보다 5배 크게 움직인다. KL divergence는 제곱에 비례하므로 25배다. 4번 단계의 노이즈는 뒤에 디노이징이 없어 행동에 그대로 들어가기도 한다. 그래서 뒤쪽 단계로 채점하는 청크가 먼저 클리핑 한계에 닿는다.

## 5단계. 손실 {#step-5-the-loss}

### Actor {#actor}

옵티마이저는 언제나 손실이 낮아지는 쪽으로 간다. 비탈 위의 공과 같다. PPO는 내리막이 "좋은 청크를 더" 또는 "나쁜 청크를 덜"이 되도록 비탈을 만들고, 청크가 충분히 바뀌면 바닥을 평평하게 한다.

<figure style="margin: 24px 0;" id="figure-8">
  <img src="{{ '/assets/images/research-notes/ppo-pi05-code-actor.webp' | relative_url }}" alt="비율에 따른 actor 손실. 좋은 청크는 비율 1.2까지 손실이 내려가고 그 뒤는 평평하다. 나쁜 청크는 비율 0.8 쪽으로 손실이 내려가고 그 아래는 평평하다.">
  <figcaption><small><strong>그림 8.</strong> 두 청크의 actor 손실을 실제 비례로 그렸다. 왼쪽: 냄비에 다가간 청크(A1). 오른쪽: 냄비를 놓친 청크(C1). 공은 아래 표의 다섯 경우이고, 화살표는 이 청크의 손실이 비율을 미는 방향이다.</small></figcaption>
</figure>

- **좋은 청크.** 공이 오른쪽으로 굴러 청크의 확률이 올라간다. $$\rho = 1.2$$부터는 평평해서 더 밀지 않는다.
- **나쁜 청크.** 공이 왼쪽으로 굴러 청크의 확률이 내려간다. $$\rho = 0.8$$부터는 더 밀지 않는다.
- **한계는 벽이 아니다.** 공이 1.2나 0.8을 넘어갈 수도 있다. 옵티마이저의 한 스텝이 너무 길 수 있고, 다른 청크도 같은 가중치를 움직이기 때문이다.
- **비탈의 가파른 정도가 advantage의 크기다.** 냄비를 놓친 청크(1.570)가 다가간 청크(0.955)보다 세게 민다.
- **왜 멈추는가?** Advantage는 옛 정책으로 잰 값이다. 정책이 멀리 가 버리면 이 측정이 더는 맞지 않으므로, PPO는 먼저 새 에피소드를 모은다.

식으로 쓰면 다음과 같다. 비율은 로그 확률 70개를 더해 청크마다 하나를 얻는다.

$$
L_{\text{actor}} = \max\big(-A\rho,\; -A\,\text{clip}(\rho, 0.8, 1.2)\big).
$$

| 청크 | $$A$$ | $$\rho$$ | $$-A\rho$$ | 클리핑 | 손실 | 그래디언트 |
| --- | --- | --- | --- | --- | --- | --- |
| A1, 조금 변함 | 0.955 | 0.946 | −0.904 | −0.904 | −0.904 | $$\rho$$를 올린다 |
| A1, 이미 확률이 많이 오름 | 0.955 | 1.350 | −1.289 | −1.146 | −1.146 | **0** |
| C1, 조금 변함 | −1.570 | 0.946 | 1.486 | 1.486 | 1.486 | $$\rho$$를 내린다 |
| C1, 이미 확률이 많이 내림 | −1.570 | 0.700 | 1.099 | 1.256 | 1.256 | **0** |
| C1, 반대 방향으로 감 | −1.570 | 1.350 | 2.119 | 1.884 | 2.119 | $$\rho$$를 내린다 |

클리핑은 청크가 이미 *옳은* 방향으로 충분히 움직였을 때만 그래디언트를 없앤다. 마지막 행도 비율이 범위를 벗어났지만 그래디언트는 남는다. 그래서 PPO는 잘못 간 것을 되돌릴 수 있다.

```python
# A1(냄비에 다가감, A = 0.955): 표의 첫째 경우 | 둘째 경우
# 더 잘 나오게 됐나?      -0.055 |  0.300
log_ratio = logprobs - old_logprobs
# 몇 배로?                 0.946 |  1.350
ratio = torch.exp(log_ratio)
# 1.2까지만 센다           0.946 |  1.200
clipped_ratio = torch.clamp(ratio, 0.8, 1.2)
# 그림 8의 비탈           -0.904 | -1.289
slope = -advantages * ratio
# 평평한 부분             -0.904 | -1.146
flat = -advantages * clipped_ratio
# 더 높은 쪽을 쓴다       -0.904 | -1.146
loss = torch.max(slope, flat)
# 마스크되지 않은 청크의 평균
policy_loss = masked_mean(loss, loss_mask)
```

`slope`와 `flat`은 내가 붙인 이름이고, RLinf에서는 `policy_loss1`과 `policy_loss2`다. 마이너스 부호는 옵티마이저가 손실을 *줄이기* 때문에 붙는다. 좋은 청크는 확률이 높아질수록 손실이 낮아져야 한다. 손실의 값 자체에는 큰 의미가 없다. 가중치를 움직이는 것은 기울기뿐이다.

### Critic {#critic}

Critic은 다음에 더 잘 예측하도록 배운다. 에피소드 A의 1번 청크 전에는 0.50이라고 했다. 그런데 에피소드가 성공했고, 목표값은 0.952다. 손실은 예측을 목표 쪽으로 당긴다. 이 iteration에서 예측이 0.2만큼 움직이고 나면 더는 당기지 않는다.

<figure style="margin: 24px 0;" id="figure-9">
  <img src="{{ '/assets/images/research-notes/ppo-pi05-code-critic.webp' | relative_url }}" alt="Critic 가치의 수직선. 옛 가치 0.50, 허용 범위 0.30에서 0.70, 목표 0.952. 예측이 0.56이면 목표 쪽으로 당겨지고 0.80이면 당겨지지 않는다.">
  <figcaption><small><strong>그림 9.</strong> A1의 critic 손실. 공은 가능한 새 예측 두 가지다. 0.56에서는 손실이 아직 오른쪽으로 당긴다. 0.80은 허용 범위를 벗어났으므로 그래디언트가 0이다.</small></figcaption>
</figure>

```python
# 새 예측                    0.56  | 0.80
# 허용 범위 안으로 자른다    0.56  | 0.70
clipped = prev_values + (values - prev_values).clamp(-0.2, 0.2)
# 예측 그대로의 오차         0.077 | 0.011
loss_original = huber_loss(returns - values, 10.0)
# 자른 예측의 오차           0.077 | 0.032
loss_clipped = huber_loss(returns - clipped, 10.0)
# 더 큰 쪽을 쓴다            0.077 | 0.032
value_loss = torch.max(loss_original, loss_clipped)
```

둘째 열에서는 클리핑한 쪽의 손실이 더 크다. 이 손실은 0.80이 아니라 고정된 0.70으로 계산되므로 더는 당기지 않는다.

`huber_delta: 10.0`인 Huber 손실은 여기서 보통의 제곱 오차와 같다. Return이 최대 1이라 오차가 10에 닿을 수 없기 때문이다.

전체 손실은 `actor + critic`이고, 둘의 가중치는 1이다.

## 6단계. 가중치 업데이트 {#step-6-the-weight-update}

마이크로배치 16개의 그래디언트를 누적하고, 그래디언트 norm을 1.0으로 클리핑한 뒤, AdamW가 한 스텝을 간다. 48스텝이 끝나면 cosine 스케줄이 한 칸 나아가고, 새 가중치를 롤아웃 워커로 보낸다.

**$$\pi_{0.5}$$의 일부만 학습한다** (`train_expert_only: True`).

| 부분 | 학습 | 어떤 손실로 | 학습률 |
| --- | --- | --- | --- |
| 이미지 인코더 (SigLIP) | 안 함 | | |
| VLM (Gemma 2B) | 안 함 | | |
| Action expert (Gemma 300M), 행동과 시간 층 | 함 | actor | 5e-6 |
| Value head (선형층 4개) | 함 | critic | 1e-4 |

두 손실이 함께 학습시키는 가중치는 없다. 작은 복제본으로 시험했을 때 critic 손실의 그래디언트는 `value_head`에만 생겼고, actor 손실은 거기에 그래디언트를 만들지 않았다. 나쁜 critic이 action expert를 직접 망가뜨릴 수는 없다. 잘못된 advantage를 통해서만 영향을 준다.

이 구조는 critic도 제한한다. Critic은 고정된 VLM 출력 토큰의 평균, 즉 숫자 2,048개짜리 벡터만 본다. 그 벡터에 냄비를 잡았는지가 드러나지 않으면, 아무리 학습해도 critic은 그 차이를 배울 수 없다.

## 평가 {#evaluation}

평가는 5단계 모두 노이즈가 없는 결정론적 flow로 하고, 에피소드는 500개다. 과제 10개에 초기 상태가 50개씩이다. 따라서 롤아웃 성공률과 평가 성공률은 서로 다른 두 정책을 잰 값이다.

**학습의 초기 상태도 평가에 쓰는 바로 그 500개에서 뽑는다.** `libero_env.py`는 둘 다 LIBERO의 `get_task_init_states`에서 읽는다. 보고된 성공률은 정책이 이 500가지 상황을 얼마나 잘 푸는지를 보여 준다. 새로운 상황에서 어떤지는 알려 주지 않는다. 그것을 보려면 [LIBERO-PRO와 LIBERO-Plus](/notes/ko/libero-benchmarks/)가 필요하다.

## 한 파일로 보는 전체 알고리즘 {#the-whole-algorithm-in-one-file}

아래 스크립트는 이 노트의 모든 단계를 약 130줄에 담았고, CPU에서 약 30초 만에 돈다. 식, 디노이징 5단계, 노이즈 크기, $$\gamma$$, $$\lambda$$, 클리핑 범위, 4번의 epoch은 설정 파일과 같다. 신경망은 작은 MLP이고, 청크는 숫자 2개짜리 행동 4개이며, 학습률은 더 크다. 로봇은 벽의 틈을 지나 목표에 도착해야 하는 점이다.

무작위 입력으로 비교하면 샘플러, 로그 확률, GAE, actor 손실, critic 손실이 RLinf의 함수와 $$2 \times 10^{-6}$$ 이내로 일치하고, 마스크는 똑같다.

<figure style="margin: 24px 0;" id="figure-10">
  <img src="{{ '/assets/images/research-notes/ppo-pi05-code-mini.webp' | relative_url }}" alt="SFT 직후와 PPO 후 점 로봇의 경로, 시드 5개의 60 iteration 성공률, 확률적 단계별 iteration당 KL divergence.">
  <figcaption><small><strong>그림 10.</strong> 한 파일 구현의 결과. <strong>a, b</strong> 시드 0이 같은 출발점 60개에서 노이즈 없이 움직인 경로. <strong>c</strong> 노이즈 없는 에피소드 2,000개의 성공률. 가는 선은 시드, 굵은 선은 평균. <strong>d</strong> 해당 단계가 확률적 단계일 때, 한 iteration 전후 정책 사이의 KL divergence. 점은 시드.</small></figcaption>
</figure>

SFT 정책은 노이즈가 섞인 데모 10개로 학습했고, 에피소드의 67.8%에서 성공한다 (시드 5개 평균, 56.4%에서 89.9%). PPO를 60번 반복한 뒤의 평균은 96.6%다 (94.2%에서 98.6%). 코드와 이어지는 관찰은 세 가지다.

- 첫 옵티마이저 스텝의 비율은 300번의 iteration에서 모두 정확히 1이었다.
- Critic의 explained variance는 첫 iteration에서 −0.03에서 0.01 사이였고, 마지막 10번에서는 평균 0.56이었다. Actor의 첫 업데이트들은 아무것도 모르는 critic의 advantage를 쓴다.
- Iteration당 KL divergence는 0번이 확률적 단계일 때 0.0036, 4번일 때 0.050으로 14배 차이다. 순서는 4단계 절의 표와 같다. 거기서는 모든 단계에서 속도가 똑같이 변할 때 25배인데, 여기서는 그 조건이 정확히 맞지 않는다.

이 장난감 과제는 알고리즘이 설명대로 작동함을 보여 준다. $$\pi_{0.5}$$의 성공률에 대해서는 아무것도 말해 주지 않는다.

<details markdown="1">
<summary><strong>전체 스크립트: <code>ppo_flow_mini.py</code></strong></summary>

```python
"""PPO for a flow-matching policy in one file. Same maths as RLinf's pi0.5 LIBERO run, toy robot instead of a VLA."""
import copy, math, sys
import torch, torch.nn as nn, torch.nn.functional as F

K, NOISE, H, T, D = 5, 0.5, 4, 12, 2          # denoise steps, noise_level, actions per chunk, chunks per episode, action size
GAMMA, LAM, CLIP, VCLIP, HUBER = 0.99, 0.95, 0.2, 0.2, 10.0
ENVS, EPOCHS, BATCH = 512, 4, 1024
ts = torch.linspace(1, 0, K + 1)              # [1.0, 0.8, 0.6, 0.4, 0.2, 0.0]

class Env:
    """A point must pass a gap in a wall (x = 0, |y| < 0.05) and stop within 0.05 of a goal. Reward +1 at first success."""
    def __init__(s, n, g): s.n, s.g = n, g
    def reset(s):
        r = lambda: torch.rand(s.n, generator=s.g) * 1.2 - 0.6
        s.p = torch.stack([torch.full((s.n,), -0.8), r()], 1); s.goal = torch.stack([torch.full((s.n,), 0.8), r()], 1)
        s.done = torch.zeros(s.n, dtype=torch.bool); return s.obs()
    def obs(s): return torch.cat([s.p, s.goal], 1)
    def chunk_step(s, a):                     # a: [n, H, D], normalized actions
        rew = torch.zeros(s.n)
        for h in range(H):
            q = s.p + 0.1 * a[:, h].clamp(-1, 1)
            y0 = s.p[:, 1] + (q[:, 1] - s.p[:, 1]) * (0 - s.p[:, 0]) / (q[:, 0] - s.p[:, 0] + 1e-9)
            hit = (s.p[:, 0] * q[:, 0] < 0) & (y0.abs() > 0.05)
            s.p = torch.where((hit | s.done)[:, None], s.p, q)
            ok = ((s.p - s.goal).norm(dim=1) < 0.05) & ~s.done
            rew += ok.float(); s.done |= ok
        return s.obs(), rew, s.done.clone()

def expert(obs):                              # noisy demonstrator
    p, goal = obs[:, :2], obs[:, 2:]
    way = torch.where(p[:, :1] < 0.02, torch.tensor([[0.06, 0.0]]), goal)
    return ((way - p) / 0.1).clamp(-1, 1)

class Policy(nn.Module):
    def __init__(s, w=128):
        super().__init__()
        s.v = nn.Sequential(nn.Linear(4 + H * D + 2, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU(), nn.Linear(w, H * D))
        s.value_head = nn.Sequential(nn.Linear(4, w), nn.ReLU(), nn.Linear(w, w), nn.ReLU(), nn.Linear(w, 1))
    def velocity(s, obs, x, t): return s.v(torch.cat([obs, x.flatten(1), t[:, None], t[:, None] ** 2], 1)).view(-1, H, D)

def sample_mean_std(x, v, k, noisy):          # k: [B] index of the denoise step
    t, dt = ts[k][:, None, None], 1 / K
    x0, x1 = x - v * t, x + v * (1 - t)       # predicted action, predicted noise
    if not noisy: return x0 * (1 - (t - dt)) + x1 * (t - dt), torch.zeros_like(t)
    sigma = NOISE * torch.sqrt(t / (1 - torch.where(k == 0, ts[1], ts[k])[:, None, None]))
    return x0 * (1 - (t - dt)) + x1 * ((t - dt) - sigma ** 2 * dt / (2 * t)), math.sqrt(dt) * sigma

def logprob(x, m, s): return (-torch.log(s) - 0.5 * math.log(2 * math.pi) - 0.5 * ((x - m) / s) ** 2).sum((1, 2))   # one number per chunk

@torch.no_grad()
def act(pi, obs, g, train):
    B = len(obs); x = torch.randn(B, H, D, generator=g); chain = [x]; j = int(torch.randint(K, (1,), generator=g)); lp = None
    for k in range(K):
        kk = torch.full((B,), k); m, s = sample_mean_std(x, pi.velocity(obs, x, ts[kk]), kk, train and k == j)
        x = m + s * torch.randn(x.shape, generator=g)
        if train and k == j: lp = logprob(x, m, s)
        chain.append(x)
    return x, dict(chain=torch.stack(chain, 1), k=torch.full((B,), j), logp=lp, value=pi.value_head(obs)[:, 0])

def evaluate(pi, n=2000, seed=777):
    g = torch.Generator().manual_seed(seed); env = Env(n, g); o = env.reset()
    for _ in range(T): o, _, done = env.chunk_step(act(pi, o, g, False)[0])
    return done.float().mean().item()

def sft(pi, n_demo, noise, g, steps=1500):
    env = Env(n_demo, g); o = env.reset(); O, A = [], []
    for _ in range(T):
        p, a = env.obs(), []
        sim = copy.copy(env)
        for _ in range(H):
            u = expert(sim.obs()) + noise * torch.randn(n_demo, D, generator=g); a.append(u); sim.p = sim.p + 0.1 * u.clamp(-1, 1)
        a = torch.stack(a, 1); keep = ~env.done; O.append(p[keep]); A.append(a[keep]); env.chunk_step(a)
    O, A = torch.cat(O), torch.cat(A); opt = torch.optim.AdamW(pi.v.parameters(), 1e-3)
    for _ in range(steps):
        i = torch.randint(len(O), (256,), generator=g); n = torch.randn(256, H, D, generator=g); t = torch.rand(256, generator=g)
        x = t[:, None, None] * n + (1 - t[:, None, None]) * A[i]
        loss = F.mse_loss(pi.velocity(O[i], x, t), n - A[i]); opt.zero_grad(); loss.backward(); opt.step()

def gae(r, v, done):                          # r: [T, B]; v, done: [T + 1, B]
    adv, last = torch.zeros_like(r), 0.0
    for t in reversed(range(len(r))):
        nd = (~done[t + 1]).float()
        delta = r[t] + GAMMA * v[t + 1] * nd - v[t]
        last = delta + GAMMA * LAM * nd * last; adv[t] = last
    return adv, adv + v[:-1]

def ppo_iteration(pi, opt, env, g):
    # 1. rollout
    o, buf, R, DONE = env.reset(), [], [], [torch.zeros(ENVS, dtype=torch.bool)]
    for _ in range(T):
        a, info = act(pi, o, g, True); info["obs"] = o
        o, r, d = env.chunk_step(a); buf.append(info); R.append(r); DONE.append(d)
    V = torch.stack([b["value"] for b in buf] + [pi.value_head(o)[:, 0].detach()]); DONE = torch.stack(DONE)
    DONE[-1] = True                           # a timeout is treated as the end, as in the LIBERO config
    # 2. mask, GAE, normalization
    mask = ~DONE[:-1]; adv, ret = gae(torch.stack(R), V, DONE)
    adv = (adv - adv[mask].mean()) / (adv[mask].std() + 1e-5)
    flat = {k: torch.stack([b[k] for b in buf]).flatten(0, 1) for k in buf[0]}
    flat.update(adv=adv.flatten(), ret=ret.flatten(), mask=mask.flatten())
    # 3. several epochs of minibatch updates
    log = {k: [] for k in ("kl", "clip", "ratio_first")}
    order = torch.randperm(T * ENVS, generator=g)
    for ep in range(EPOCHS):
        for i in order.split(BATCH):
            b = {k: x[i] for k, x in flat.items()}; n = torch.arange(len(i)); w = b["mask"].float()
            x, x_next = b["chain"][n, b["k"]], b["chain"][n, b["k"] + 1]
            m, s = sample_mean_std(x, pi.velocity(b["obs"], x, ts[b["k"]]), b["k"], True)
            logratio = logprob(x_next, m, s) - b["logp"]; ratio = logratio.exp()
            pg = torch.max(-b["adv"] * ratio, -b["adv"] * ratio.clamp(1 - CLIP, 1 + CLIP))
            v = pi.value_head(b["obs"])[:, 0]; vc = b["value"] + (v - b["value"]).clamp(-VCLIP, VCLIP)
            hub = lambda e: F.huber_loss(e, torch.zeros_like(e), delta=HUBER, reduction="none")
            vl = torch.max(hub(b["ret"] - v), hub(b["ret"] - vc))
            loss = ((pg + vl) * w).sum() / w.sum()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(pi.parameters(), 1.0); opt.step()
            with torch.no_grad():
                if not log["ratio_first"]: log["ratio_first"].append((ratio - 1).abs().max().item())
                log["kl"].append(((-logratio) * w).sum().item() / w.sum().item()); log["clip"].append(((-b["adv"] * ratio < -b["adv"] * ratio.clamp(1 - CLIP, 1 + CLIP)) * w).sum().item() / w.sum().item())
    rv = flat["ret"][flat["mask"]]; ev = 1 - (rv - flat["value"][flat["mask"]]).var() / (rv.var() + 1e-8)
    return dict(train=torch.stack(R).sum(0).mean().item(), ev=ev.item(), kl=log["kl"][-1], clip=sum(log["clip"]) / len(log["clip"]), first=log["ratio_first"][0])

def train(seed=0, iters=60, n_demo=10, noise=0.5, lr=1e-4, vlr=1e-3, verbose=True):
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed); pi = Policy(); sft(pi, n_demo, noise, g); hist = [dict(it=0, eval=evaluate(pi))]
    opt = torch.optim.AdamW([dict(params=pi.v.parameters(), lr=lr), dict(params=pi.value_head.parameters(), lr=vlr)], betas=(0.9, 0.95), weight_decay=0.01)
    env = Env(ENVS, g)
    for it in range(1, iters + 1):
        m = ppo_iteration(pi, opt, env, g); m.update(it=it, eval=evaluate(pi)); hist.append(m)
        if verbose and it % 10 == 0: print(it, {k: round(v, 3) for k, v in m.items()}, flush=True)
    return pi, hist

if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    _, h = train(seed); print("SFT %.3f -> PPO %.3f" % (h[0]["eval"], h[-1]["eval"]))
```

</details>

## 로그 읽는 법 {#reading-the-log}

| 지표 | 뜻 | 볼 것 |
| --- | --- | --- |
| `actor/ratio` | 비율의 평균 | 1에 가까워야 한다. 로그는 48스텝 전체의 평균이므로, 정확히 1인지 보려면 첫 스텝을 따로 출력한다 |
| `actor/approx_kl` | $$\log\pi_{\text{old}} - \log\pi_\theta$$의 평균 | 갑자기 뛰면 업데이트가 너무 컸다 |
| `actor/clip_fraction` | 클리핑으로 그래디언트가 사라진 청크의 비율 | 0에 가까우면 학습률이 작다. 크면 마지막 epoch이 대부분 낭비된다 |
| `critic/explained_variance` | Return의 분산 중 $$V$$가 설명하는 비율 | 0 근처나 음수면 advantage가 대부분 잡음이다 |
| `critic/value_clip_ratio` | 0.2 넘게 움직인 가치의 비율 | 크면 critic이 아직 따라가는 중이다 |

RLinf는 클리핑한 손실이 더 클 때만 클리핑된 청크로 센다. 다른 PPO 코드는 $$\lvert\rho - 1\rvert > 0.2$$인 청크를 모두 세는 경우가 많으므로 두 값은 비교할 수 없다.

## 코드에서 놓치기 쉬운 점 {#details-in-the-code-that-are-easy-to-miss}

1. **한 번 호출할 때 확률적 단계는 하나다.** `random.randint`를 한 번만 부르므로 한 호출 안의 모든 환경이 같은 단계를 쓴다. 한 호출 안에서는 비율의 민감도가 같고, 호출끼리는 다르다.
2. **섞는 순서가 매 iteration 같다.** 난수 생성기를 매번 `seed + rank`로 새로 만들기 때문에 24,576개 자리의 순열은 바뀌지 않는다. 그 자리에 들어가는 데이터는 새것이다.
3. **유효한 행이 적은 마이크로배치도 가득 찬 것과 같은 무게를 갖는다.** 손실은 마이크로배치마다 유효한 행으로 평균하고, 그다음 모든 마이크로배치에 같은 가중치를 준다. 코드 주석은 이 결과를 global batch의 평균이라고 부른다. 정확히 그렇게 되는 것은 모든 마이크로배치의 유효한 행 수가 같을 때뿐이다.
4. **학습률은 iteration을 따라 변한다.** 옵티마이저 스텝이 아니라 iteration 1,000번에 걸쳐 5e-6에서 그 10%까지 cosine으로 내려간다.
5. **`critic_warmup_steps`가 0이다.** Value head는 무작위 가중치에서 시작하고, actor는 첫 iteration부터 그 advantage로 학습한다. 처음에 critic만 학습시키는 이 설정은 코드에 있다.
6. **설정 파일과 논문이 다르다.** Long 설정은 최대 iteration 수가 500이 아니라 1,000인 것을 빼면 논문의 Table 11과 같다. LIBERO-Object는 에피소드 길이가 설정 파일에서 240스텝, 논문에서 320스텝이다. LIBERO-Goal은 update epoch이 설정 파일에서 4번, 논문에서 3번이다.

## RL 전 SFT에 주는 의미 {#what-this-means-for-sft-before-rl}

- **PPO는 정책이 시도한 것만 강화할 수 있다.** 보상이 성공할 때만 있으므로, SFT 정책이 한 번도 풀지 못하는 과제에서는 advantage에 성공 신호가 없다. SFT가 무엇을 덮는지가 어떤 과제가 나아질 수 있는지를 정한다.
- **탐색은 작고 국소적이다.** 확률적 단계 하나는 최종 행동을 원래 퍼짐의 일부만큼만 움직인다. 이 PPO는 SFT 정책의 행동을 다듬는다. 새로운 전략을 찾을 가능성은 낮다.
- **VLM은 SFT 이후 고정된다.** Actor와 critic 모두 그 특징을 그대로 쓴다. 특징이 나쁜 체크포인트는 이 PPO 설정으로 고칠 수 없다.
- **성공률만 비교해서는 부족하다.** 성공률이 같은 두 SFT 체크포인트도, 한 번이라도 풀어 내는 초기 상태의 수는 다를 수 있다. [Beyond Validation Loss](/notes/ko/beyond-validation-loss/)와 [The Right Checkpoint](/notes/ko/right-checkpoint/)가 이를 다룬다.

이것은 코드에서 끌어낸 결론이고, LIBERO에서 잰 결과가 아니다.

## 이 노트가 확인하지 않은 것 {#what-this-note-did-not-check}

- 실제 $$\pi_{0.5}$$로 PPO를 돌리지 않았다. 텐서 모양, 비율 1, 그래디언트 경로는 RLinf의 `Pi0RL` 클래스에 너비 64인 4층 트랜스포머와 한 층짜리 이미지 인코더를 넣어 시험했다. 전체 가중치로 하는 RLinf의 수치 불변성 테스트는 반복하지 않았다.
- 예시의 속도는 학습된 신경망이 아니라 식에서 나왔다. 크기 0.02와 0.05의 변화는 고른 값이고, 잰 값이 아니다.
- 에피소드 3개의 가치 $$V$$는 계산을 보여 주려고 정한 값이다. 로봇 그림은 이렇게 정한 에피소드를 그린 것이다. 그림 3과 7의 새 평균도 고른 값이다.
- 분산 처리 부분(Ray, FSDP, 가중치 동기화)은 읽기만 하고 실행하지 않았다.
- 다른 커밋은 다를 수 있다. RLinf는 빠르게 바뀐다.

## 참고 문헌과 재현 {#references-and-reproducibility}

- 코드 읽기: RLinf 커밋 `6bdb3a99864dc93bb5076e5167118ca78e97d066`, "한 iteration" 절의 표에 있는 파일.
- 계산한 숫자: 이 커밋의 `sample_mean_var`, `gaussian_logprob`, `compute_trajectory_loss_mask`, `calculate_adv_and_returns`, `compute_ppo_actor_loss`, `compute_ppo_critic_loss`. CPU에서 PyTorch 2.6으로 실행했다.
- 한 파일 구현: `ppo_flow_mini.py`, PyTorch만 쓴다.
- Chen et al., *$$\pi_{\texttt{RL}}$$*, [arXiv:2510.25889](https://arxiv.org/abs/2510.25889). Schulman et al., *PPO*, [arXiv:1707.06347](https://arxiv.org/abs/1707.06347). Schulman et al., *GAE*, [arXiv:1506.02438](https://arxiv.org/abs/1506.02438).
- Physical Intelligence et al., *$$\pi_{0.5}$$: a Vision-Language-Action Model with Open-World Generalization*, [arXiv:2504.16054](https://arxiv.org/abs/2504.16054). Liu et al., *LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning*, [arXiv:2306.03310](https://arxiv.org/abs/2306.03310).
- 그래프의 스타일과 팔레트는 [figures4papers](https://github.com/ChenLiu-1996/figures4papers)를 따랐다 (CC BY-NC 4.0). 그리는 코드는 새로 썼다.
