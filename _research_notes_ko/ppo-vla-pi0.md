---
layout: research-notes
title: "VLA 정책을 위한 PPO: π₀와 π₀.₅의 SFT와 RL"
math_title: 'VLA 정책을 위한 PPO: $\pi_0$와 $\pi_{0.5}$의 SFT와 RL'
subtitle: "Flow matching 정책이 확률비를 얻는 방법. 식부터 RLinf 코드까지"
note_authors:
  - name: "Jeonghyeon Kim"
    url: "https://ma-kjh.github.io/"
date: 2026-12-27
kind: "연구 노트"
topic: "VLA"
math: true
summary: "SFT를 마친 flow matching VLA를 PPO로 파인튜닝하는 방법. 로그 확률, advantage, 클리핑한 확률비, critic, 설정을 RLinf 코드로 확인했다."
tags: ["VLA", "PPO", "Reinforcement Learning", "Flow Matching", "RLinf"]
lang: ko
translation_of: /notes/ppo-vla-pi0/
permalink: /notes/ko/ppo-vla-pi0/
---
VLA(vision-language-action) 정책 $$\pi_\theta$$는 카메라 이미지, 언어 지시문, 로봇 상태를 입력으로 받아 로봇 행동 $$H$$개의 묶음(action chunk)을 출력한다. **SFT + RL**은 이를 두 단계로 학습한다. SFT(supervised fine-tuning)는 정책을 데모에 맞춘다. 그다음 RL(reinforcement learning)은 정책이 환경에서 얻는 기대 누적 보상이 커지도록 가중치를 바꾼다.

$$
A_t = a_{t:t+H-1} \sim \pi_\theta(\,\cdot \mid o_t, \ell\,), \qquad
J(\theta) = \mathbb{E}_{\pi_\theta}\Big[\sum_{t} \gamma^{t} R_t\Big].
$$

- $$o_t$$: 관측. 카메라 이미지와 로봇 상태 $$q_t$$. $$\ell$$: 언어 지시문
- $$A_t$$: action chunk. 로봇은 앞의 행동 $$H' \le H$$개를 실행한 뒤 다시 관측한다
- $$t$$: 정책을 부른 순서. $$t$$의 한 스텝이 chunk 하나다
- $$R_t$$: chunk $$t$$를 실행하는 동안 환경에서 받은 보상의 합
- $$\gamma$$: 할인율

PPO(Proximal Policy Optimization)는 두 번째 단계에 쓰는 알고리즘 중 하나다. PPO에는 뽑은 행동의 확률이 필요하다. 그런데 $$\pi_0$$와 $$\pi_{0.5}$$는 flow matching으로 행동을 생성하므로 이 확률을 바로 주지 않는다. 이 노트는 먼저 PPO를 설명하고, $$\pi_\texttt{RL}$$이 어떻게 $$\pi_0$$와 $$\pi_{0.5}$$에 PPO를 적용하는지 설명한다. 구현체인 RLinf의 코드를 커밋 `6bdb3a9`에서 읽고, 샘플러와 손실 함수를 작은 문제에서 실행했다. $$\pi_0$$ 자체를 학습하지는 않았다.

모델은 [$$\pi_0$$와 $$\pi_{0.5}$$: 논문에서 OpenPI 코드까지](/notes/ko/pi0-pi05-openpi/)에, SFT 단계는 [$$\pi_{0.5}$$를 LIBERO에 어떻게 파인튜닝하는가](/notes/ko/pi05-libero-sft/)에 있다.

## 출처 {#sources}

| 주제 | 출처 |
| --- | --- |
| PPO | Schulman et al., *Proximal Policy Optimization Algorithms*, 2017. [논문](https://arxiv.org/abs/1707.06347) |
| Advantage 추정 | Schulman et al., *High-Dimensional Continuous Control Using Generalized Advantage Estimation*, 2015. [논문](https://arxiv.org/abs/1506.02438) |
| 정책 | Black et al., $$\pi_0$$: *A Vision-Language-Action Flow Model for General Robot Control*, 2024. [논문](https://arxiv.org/abs/2410.24164) · [코드](https://github.com/Physical-Intelligence/openpi) |
| $$\pi_0$$와 $$\pi_{0.5}$$의 PPO | Chen et al., $$\pi_\texttt{RL}$$: *Online RL Fine-tuning for Flow-based Vision-Language-Action Models*, 2025. [논문](https://arxiv.org/abs/2510.25889) (v3) · [코드](https://github.com/RLinf/RLinf) |
| Flow-Noise | Zhang et al., *ReinFlow: Fine-tuning Flow Matching Policy with Online Reinforcement Learning*, 2025. [논문](https://arxiv.org/abs/2505.22094) · [코드](https://github.com/ReinFlow/ReinFlow) |
| Flow-SDE | Liu et al., *Flow-GRPO: Training Flow Matching Models via Online RL*, 2025. [논문](https://arxiv.org/abs/2505.05470) |

## 두 단계 {#the-two-stages}

<figure style="margin: 24px 0;" id="figure-1">
  <img src="{{ '/assets/images/research-notes/ppo-vla-overview.webp' | relative_url }}" alt="데모로 하는 SFT가 초기 가중치를 주고, PPO가 롤아웃과 업데이트를 번갈아 한다">
  <figcaption><small><strong>그림 1.</strong> SFT가 초기 가중치를 준다. 그다음 PPO는 현재 정책으로 하는 롤아웃과, 모은 데이터로 하는 업데이트를 번갈아 한다. 이미지는 LIBERO 예시다.</small></figcaption>
</figure>

| | SFT | PPO |
| --- | --- | --- |
| 데이터 | 고정된 데모 | 현재 정책의 롤아웃. 반복마다 새로 모음 |
| 신호 | 관측마다 전문가의 행동 | 보상. 예: 과제에 성공하면 1 |
| 손실 | Flow matching 손실 | 클리핑한 정책 목적 함수와 가치 손실 |
| 시뮬레이터나 로봇 | 필요 없음 | 학습 중에 필요 |
| 실패에서 배울 수 있는가 | 아니요 | 예. 음수 advantage로 배운다 |

**SFT.** 데모의 chunk $$A$$, 노이즈 $$\epsilon \sim \mathcal{N}(0,I)$$, flow 시간 $$\tau \in [0,1]$$에 대해 $$\pi_0$$는 다음을 최소화한다.

$$
\mathcal{L}_{\text{SFT}}(\theta) = \mathbb{E}_{\tau,\epsilon}\big\| v_\theta(A^\tau, \tau, o_t, \ell) - (A-\epsilon) \big\|^2, \qquad A^\tau = \tau A + (1-\tau)\epsilon .
$$

여기서 $$\tau=0$$이 노이즈, $$\tau=1$$이 행동이다. 이 손실은 데이터에 있는 행동에 대해서만 정의된다. 두 행동 중 어느 쪽이 성공으로 이어지는지는 알려 주지 않는다.

<figure style="margin: 24px 0;" id="figure-2">
  <img src="{{ '/assets/images/research-notes/ppo-vla-sft.webp' | relative_url }}" alt="pi0.5 아키텍처에서 본 SFT. 카메라 이미지와 지시문은 SigLIP과 VLM으로, 노이즈가 섞인 행동은 action expert로 들어가고, 손실의 그래디언트는 세 부분 모두로 흐른다.">
  <figcaption><small><strong>그림 2.</strong> $\pi_{0.5}$의 SFT 학습 예시 하나. 이미지는 LIBERO 데모에서 가져왔다. 18개 층을 상자 4개로 줄여 그렸다. 숫자는 청크의 값 하나이고, 설명을 위해 고른 것이다.</small></figcaption>
</figure>

그림 2는 학습 예시 하나를 따라간다.

1. 데모에서 이미지 2장, 지시문, 전문가 행동 $$A = 0.30$$을 가져온다.
2. 노이즈 $$\epsilon = 0.80$$과 flow 시간 $$\tau = 0.4$$를 뽑아 섞는다. $$A^\tau = 0.4 \times 0.30 + 0.6 \times 0.80 = 0.60$$.
3. 이미지는 SigLIP을 거쳐 지시문과 함께 VLM에 들어간다. 노이즈가 섞인 행동은 action expert에 들어간다. Expert는 층마다 attention으로 VLM의 key와 value를 읽는다.
4. Expert가 속도 $$v_\theta = -0.482$$를 예측한다. 목표는 $$A - \epsilon = -0.50$$이므로 손실은 $$(-0.482 + 0.50)^2 = 0.0003$$이다.
5. 그래디언트는 expert를 지나고, attention을 거쳐 VLM으로, 다시 SigLIP으로 흐른다.

SFT에서는 denoising 스텝을 돌리지 않는다. 예시마다 flow 시간 하나를 뽑아 한 번만 예측한다.

**SFT에서 학습하는 부분.** 전부다. LIBERO용 OpenPI 공식 설정은 전체 파인튜닝이다. RLinf의 모델 클래스에 작은 트랜스포머를 넣어 그래디언트 경로를 확인했다. 고정된 가중치는 없었고, SigLIP, VLM, expert가 모두 그래디언트를 받았다. 예외는 VLM 마지막 층의 일부였다. Expert가 그 출력을 읽지 않기 때문이다.

**SFT가 먼저인 이유.** 성공했을 때만 보상을 주면, 한 번도 성공하지 못하는 정책은 보상을 0만 받는다. PPO가 강화할 것이 없다. $$\pi_\texttt{RL}$$ 논문은 LIBERO에서 이를 언급한다. 40개 과제 모두의 성공률이 0보다 크려면 데모가 최소 40개 필요했다.

### SFT에서 PPO로 {#from-sft-to-ppo}

<figure style="margin: 24px 0;" id="figure-3">
  <img src="{{ '/assets/images/research-notes/ppo-vla-rl-arch.webp' | relative_url }}" alt="같은 아키텍처에서 본 PPO. SigLIP과 VLM은 고정하고, action expert와 새 value head를 학습한다. 로봇은 행동을 시뮬레이터에서 실행한다.">
  <figcaption><small><strong>그림 3.</strong> LIBERO 설정으로 하는 $\pi_{0.5}$의 PPO. 빨간 상자는 손실이고, 빨간 화살표는 각 손실이 학습시키는 유일한 부분을 가리킨다. 이미지는 LIBERO 데모에서 가져왔고 시뮬레이터를 나타낸다.</small></figcaption>
</figure>

SFT가 끝난 가중치가 첫 $$\pi_{\theta_\text{old}}$$다. 세 가지가 달라진다.

- **고정하는 부분.** SigLIP과 VLM은 SFT의 가중치를 그대로 쓴다. Action expert만 계속 학습한다.
- **새 value head.** 무작위 가중치에서 시작해 PPO를 하는 동안 $$V(o_t)$$를 배운다.
- **데이터.** 로봇이 자기 행동을 시뮬레이터에서 실행한다. 롤아웃은 청크마다 관측, 청크, 보상, $$V(o_t)$$, $$\log \pi_{\theta_\text{old}}$$를 저장한다.

$$\log \pi_{\theta_\text{old}}$$는 행동을 만드는 순간에 계산한다. Denoising 스텝 중 하나에서 크기를 아는 가우시안 노이즈를 더하고, 그때 뽑힌 값의 밀도를 저장한다. 이것이 왜 필요한지는 아래 로그 확률 절에서 설명하고, [코드 노트](/notes/ko/ppo-pi05-code/#why-ppo-needs-a-probability)에서 숫자로 따라간다.

## PPO {#ppo}

PPO의 한 반복은 네 단계다.

1. **Rollout.** 현재 정책 $$\pi_{\theta_\text{old}}$$를 실행하고 관측, 행동, 보상, $$\log \pi_{\theta_\text{old}}$$, 가치 $$V(o_t)$$를 저장한다.
2. **Advantage.** 각 chunk가 정책의 평균적인 행동보다 얼마나 좋았는지 추정한다.
3. **Update.** 저장한 데이터와 클리핑한 목적 함수로 그래디언트 스텝을 여러 번 한다.
4. **Discard.** $$\theta_\text{old}$$를 $$\theta$$로 바꾸고 새 데이터를 모은다.

### Advantage {#advantage}

critic $$V(o_t)$$는 관측 $$o_t$$ 이후의 할인된 누적 보상을 예측한다. TD(temporal-difference) 오차는 이 예측을 실제로 관측한 한 스텝과 비교한다. GAE(generalized advantage estimation)는 이 오차들을 더한다.

$$
\delta_t = R_t + \gamma V(o_{t+1}) - V(o_t), \qquad
\hat{A}_t = \sum_{k \ge 0} (\gamma\lambda)^k\, \delta_{t+k}.
$$

에피소드가 끝난 뒤에는 $$V$$와 이후의 항이 모두 0이다. $$\lambda=0$$이면 한 스텝만 쓰므로 critic에 크게 의존한다. $$\lambda=1$$이면 관측한 누적 보상 전체를 쓰므로 분산이 커진다. $$\hat{A}_t$$는 스칼라인 advantage이고, $$A_t$$는 action chunk다.

다음은 지어낸 값으로 만든 예시다. chunk 4개로 성공한 에피소드를 RLinf의 GAE 함수로 계산했다. $$\gamma=0.99$$, $$\lambda=0.95$$다.

| Chunk $$t$$ | $$R_t$$ | $$V(o_t)$$ | $$\delta_t$$ | $$\hat{A}_t$$ | Critic의 목표, $$\hat{A}_t + V(o_t)$$ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0.50 | 0.094 | 0.422 | 0.922 |
| 1 | 0 | 0.60 | −0.056 | 0.349 | 0.949 |
| 2 | 0 | 0.55 | 0.242 | 0.430 | 0.980 |
| 3 | 1 | 0.80 | 0.200 | 0.200 | 1.000 |

보상은 마지막 chunk만 받지만 네 chunk의 advantage가 모두 양수다. 에피소드 끝의 성공이 이렇게 앞의 chunk까지 전달된다. 그다음 RLinf는 배치 전체에서 advantage를 평균 0, 표준편차 1로 정규화한다. 그래서 성공한 에피소드의 chunk도 음수 advantage를 받을 수 있다.

### 클리핑한 목적 함수 {#clipped-objective}

데이터는 $$\pi_{\theta_\text{old}}$$에서 나왔지만 그래디언트 스텝은 $$\theta$$를 바꾼다. 확률비(probability ratio)가 이 차이를 보정한다.

$$
\rho_t(\theta) = \frac{\pi_\theta(A_t \mid o_t, \ell)}{\pi_{\theta_\text{old}}(A_t \mid o_t, \ell)}
= \exp\!\big(\log\pi_\theta - \log\pi_{\theta_\text{old}}\big).
$$

PPO는 클리핑한 목적 함수를 최대화한다.

$$
J_{\text{PPO}}(\theta) = \mathbb{E}_t\Big[\min\big(\rho_t \hat{A}_t,\ \text{clip}(\rho_t,\, 1-\varepsilon,\, 1+\varepsilon)\,\hat{A}_t\big)\Big], \qquad \varepsilon = 0.2 .
$$

<figure style="margin: 24px 0;" id="figure-4">
  <img src="{{ '/assets/images/research-notes/ppo-vla-clip.webp' | relative_url }}" alt="양수와 음수 advantage에서 클리핑한 목적 함수, 그리고 행동 평균의 이동에 따른 클리핑 비율">
  <figcaption><small><strong>그림 4.</strong> (a) 샘플 하나의 목적 함수. 회색 띠는 $[1-\varepsilon, 1+\varepsilon]$이다. (b) $\sigma$가 고정된 가우시안 정책의 평균이 $D$개 차원에서 각각 $\Delta\mu/\sigma$만큼 움직일 때, 확률비가 띠를 벗어나는 샘플의 비율. 아래 식으로 계산했다.</small></figcaption>
</figure>

- $$\hat{A}_t > 0$$: $$\rho_t = 1.2$$가 될 때까지 chunk의 확률을 높인다. 그 뒤로는 이 샘플의 그래디언트가 0이다.
- $$\hat{A}_t < 0$$: $$\rho_t = 0.8$$이 될 때까지 확률을 낮춘다.
- 확률비가 잘못된 방향으로 움직였다면, 예를 들어 $$\hat{A}_t < 0$$인데 $$\rho_t > 1.2$$라면, 그래디언트가 남아서 되돌린다.

**Action chunk에서는 확률비가 매우 민감하다.** $$\sigma$$가 고정된 가우시안의 평균이 $$D$$개 차원에서 각각 $$e = \Delta\mu/\sigma$$만큼 움직인다고 하자. 이전 정책의 샘플에 대해 다음이 성립한다.

$$
\log\rho \sim \mathcal{N}\big(-\tfrac{1}{2}De^2,\ De^2\big).
$$

실행하는 스텝이 10개, 행동이 7차원이면 $$D = 70$$이다. 차원마다 $$0.015\,\sigma$$만 움직여도 샘플의 10%가 띠를 벗어나고, $$0.036\,\sigma$$면 50%가 벗어난다. 논문의 결과가 아니라 내 계산이다. 정책의 학습률이 $$5 \times 10^{-6}$$으로 작은 이유가 아마 이것일 것이다.

## 문제: flow 정책의 로그 확률 {#the-problem-log-likelihood-of-a-flow-policy}

이산 행동 토큰을 쓰는 자기회귀 VLA는 softmax로 $$\log\pi_\theta$$를 준다. 가우시안 정책은 식으로 준다. $$\pi_0$$는 둘 다 아니다. $$A^0 \sim \mathcal{N}(0,I)$$를 뽑고 상미분방정식(ODE)을 오일러 $$K$$스텝으로 적분한다.

$$
A^{\tau+\delta} = A^\tau + \delta\, v_\theta(A^\tau, \tau, o_t, \ell), \qquad \delta = 1/K .
$$

PPO에는 두 가지 문제가 생긴다.

- **쓸 수 있는 확률이 없다.** $$A^1$$의 밀도를 구하려면 속도장의 발산(divergence)을 $$\tau$$에 대해 적분해야 한다. $$\pi_\texttt{RL}$$ 논문은 스텝이 적으면 이 추정이 부정확하다고 지적한다.
- **적분하는 동안 탐색이 없다.** 무작위성은 $$A^0$$에만 있다. $$A^0$$가 정해지면 chunk도 정해진다.

**해결책:** 학습하는 동안 적분 과정에 가우시안 노이즈를 더한다. 그러면 노이즈가 있는 각 스텝은 밀도를 아는 가우시안 전이가 된다.

$$
A^{\tau+\delta} \sim \mathcal{N}\big(\mu_\theta(A^\tau, \tau, o_t, \ell),\ \Sigma\big).
$$

PPO는 최종 chunk의 확률 대신 이 전이의 확률을 쓴다. 평가할 때는 노이즈를 빼므로 정책은 다시 보통의 결정론적 flow가 된다.

## 노이즈를 더하는 두 방법 {#two-ways-to-add-noise}

| | Flow-SDE | Flow-Noise |
| --- | --- | --- |
| 노이즈 크기 | 매개변수 $$a$$ 하나로 정해진 스케줄 | 작은 네트워크 $$\sigma_{\theta'}$$로 학습 |
| 한 스텝의 평균 | ODE 스텝에 보정을 더한 것 | ODE 스텝 |
| chunk당 노이즈가 있는 스텝 | 무작위로 고른 하나 | $$K$$개 전부 |
| 사용하는 확률 | 그 전이 하나 | 전체 시퀀스의 결합 확률 |
| 엔트로피 보너스 | 0 | 0.005 |
| 학습 후 | 노이즈 제거 | 노이즈 네트워크를 버림 |

### Flow-Noise {#flow-noise}

평균은 오일러 스텝이고, 표준편차는 네트워크가 준다.

$$
\mu = A^\tau + \delta\, v_\theta, \qquad \Sigma = \text{diag}(\sigma_{\theta'}^2),
$$

$$
\log\pi(A^0,\dots,A^1 \mid o) = \log\mathcal{N}(A^0; 0, I) + \sum_{k=0}^{K-1} \log\pi(A^{\tau_{k+1}} \mid A^{\tau_k}, o).
$$

RLinf에서 이 네트워크는 action expert의 특징을 입력으로 받는 MLP이며 은닉층이 두 개(128, 64 유닛)다. 출력은 정해진 표준편차 범위로 제한한다. LIBERO의 $$\pi_0$$에서는 $$[0.08, 0.16]$$이다.

### Flow-SDE {#flow-sde}

확률미분방정식(SDE)은 score $$\nabla\log q_\tau$$로 drift를 보정하면 ODE와 같은 주변 분포를 가질 수 있다. $$\pi_0$$의 시간 규약에서 score는 $$-\hat\epsilon/(1-\tau)$$이고, $$\hat\epsilon = A^\tau - \tau v_\theta$$는 예측한 노이즈다. 이산 스텝 하나는 다음과 같다.

$$
\mu = A^\tau + \delta\Big[v_\theta - \frac{\sigma_\tau^2}{2(1-\tau)}\,\hat\epsilon\Big], \qquad
\Sigma = \sigma_\tau^2\,\delta\, I, \qquad
\sigma_\tau = a\sqrt{\frac{1-\tau}{\tau}} .
$$

$$\tau = 0$$에서 스케줄은 무한대가 된다. 코드는 그 자리에 $$\sigma_0 = a\sqrt{K}$$를 쓴다. $$K = 3, 4, 5, 10$$과 $$a = 0.3, 0.5$$에서 이 식을 RLinf의 샘플러와 비교했고, 모든 스텝에서 일치했다.

<figure style="margin: 24px 0;" id="figure-5">
  <img src="{{ '/assets/images/research-notes/ppo-vla-noise.webp' | relative_url }}" alt="스텝별로 주입한 노이즈의 표준편차와, 1차원 실험에서 생성한 샘플의 분포">
  <figcaption><small><strong>그림 5.</strong> (a) $K=4$, $a=0.5$일 때 주입한 노이즈의 표준편차 $\sigma_\tau\sqrt{\delta}$. 정규화한 행동 단위다. (b) 정확한 속도장을 쓰고 200스텝 모두에 노이즈를 넣은 1차원 실험. RLinf의 샘플러는 데이터 분포를 재현한다. 논문의 식 (9)는 변수를 논문의 정의대로 읽으면 재현하지 못한다.</small></figcaption>
</figure>

**논문의 불일치.** 논문은 $$\tau = 1$$을 행동으로, $$v = A - \epsilon$$으로 정의한다. 그런데 식 (8)과 (9)는 보정항 $$+\frac{\sigma_\tau^2}{2\tau}\big(A^\tau + (1-\tau)v^\tau\big)$$과 $$\sigma_\tau = a\sqrt{\tau/(1-\tau)}$$를 쓴다. 이 식들은 시간 1이 노이즈이고 속도의 부호가 반대인 Flow-GRPO의 규약과 맞는다. 논문 자체의 정의로는 분포가 보존되지 않는다(그림 5b). 코드는 규약을 올바르게 처리하므로, 이는 버전 3의 본문에 대한 문제이고 보고된 결과의 문제는 아니다. 이 방법을 다시 구현할 때는 코드의 식을 따른다.

### 어느 스텝에 노이즈를 넣는가 {#which-step-gets-the-noise}

<figure style="margin: 24px 0;" id="figure-6">
  <img src="{{ '/assets/images/research-notes/ppo-vla-chain.webp' | relative_url }}" alt="노이즈가 있는 스텝 하나를 포함한 denoising 네 스텝. 그 스텝의 가우시안 로그 확률을 PPO가 쓴다">
  <figcaption><small><strong>그림 6.</strong> $\pi_0$의 chunk 하나에 대한 Flow-SDE. 한 스텝만 확률적이고 나머지는 ODE 스텝이다. 그 스텝의 로그 확률을 실행한 행동에 대해 더한다.</small></figcaption>
</figure>

모든 스텝에 노이즈를 넣으면 denoising 스텝마다 별개의 결정이 되어 horizon이 $$K$$배로 늘어난다. $$\pi_\texttt{RL}$$은 대신 chunk마다 스텝 $$k$$ 하나를 무작위로 고른다(하이브리드 ODE-SDE 샘플링). 그러면 업데이트할 때 샘플마다 action expert를 $$K$$번이 아니라 한 번만 계산한다. 논문은 LIBERO-Goal에서 업데이트 한 번에 하이브리드 방식은 428.6초, 완전한 2층 방식은 814.2초가 걸린다고 보고한다.

롤아웃에서 얻은 $$A^{\tau_k}$$와 $$A^{\tau_{k+1}}$$로 로그 확률을 계산한다.

$$
\log\pi_\theta = \sum_{j=0}^{H'-1}\sum_{d=1}^{7} \log\mathcal{N}\big(A^{\tau_{k+1}}_{j,d};\ \mu_{\theta,j,d}(A^{\tau_k}),\ \sigma_k^2\,\delta\big).
$$

모델은 $$\pi_0$$에서 값 $$50 \times 32$$개를 예측하지만, 로봇이 실행하는 $$H' \times 7$$개만 합에 들어간다. 코드는 모든 값에 노이즈를 더한다. 쓰지 않는 값도 이후 denoising 스텝을 거쳐 실행되는 값에 영향을 줄 수 있다. 따라서 이를 무시하는 것은 $$k$$가 마지막 스텝이 아니면 근사다(내 해석).

### 그래디언트가 하는 일 {#what-the-gradient-does}

action expert에 의존하는 것은 $$\mu_\theta$$뿐이다. 클리핑되지 않은 샘플에서는 다음과 같다.

$$
\nabla_\theta J \;\propto\; \rho_t\,\hat{A}_t\ \big(A^{\tau_{k+1}} - \mu_\theta\big)^{\!\top} \Sigma^{-1}\, \nabla_\theta\, \mu_\theta .
$$

업데이트를 시작할 때 $$A^{\tau_{k+1}} - \mu_\theta$$는 롤아웃에서 더한 노이즈다. chunk가 예상보다 좋았으면 속도가 그 노이즈 쪽으로 움직이고, 나빴으면 반대쪽으로 움직인다. SFT에서 속도의 목표는 데모다. PPO에서는 정책 자신이 받은 섭동에 그 결과로 가중치를 준 것이 목표다.

## Critic {#the-critic}

<figure style="margin: 24px 0;" id="figure-7">
  <img src="{{ '/assets/images/research-notes/ppo-vla-critic.webp' | relative_url }}" alt="pi0에서는 action expert에, pi0.5에서는 VLM에 붙는 critic">
  <figcaption><small><strong>그림 7.</strong> $\pi_\texttt{RL}$에서 critic의 위치와 LIBERO에서 학습하는 부분.</small></figcaption>
</figure>

critic은 정책 네트워크의 특징을 입력으로 받는 MLP다. 두 모델에서 로봇 상태가 들어가는 방식이 달라 위치도 다르다.

- $$\pi_{0.5}$$: 상태가 텍스트 프롬프트에 있으므로 VLM 출력에 모든 입력이 들어 있다. critic은 VLM 출력 토큰의 평균을 쓴다. 이것은 논문의 설명이다. 이 RLinf 커밋의 LIBERO 설정에서는 `discrete_state_input`이 `False`라서, 상태가 프롬프트에 들어가지 않고 모델에도 전달되지 않는다.
- $$\pi_0$$: 상태가 노이즈 섞인 행동과 함께 action expert에만 들어간다. 논문은 가치를 denoising 스텝에 대해 평균한다. $$V(o_t) \approx \mathbb{E}_\tau[V(o_t, A^\tau_t)]$$.

LIBERO-Long에서 $$\pi_0$$로 한 비교 실험에서는 VLM에 붙인 critic이 상태를 보지 못하는데도 조금 더 좋았다. MLP는 1층보다 4층이 좋았다.

critic은 $$\hat{A}_t + V_\text{old}(o_t)$$를 목표로 Huber 손실로 학습한다. 예측은 $$V_\text{old} \pm 0.2$$로 클리핑하고, 클리핑한 손실과 하지 않은 손실 중 큰 쪽을 쓴다. 전체 손실은 정책 손실에 가치 손실을 더하고 엔트로피 보너스를 뺀 것이다.

LIBERO에서는 VLM을 고정하고 action expert와 critic만 학습한다. 논문은 VLM에 LoRA를 쓰는 방법도 시험했다. 학습률을 낮추고 업데이트를 줄였을 때 VLM을 고정한 경우와 비슷했다.

## 한 반복을 숫자로 보기 {#one-iteration-in-numbers}

LIBERO-Long에서 $$\pi_0$$의 설정이다. 논문의 표 11과 `libero_10_ppo_openpi.yaml`에서 가져왔다.

| 항목 | 값 |
| --- | --- |
| 반복당 에피소드 | 환경 64개 × 8 = 512 |
| 에피소드당 스텝, chunk당 실행 스텝 | 480, $$H' = 10$$ |
| 반복당 정책 호출 | 512 × 48 = 24,576 |
| epoch당 크기 2,048인 배치 | 12 |
| 업데이트 epoch | 4. 반복당 그래디언트 스텝 48개 |
| 학습률, 정책과 critic | $$5 \times 10^{-6}$$, $$1 \times 10^{-4}$$ |
| $$\gamma$$, $$\lambda$$, $$\varepsilon$$ | 0.99, 0.95, 0.2 |
| Denoising 스텝 $$K$$, 노이즈 크기 $$a$$ | 4, 0.5 |
| 보상 | 성공하면 1, 아니면 0 |

24,576에는 처음 성공한 뒤의 chunk도 들어 있다. 배치에는 남지만 mask로 손실에서 뺀다. 다른 스위트는 $$H' = 5$$와 더 짧은 에피소드를 쓴다. 논문은 H100 GPU 8개로 500번 반복한다.

## 코드 {#the-code}

**롤아웃.** 스텝 번호는 호출마다 한 번 뽑아 배치 전체가 함께 쓴다.

```python
# rlinf/models/embodiment/openpi/tasks/rl.py, _predict_train (shortened)
chosen = random.randint(0, num_steps - 1)
for idx in range(num_steps):
    method = "flow_sde" if idx == chosen else "flow_ode"
    v_t = self.velocity_from_suffix(self.run_suffix(..., x_t, t, ...))
    x_t_mean, x_t_std = sample_mean_var(
        x_t, v_t, idx, noise_method=method, ...)
    x_t = x_t_mean + torch.randn(x_t.shape) * x_t_std
    log_probs.append(gaussian_logprob(x_t, x_t_mean, x_t_std))
    chains.append(x_t)                       # stored for the update
```

**업데이트.** 새 정책은 *저장된* 전이를 평가한다. 다시 샘플링하지 않는다.

```python
# same file, forward pass of the update (shortened)
chains_pre  = chains[arange_B, denoise_ind]
chains_next = chains[arange_B, denoise_ind + 1]
v_t = self.velocity_from_suffix(self.run_suffix(..., chains_pre, ...))
x_t_mean, x_t_std = sample_mean_var(chains_pre, v_t, denoise_ind, ...)
logprobs = gaussian_logprob(chains_next, x_t_mean, x_t_std)
```

**손실.** 로그 확률의 형태는 (배치, $$H'$$, 7)이고, 이를 더해 chunk마다 값 하나로 만든다.

```python
# rlinf/algorithms/losses.py, compute_ppo_actor_loss (shortened)
ratio = torch.exp(logprobs - old_logprobs)
clipped_ratio = torch.clamp(
    ratio, 1.0 - clip_ratio_low, 1.0 + clip_ratio_high)
policy_loss = torch.max(-advantages * ratio, -advantages * clipped_ratio)
```

`logprob_type`은 chunk 하나에 확률비가 몇 개인지 정한다.

| `logprob_type` | 더하는 범위 | chunk당 확률비 |
| --- | --- | --- |
| `chunk_level` | 스텝과 차원 | 1 |
| `action_level` | 차원 | $$H'$$ |
| `token_level` | 없음 | $$H' \times 7$$ |

내가 읽은 $$\pi_0$$와 $$\pi_{0.5}$$의 LIBERO 설정은 `chunk_level`을 쓴다. $$\pi_0$$의 ManiSkill 설정은 `token_level`을 쓴다. 차원마다 따로 클리핑하므로 그림 4b의 민감성을 피한다.

## 논문이 보고한 결과 {#results-reported-in-the-paper}

<figure style="margin: 24px 0;" id="figure-8">
  <img src="{{ '/assets/images/research-notes/ppo-vla-results.webp' | relative_url }}" alt="few-shot SFT, 두 노이즈 방법의 SFT + RL, 전체 데이터셋 SFT의 LIBERO 성공률">
  <figcaption><small><strong>그림 8.</strong> LIBERO 성공률. 논문의 표 3에서 가져왔다. 스위트마다 초기 상태 500개로 평가했다. 이 표에는 학습 시드에 따른 편차가 없다.</small></figcaption>
</figure>

| LIBERO 평균 성공률 (%) | $$\pi_0$$ | $$\pi_{0.5}$$ |
| --- | ---: | ---: |
| Few-shot SFT | 57.6 | 77.1 |
| Few-shot SFT + PPO, Flow-SDE | 96.1 | 97.9 |
| Few-shot SFT + PPO, Flow-Noise | 97.6 | 98.3 |
| 전체 데이터셋 SFT | 94.2 | 96.9 |

- **SFT 데이터.** $$\pi_0$$는 데모 1,692개 중 58개를 썼고, LIBERO-Long에서는 208개를 썼다. $$\pi_{0.5}$$는 40개를 썼다.
- **비교의 의미.** RL은 데모를 시뮬레이터 상호작용으로 대신한다. 반복마다 512에피소드씩 500번이다. 같은 비용의 비교가 아니다.
- **PPO와 GRPO.** GRPO는 critic이 없는 정책 경사 방법이다. Flow-SDE에서 $$\pi_0$$는 PPO 96.0, GRPO 90.0이고, $$\pi_{0.5}$$는 97.9 대 91.5다.
- **일반화.** ManiSkill에서 시각과 실행이 바뀌어도 성공률이 오른다. 새로운 과제 목표로는 거의 옮겨 가지 않는다.

### 하이퍼파라미터 {#hyperparameters}

<figure style="margin: 24px 0;" id="figure-9">
  <img src="{{ '/assets/images/research-notes/ppo-vla-ablation.webp' | relative_url }}" alt="노이즈 크기, denoising 스텝, 실행 스텝에 따른 SFT와 RL의 성공률">
  <figcaption><small><strong>그림 9.</strong> LIBERO-Spatial에서 $\pi_0$의 Flow-SDE. 논문의 표 2에서 가져왔고 학습 100스텝 후의 값이다. "With noise"는 롤아웃에서 행동하는 정책, "deterministic"은 평가할 때의 정책이다.</small></figcaption>
</figure>

- **노이즈 크기.** $$a = 0.2$$이면 RL 후 성공률이 73.1%이고, 0.5는 94.5%, 0.8은 98.1%다. 노이즈가 작으면 탐색이 줄어든다. 또 평균이 같은 만큼 변해도 $$\sigma$$ 단위로는 더 크므로 클리핑되는 샘플이 늘어난다. 논문이 보고한 클리핑 비율도 같은 방향이다.
- **Denoising 스텝.** $$K = 1$$이면 노이즈가 SFT 정책을 63.8%에서 9.4%로 떨어뜨려 롤아웃이 거의 성공하지 못한다. $$K$$가 크면 시간이 더 든다.
- **실행 스텝.** $$H' = 20$$은 SFT 정책은 가장 좋지만(72.6%) RL 결과는 가장 나쁘다(89.2%). 보상이 더 긴 chunk에 배정되기 때문이다.

**RL 전에 확인할 것:** 노이즈가 있을 때와 없을 때 SFT 체크포인트의 성공률을 비교한다. 차이가 크면 논문은 노이즈를 줄이거나 denoising 스텝을 늘리라고 권한다.

## 작은 실험 {#a-small-experiment}

RLinf의 샘플러, GAE, 손실 함수를 그대로 써서 SFT와 PPO의 전체 과정을 간단한 문제에서 시험했다. 각 부분이 함께 동작한다는 것을 보여 줄 뿐, $$\pi_0$$의 성능에 대해서는 아무것도 말해 주지 않는다.

| 항목 | 설정 |
| --- | --- |
| 과제 | 평면에서 점을 목표로 옮기기. 시작점과 목표는 무작위. 거리 0.1 이내면 성공, 최대 40스텝 |
| 보상 | 성공하면 1 |
| 정책 | 작은 MLP를 쓴 flow 정책. chunk는 4스텝 × 2차원, $$K = 4$$, $$a = 0.5$$ |
| SFT | 데모 10개. 학습 chunk로는 21~36개 |
| PPO | 100번 반복, 각 512에피소드, 4 epoch, 정책 학습률 $$3 \times 10^{-4}$$ |
| 테스트 | 노이즈 없이 1,000에피소드, 시드 5개 |

<figure style="margin: 24px 0;" id="figure-10">
  <img src="{{ '/assets/images/research-notes/ppo-vla-toy.webp' | relative_url }}" alt="SFT 가중치와 무작위 가중치에서 시작했을 때 PPO 반복에 따른 성공률">
  <figcaption><small><strong>그림 10.</strong> 간단한 문제에서 SFT 가중치와 무작위 가중치로 시작했을 때, PPO 반복에 따른 성공률.</small></figcaption>
</figure>

SFT 후 평균 성공률은 52.5%이고, PPO가 이를 91.4%로 올린다. 무작위 가중치에서는 7.6%에서 시작해 50번 반복할 때까지 12% 아래에 머물다가 70.4%에 도달하고, 시드에 따른 편차가 크다(46.7%~91.9%). 이 문제에서는 무작위 정책도 우연히 목표에 닿기도 해서 PPO가 학습을 시작할 수 있다. 긴 조작 과제에서는 이런 우연한 성공이 훨씬 드물다.

학습률은 $$1 \times 10^{-4}$$로 한 번 시험해 본 뒤 골랐다. 그때는 60번 반복한 뒤에도 계속 좋아지고 있었다. 모든 실행의 첫 그래디언트 스텝에서 다시 계산한 로그 확률이 저장된 값과 정확히 같아 확률비가 모두 1이었다.

## 구현에서 주의할 점 {#implementation-pitfalls}

1. **시간 방향.** 코드는 `time = 1`을 노이즈로, 속도를 $$\epsilon - A$$로 쓴다. 논문과 비교하기 전에 변환한다.
2. **첫 스텝의 확률비.** 첫 그래디언트 스텝 전에는 모든 $$\rho_t$$가 1이어야 한다. 아니라면 업데이트가 롤아웃을 재현하지 못하는 것이다. 흔한 원인은 dropout, 다른 이미지 처리, 다른 수치 정밀도다. 논문은 이 때문에 GR00T N1.5의 dropout 층을 항등 층으로 바꾼다.
3. **Flow-Noise의 결합 확률.** 논문의 식은 로그 확률 $$K + 1$$개를 더한다. 코드는 평균을 낸다(`log_probs.mean(dim=1)`). $$K=4$$이면 확률비의 다섯제곱근이 되므로, $$\varepsilon = 0.2$$가 합을 쓸 때보다 더 큰 변화를 허용한다.
4. **업데이트에서 $$\pi_0$$의 가치.** 롤아웃에서는 가치를 $$K$$스텝 전체에 대해 평균한다. Flow-SDE 업데이트에서는 고른 스텝만 쓴다. 그래서 이전 값과 새 값의 계산 방식이 다르다.
5. **고정하거나 분리한 부분.** `train_expert_only: True`는 VLM을 고정한다. `detach_critic_input: True`는 가치 손실이 action expert를 바꾸지 못하게 한다. LIBERO의 $$\pi_0$$ 설정은 둘 다 켠다.
6. **노이즈 없는 평가.** 결정론적 성공률을 보고하고, 롤아웃 성공률은 별도의 곡선으로 남긴다.

## PPO가 맞지 않는 경우 {#when-ppo-is-not-the-choice}

PPO는 on-policy라서 이전 정책의 데이터를 버린다. 병렬 시뮬레이터에는 맞지만 실제 로봇에서는 비용이 크다.

**출처:** Physical Intelligence et al., $$\pi^{*}_{0.6}$$: *a VLA That Learns From Experience*, 2025. [논문](https://arxiv.org/abs/2511.14759)

$$\pi_0$$의 저자들은 실제 로봇에 다른 방법인 RECAP을 골랐다. 데모, 로봇의 경험, 사람의 교정으로 가치 함수를 학습한다. 각 행동에 advantage가 기준을 넘는지 라벨을 붙이고, 정책은 이 라벨을 추가 텍스트 입력으로 받는다. 정책은 보통의 지도 학습 손실로 학습하고, 추론할 때는 긍정 라벨을 넣는다. 확률비가 필요 없고 이전 데이터를 다시 쓸 수 있다.

이 논문은 빨래 접기 과제에서 PPO의 변형도 시험했다. 신뢰 영역(trust region)을 작게 했을 때만 안정적이었고 RECAP보다 뚜렷이 나빴다. 이 변형은 off-policy 데이터를 쓰고, 한 스텝 diffusion 손실로 확률을 추정했다. $$\pi_\texttt{RL}$$의 방법이 아니므로 그림 8과 모순되지 않는다.

| 상황 | 방법 |
| --- | --- |
| 데모가 충분하고 시뮬레이터가 없음 | SFT |
| 성공 신호가 있는 빠른 병렬 시뮬레이터 | SFT 후 Flow-SDE나 Flow-Noise를 쓰는 PPO |
| 실제 로봇, 여러 정책과 사람의 데이터가 섞임 | RECAP 같은 off-policy 방법 |

## 이 노트에서 확인하지 않은 것 {#what-this-note-did-not-check}

- RL로 $$\pi_0$$나 $$\pi_{0.5}$$를 학습하거나 평가하는 것. 이 모델들의 성공률은 모두 논문의 값이다.
- 현재 RLinf 코드로 논문의 숫자가 나오는지. 논문에 쓴 것보다 나중 버전을 읽었다.
- 주의할 점 3번과 4번의 차이가 성공률에 주는 영향.
- RL 정책을 실제 로봇으로 옮기는 것.

## 참고 문헌과 재현 정보 {#references-and-reproducibility}

- 논문과 코드는 [출처](#sources)에 있다. RLinf 커밋: `6bdb3a99864dc93bb5076e5167118ca78e97d066`.
- 주요 파일: [`rl_sampler.py`](https://github.com/RLinf/RLinf/blob/main/rlinf/models/embodiment/openpi/sampling/rl_sampler.py), [`rl.py`](https://github.com/RLinf/RLinf/blob/main/rlinf/models/embodiment/openpi/tasks/rl.py), [`losses.py`](https://github.com/RLinf/RLinf/blob/main/rlinf/algorithms/losses.py), [`advantages.py`](https://github.com/RLinf/RLinf/blob/main/rlinf/algorithms/advantages.py), [LIBERO-Long 설정](https://github.com/RLinf/RLinf/blob/main/examples/embodiment/config/libero_10_ppo_openpi.yaml)
- 그림 5b: 평균 −1과 1, 표준편차 0.15, 가중치 0.35와 0.65인 가우시안 두 개의 혼합. 속도는 닫힌 식으로 계산했다. RLinf의 샘플러는 샘플 200,000개, 식 (9)는 20,000개를 썼다. 식 (9)는 $$\tau$$로 나누므로 $$\tau = 1/K$$에서 시작했다.
- 그래프 스타일과 색: [figures4papers](https://github.com/ChenLiu-1996/figures4papers) (CC BY-NC 4.0). 그리기 코드는 새로 작성했다. 글씨: 개념도는 나눔펜, 그래프는 나눔스퀘어, 기호는 LaTeX.
