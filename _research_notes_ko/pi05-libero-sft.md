---
layout: research-notes
title: "π₀.₅를 LIBERO에 어떻게 파인튜닝하는가"
math_title: '$\pi_{0.5}$를 LIBERO에 어떻게 파인튜닝하는가'
subtitle: "전문가 데모에서 flow 기반 로봇 정책까지"
note_authors:
  - name: "Jeonghyeon Kim"
    url: "https://ma-kjh.github.io/"
date: 2026-12-23
kind: "연구 노트"
topic: "VLA"
math: true
summary: "LIBERO에 대한 OpenPI 공식 지도 학습 파인튜닝 방법을 차례로 설명한 노트."
tags: ["VLA", "Flow Matching", "LIBERO"]
lang: ko
translation_of: /notes/pi05-libero-sft/
permalink: /notes/ko/pi05-libero-sft/
---
OpenPI 저장소는 사전 학습된 VLA(vision-language-action) 모델 $$\pi_{0.5}$$와, 이를 LIBERO에 파인튜닝한 모델을 제공한다. 사전 학습된 모델이 어떻게 LIBERO 과제의 정책이 되는지 이해하고 싶었다.

이 노트는 데모 데이터부터 추론 시의 행동 생성까지 OpenPI의 공식 JAX 학습 방법을 설명한다. 새로 학습하거나 평가한 결과는 없다.

## 학습 파이프라인은 어떻게 동작하는가 {#how-does-the-training-pipeline-work}

사전 학습된 `pi05_base` 가중치에서 시작한다. LIBERO 데모에는 이미지, 과제 지시문, 전문가 행동의 시퀀스가 있다. 모델은 학습 예시마다 조건부 flow matching으로 앞으로의 행동 묶음(action chunk)을 만드는 법을 배운다.

<figure style="margin: 24px 0;" id="figure-1">
  <img src="{{ '/assets/images/research-notes/pi05-libero-training-pipeline-nanumsquare.svg' | relative_url }}" alt="사전 학습된 가중치와 처리한 LIBERO 데모로 지도 학습 flow matching을 해서, 파인튜닝된 체크포인트와 평가용 정규화 통계를 만든다">
  <figcaption><small><strong>그림 1.</strong> 공식 LIBERO 파인튜닝 파이프라인. 사전 학습된 가중치로 초기화하고 전문가의 action chunk로 학습한다.</small></figcaption>
</figure>

학습 단계에는 새로운 시뮬레이터 롤아웃도 보상 함수도 필요 없다. 시뮬레이터는 나중에 정책을 폐루프(closed-loop)로 평가할 때 쓴다. [OpenPI 파인튜닝 안내](https://github.com/Physical-Intelligence/openpi#fine-tuning-base-models-on-your-own-data)를 참고한다.

## 학습 예시는 어떻게 생겼는가 {#what-does-a-training-example-look-like}

OpenPI는 [physical-intelligence/libero 데이터셋](https://huggingface.co/datasets/physical-intelligence/libero)을 쓴다. πRL 논문에 따르면 이 데이터셋에는 네 스위트(Spatial, Object, Goal, LIBERO-10(Long))의 데모 궤적 1,692개가 있다. 스위트마다 과제가 10개다. LIBERO-90이나 전체 130개 과제의 모음은 아니다.

궤적의 시점 $$s$$에서 카메라 이미지 두 장과 지시문 $$c$$를 가져온다. 그리고 그 시점부터 연속된 전문가 행동 10개를 가져온다.

$$
A_s=(a_s,a_{s+1},\ldots,a_{s+9})\in\mathbb{R}^{10\times 7}.
$$

| 항목 | 형태 또는 설명 |
| --- | --- |
| 메인 카메라 | RGB, 224 × 224 |
| 손목 카메라 | RGB, 224 × 224 |
| 데이터의 로봇 상태 | 값 8개 |
| 지시문 | 최대 200토큰 |
| 로봇 행동 | 값 7개: 이동(3), 회전(3), 그리퍼(1) |
| 모델 행동 | 0으로 채운 뒤 값 32개 |
| Action horizon | 10스텝 |

공식 `pi05_libero` 모델은 `discrete_state_input=False`를 쓴다. 데이터 로더는 로봇 상태를 주지만, 이 설정에서는 상태를 언어 prefix에 넣지 않는다. $$\pi_{0.5}$$의 action expert는 π₀에서 쓰는 연속값 상태 토큰도 받지 않는다. 즉 이 설정의 행동 예측은 이미지 두 장과 지시문만 조건으로 쓰고, 로봇 상태 값은 직접 쓰지 않는다.

<figure style="margin: 24px 0;" id="figure-2">
  <img src="{{ '/assets/images/research-notes/pi05-libero-action-chunk-nanumsquare.svg' | relative_url }}" alt="데모의 한 시점에서 카메라 관측과 지시문을 가져온다. 7차원 행동 10개를 정규화하고 0으로 채워 10 × 32 action chunk를 만든다. 이 설정에서는 로봇 상태가 모델 입력에 들어가지 않는다">
  <figcaption><small><strong>그림 2.</strong> 학습 예시 하나와 10스텝 action chunk. 7차원 행동을 각각 32차원으로 채운다.</small></figcaption>
</figure>

출처: [πRL, 5.2.1절](https://arxiv.org/html/2510.25889v2), [LIBERO 정책](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/policies/libero_policy.py), [모델 설정](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/pi0_config.py), [학습 설정](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/training/config.py).

## 행동을 왜 정규화하는가 {#why-normalize-the-actions}

같은 모델을 행동 범위가 다른 로봇에 쓸 수 있다. OpenPI는 학습 데모에서 정규화 통계를 계산한다. $$\pi_{0.5}$$ 방법에서는 각 행동 차원의 1번째와 99번째 백분위수를 쓴다. $$a_j$$가 행동의 한 좌표이고 $$Q_{p,j}$$가 그 $$p$$-분위수이면, 정규화한 좌표는 다음과 같다.

$$
z_j(a)=2\frac{a_j-Q_{0.01,j}}{Q_{0.99,j}-Q_{0.01,j}+10^{-6}}-1.
$$

1번째 백분위수는 −1이 되고, 99번째 백분위수는 거의 +1이 된다. 이 범위를 벗어난 값은 자르지 않는다. LIBERO용 $$\pi_{0.5}$$ 설정은 추가 delta 행동 변환도 끈다.

<details>
<summary>예시와 역변환</summary>
<p>어떤 좌표의 아래 분위수가 −0.04, 위 분위수가 0.06이라고 하자. 정규화한 값 0은 원래 행동 공간에서 약 0.01이다. 설명을 위한 값이며 LIBERO에서 측정한 통계가 아니다.</p>

$$
a_j=\frac{z_j+1}{2}(Q_{0.99,j}-Q_{0.01,j}+10^{-6})+Q_{0.01,j}.
$$

<p>추론할 때 OpenPI는 생성한 행동을 원래 범위로 되돌리고, LIBERO 제어기가 쓰는 좌표 7개만 남긴다.</p>
</details>

출처: [정규화 구현](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/transforms.py), [정규화 안내](https://github.com/Physical-Intelligence/openpi/blob/main/docs/norm_stats.md).

## $$\pi_{0.5}$$는 무엇을 예측하는가 {#what-does-pi_05-predict}

자기회귀(autoregressive) 언어 모델과 달리, $$\pi_{0.5}$$는 이산 행동 토큰을 하나씩 생성하지 않는다. 노이즈를 action chunk로 바꾸는 벡터장(vector field)을 예측한다. action expert는 이미지와 지시문의 시각-언어 표현을 조건으로 받는다. flow 시간은 adaptive RMS normalization으로 action expert에 들어간다.

<figure style="margin: 24px 0;" id="figure-3">
  <img src="{{ '/assets/images/research-notes/pi05-libero-flow-matching-nanumsquare.svg' | relative_url }}" alt="메인 이미지, 손목 이미지, 언어 지시문이 멀티모달 prefix를 이룬다. 전문가 행동과 가우시안 노이즈로 노이즈가 섞인 action chunk를 만든다. action expert가 예측한 속도를 노이즈에서 전문가 행동을 뺀 값과 평균 제곱 오차로 비교한다">
  <figcaption><small><strong>그림 3.</strong> 학습 때의 조건부 flow matching. action expert는 노이즈가 섞인 action chunk 전체의 속도를 예측한다.</small></figcaption>
</figure>

### Flow matching 목적 함수 {#the-flow-matching-objective}

$$A$$를 $$\mathbb{R}^{10\times32}$$의 정규화하고 0으로 채운 전문가 chunk라 하자. 같은 형태의 가우시안 노이즈를 만든다. flow 시간 $$t$$는 학습 예시마다 뽑는다. 실제 로봇의 시점 $$s$$와는 다르다.

$$
\epsilon\sim\mathcal N(0,I),\qquad \tilde t\sim\operatorname{Beta}(1.5,1),\qquad t=0.999\tilde t+0.001.
$$

OpenPI는 전문가 행동과 노이즈 사이를 보간한다.

$$
x_t=(1-t)A+t\epsilon,\qquad u_t=\epsilon-A.
$$

OpenPI 코드에서는 $$t=1$$이 노이즈, $$t=0$$이 목표 행동 분포다. 학습 목적 함수는 예측한 속도와 목표 속도 $$u_t$$의 평균 제곱 오차다. 이미지 관측을 $$o$$라 하면 다음과 같다.

$$
\mathcal L_{\mathrm{FM}}(\theta)=\mathbb E\left[\frac{\left\|v_\theta(x_t,t;o,c)-(\epsilon-A)\right\|_F^2}{10\times32}\right].
$$

기댓값은 학습 예시, 노이즈, flow 시간에 대한 것이다. 행동 10개를 모두 함께 학습한다. JAX 구현은 제곱 오차를 행동 차원, horizon, 배치에 대해 평균한다.

출처: [OpenPI 모델 구현](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/pi0.py), [학습 스텝](https://github.com/Physical-Intelligence/openpi/blob/main/scripts/train.py).

## OpenPI의 학습 설정 {#what-training-configuration-does-openpi-use}

공식 `pi05_libero` 방법은 전체 파인튜닝이다. LoRA나 action expert만 학습하는 방식이 아니다. 가중치는 `pi05_base/params`에서 불러오고, freeze filter는 비어 있다.

| 하이퍼파라미터 | 설정 |
| --- | ---: |
| 전체 배치 크기 | 256 |
| 학습 스텝 | 30,000 |
| Warmup 스텝 | 10,000 |
| 최고 학습률 | 5 × 10⁻⁵ |
| 최종 학습률 | 5 × 10⁻⁵ |
| Optimizer | AdamW |
| 그래디언트 클리핑 노름 | 1.0 |
| EMA decay | 0.999 |
| Action horizon | 10스텝 |
| 기본 시드 | 42 |

코사인 스케줄의 최고 학습률과 최종 학습률이 같다. 따라서 warmup 이후 학습률은 5 × 10⁻⁵로 유지된다. 설정된 학습량은 학습 예시를 7,680,000번 보는 것에 해당한다(30,000 × 256). 데모를 반복해서 쓰고 궤적 하나에서 많은 예시가 나온다. 독립적인 궤적의 수가 아니다.

<details>
<summary>공식 재현 명령 (JAX)</summary>

{% highlight bash %}
uv run scripts/compute_norm_stats.py --config-name pi05_libero

XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
  uv run scripts/train.py pi05_libero --exp-name=libero_sft_reproduction_v1

uv run scripts/serve_policy.py policy:checkpoint \
  --policy.config=pi05_libero \
  --policy.dir=/path/to/saved/checkpoint
{% endhighlight %}

<p>제대로 설정한 OpenPI 환경에서 공개된 방법을 재현하는 명령이다. 이 노트에서 새로 실행한 것이 아니다. 공개된 저장소만으로는 실행 환경의 모든 세부 사항이나, 공개된 체크포인트의 정확한 학습 시간을 알 수 없다.</p>
</details>

출처: [공식 학습 설정](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/training/config.py), [파인튜닝 안내](https://github.com/Physical-Intelligence/openpi#fine-tuning-base-models-on-your-own-data).

## 평가할 때 행동을 어떻게 생성하는가 {#how-does-the-policy-generate-actions-at-evaluation-time}

이제 모델에 전문가의 action chunk를 주지 않는다. 현재 이미지와 과제 지시문은 고정하고, action expert가 가우시안 노이즈에서 시작한다. OpenPI는 학습한 벡터장을 $$t=1$$에서 $$t=0$$으로 거꾸로 적분한다. 기본 구현은 오일러(Euler) 10스텝을 쓴다.

$$
x_1\sim\mathcal N(0,I),\qquad x_{t-h}=x_t-h\,v_\theta(x_t,t;o,c),\qquad h=\frac{1}{10}.
$$

한 번의 예측에는 앞으로의 행동 10개가 들어 있다. 공식 LIBERO 클라이언트는 처음 5개를 실행한 뒤 새 관측을 얻어 다음 chunk를 생성한다.

<figure style="margin: 24px 0;" id="figure-4">
  <img src="{{ '/assets/images/research-notes/pi05-libero-inference-nanumsquare.svg' | relative_url }}" alt="flow 시간 1의 가우시안 노이즈를 역방향 오일러 10스텝으로 10 × 32 action chunk로 바꾸고, 역정규화로 10 × 7을 얻은 뒤, 처음 5개를 실행하고 다시 관측해 계획한다">
  <figcaption><small><strong>그림 4.</strong> 행동 생성과 폐루프 실행. flow 적분 10스텝으로 action chunk를 만든다. 로봇 행동 5개를 실행한 뒤 다시 계획한다.</small></figcaption>
</figure>

<p><small>이미지 출처: 그림 1, 2, 4의 시뮬레이터 화면과 그림 2의 지시문은 <a href="https://huggingface.co/datasets/physical-intelligence/libero">Physical Intelligence / LIBERO</a>에서 가져왔다(에피소드 0, 프레임 35와 40, <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>). 전문가 데모의 화면이며 새로 평가한 롤아웃이 아니다.</small></p>

flow 적분 스텝 수와 action horizon은 다른 것이다. 이 설정에서는 우연히 둘 다 10이다.

공식 LIBERO 클라이언트의 최대 에피소드 길이는 Spatial, Object, Goal, LIBERO-10에서 각각 220, 280, 300, 520 제어 스텝이다. [평가 클라이언트](https://github.com/Physical-Intelligence/openpi/blob/main/examples/libero/main.py)를 참고한다.

## 공개된 체크포인트의 성능 {#how-well-does-the-released-checkpoint-perform}

OpenPI 공식 저장소는 30,000스텝의 지도 학습 파인튜닝 후 다음 결과를 보고한다.

| LIBERO 스위트 | 보고된 성공률 |
| --- | ---: |
| Spatial | 98.8% |
| Object | 98.2% |
| Goal | 98.0% |
| LIBERO-10 (Long) | 92.4% |
| 평균 | **96.85%** |

[공식 LIBERO 평가 README](https://github.com/Physical-Intelligence/openpi/blob/main/examples/libero/README.md)에 나온 점수다. 이 노트에서 직접 재현한 결과가 아니다.

## 정리 {#takeaways}

- OpenPI는 사전 학습된 $$\pi_{0.5}$$를 LIBERO 데모로, 조건부 flow matching을 써서 파인튜닝한다.
- 학습 예시마다 10스텝 action chunk가 있다. 모델은 학습할 때 0으로 채운 행동 차원 전체를 쓴다.
- 추론은 노이즈에서 시작해 새 action chunk를 생성한다. LIBERO 클라이언트는 행동 5개를 실행한 뒤 다시 예측한다.
