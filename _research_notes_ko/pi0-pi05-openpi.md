---
layout: research-notes
title: "π₀와 π₀.₅: 논문에서 OpenPI 코드까지"
math_title: '$\pi_0$와 $\pi_{0.5}$: 논문에서 OpenPI 코드까지'
subtitle: "방법, 구조, 그리고 공개된 코드가 실제로 하는 일"
note_authors:
  - name: "Jeonghyeon Kim"
    url: "https://ma-kjh.github.io/"
date: 2026-12-27
kind: "연구 노트"
topic: "VLA"
math: true
summary: "두 모델의 방법을 OpenPI 코드와 공개된 LIBERO 체크포인트로 확인한 노트."
tags: ["VLA", "Flow Matching", "OpenPI", "LIBERO"]
lang: ko
translation_of: /notes/pi0-pi05-openpi/
permalink: /notes/ko/pi0-pi05-openpi/
---
$$\pi_0$$와 $$\pi_{0.5}$$는 Physical Intelligence가 만든 VLA(vision-language-action) 정책이다. 둘 다 카메라 이미지, 언어 지시문, 로봇 상태를 입력으로 받아 로봇 행동 $$H$$개로 이루어진 묶음(action chunk)을 출력한다.

$$
a_{t:t+H-1} \sim \pi_\theta(\,\cdot \mid o_t, \ell\,), \qquad o_t = (I_t,\, q_t), \qquad a_t \in \mathbb{R}^{d}.
$$

- $$I_t$$: 최대 3대 카메라의 RGB 이미지
- $$q_t$$: 로봇 상태. 관절 각도나 엔드 이펙터 자세 등
- $$\ell$$: 언어 지시문
- $$a_{t:t+H-1}$$: action chunk. 한 번에 예측하는 연속된 행동 $$H$$개
- $$t$$: 환경의 스텝, $$\tau \in [0,1]$$: 아래에서 정의하는 flow 시간

행동은 flow matching으로 생성한다. 네트워크가 속도(velocity)를 예측하고, 이 속도를 따라 가우시안 노이즈를 action chunk로 옮긴다. 이 노트는 두 논문을 설명하고 공식 공개 코드인 [OpenPI](https://github.com/Physical-Intelligence/openpi)와 비교한다. 코드는 커밋 `215abfb`에서 읽었고, 공개된 체크포인트 `pi0_libero`와 `pi05_libero`를 직접 실행했다. 논문이 보고한 것, 코드가 하는 것, 내가 측정한 것을 구분해서 적었다. 측정 방법은 [측정 프로토콜](#measurement-protocol)에 있다.

## 두 모델 {#the-two-models}

### $$\boldsymbol{\pi_0}$$ {#pi0}

**출처:** Black et al., $$\pi_0$$: *A Vision-Language-Action Flow Model for General Robot Control*, 2024 (RSS 2025). [논문](https://arxiv.org/abs/2410.24164) · [코드](https://github.com/Physical-Intelligence/openpi)

사전 학습된 VLM(vision-language model)인 PaliGemma에 더 작은 두 번째 트랜스포머(action expert)를 붙인 모델이다. 여러 로봇의 데이터로 flow matching 학습을 한 뒤, 목표 과제에 파인튜닝한다.

### $$\boldsymbol{\pi_{0.5}}$$ {#pi05}

**출처:** Physical Intelligence et al., $$\pi_{0.5}$$: *a Vision-Language-Action Model with Open-World Generalization*, 2025. [논문](https://arxiv.org/abs/2504.16054) · [코드](https://github.com/Physical-Intelligence/openpi)

학습 데이터에 없는 집에서 동작하는 것이 목표다. 로봇 데이터, 웹 데이터, 하위 과제(subtask) 라벨을 함께 학습한다. 추론할 때는 하위 과제를 먼저 텍스트로 예측하고, 그 하위 과제에 대한 행동을 예측한다.

### 차이 {#differences}

| | $$\pi_0$$ | $$\pi_{0.5}$$ (논문) | $$\pi_{0.5}$$ (OpenPI) |
| --- | --- | --- | --- |
| 로봇 상태 $$q_t$$ | action expert에 연속값 토큰 1개 | 프롬프트 안의 텍스트 | 프롬프트 안의 텍스트, 끌 수 있음 |
| Flow 시간 $$\tau$$ | MLP로 각 행동 토큰에 섞음 | expert의 adaRMSNorm | expert의 adaRMSNorm |
| 학습 목표 | 행동 (flow matching) | 텍스트, 박스, FAST 행동 토큰, 이후 flow matching | flow matching만 |
| 하위 과제 예측 | 없음 | 있음 | 없음 |
| 정규화 | z-score | 1%, 99% 분위수 | 1%, 99% 분위수 |

FAST는 action chunk를 이산 토큰으로 바꾸는 토크나이저다. adaRMSNorm은 스케일과 이동값이 조건에 따라 정해지는 정규화 층이며, 여기서 조건은 flow 시간이다.

## Flow matching {#flow-matching}

$$A$$를 데모의 정규화된 action chunk, $$\epsilon \sim \mathcal{N}(0, I)$$를 노이즈라 하자. $$\pi_0$$ 논문은 노이즈에서 데이터로 가는 직선 경로를 쓴다.

$$
A^{\tau} = \tau A + (1-\tau)\,\epsilon, \qquad
\mathcal{L}(\theta) = \mathbb{E}_{\tau, \epsilon}\,\big\| v_\theta(A^\tau, \tau, o_t, \ell) - (A-\epsilon) \big\|^2 .
$$

추론할 때는 $$\tau=0$$의 노이즈에서 시작해 $$\tau=1$$까지 오일러(Euler) 방법으로 10스텝 적분한다.

$$
A^{\tau+\delta} = A^\tau + \delta\, v_\theta(A^\tau, \tau, o_t, \ell), \qquad \delta = 0.1 .
$$

**코드는 시간 방향이 반대다.** 코드의 변수 `time`은 $$1-\tau$$이므로 `time = 1`이 노이즈다. 파일의 주석에도 이 차이가 적혀 있다.

```python
# src/openpi/models/pi0.py, compute_loss
time = jax.random.beta(time_rng, 1.5, 1, batch_shape) * 0.999 + 0.001
x_t = time_expanded * noise + (1 - time_expanded) * actions
u_t = noise - actions
...
return jnp.mean(jnp.square(v_t - u_t), axis=-1)
```

속도의 부호도 반대이고, `sample_actions`는 `dt = -1/num_steps`를 쓴다. 두 표현은 같은 모델이다. 시간의 분포도 같다. 논문은 작은 $$\tau$$, 즉 노이즈가 큰 쪽을 더 자주 뽑는 베타(Beta) 분포를 쓴다. 이 노트는 모든 곳에서 논문의 $$\tau$$를 쓴다.

<figure style="margin: 24px 0;" id="figure-1">
  <img src="{{ '/assets/images/research-notes/pi0-pi05-flow-time.webp' | relative_url }}" alt="학습 때 flow 시간의 분포와, flow 시간에 따른 두 LIBERO 체크포인트의 속도 오차">
  <figcaption><small><strong>그림 1.</strong> (a) 코드의 식으로 뽑아 $\tau$로 바꾼 flow 시간과, 논문의 확률 밀도. (b) 고정된 $\tau$에서 LIBERO 체크포인트의 속도 오차(평균 제곱 오차). 학습 관측 64개와 실제로 쓰는 행동 7차원으로 계산했다. 두 모델은 행동을 다르게 정규화하므로 절댓값을 서로 비교할 수 없다.</small></figcaption>
</figure>

두 체크포인트 모두 $$\tau = 1$$에 가까워질수록 오차가 커져 약 0.95가 된다. $$\tau=1$$에서는 입력에 행동만 있으므로 목표에 들어 있는 노이즈 $$\epsilon$$을 예측할 수 없고, 그 분산이 1이다.

<figure style="margin: 24px 0;" id="figure-2">
  <img src="{{ '/assets/images/research-notes/pi0-pi05-denoising.webp' | relative_url }}" alt="flow 시간 0, 0.5, 0.8, 1에서 chunk의 행동 차원 하나와 데모">
  <figcaption><small><strong>그림 2.</strong> <code>pi0_libero</code>의 50스텝 chunk에서 행동 차원 하나(z축 이동)가 오일러 적분 중에 변하는 모습. 점선은 데모다. 관측은 학습 데이터에서 가져왔다.</small></figcaption>
</figure>

## 구조 {#architecture}

<figure style="margin: 24px 0;" id="figure-3">
  <img src="{{ '/assets/images/research-notes/pi0-pi05-architecture.webp' | relative_url }}" alt="pi0와 pi0.5의 구조: PaliGemma, action expert, 각각의 입력">
  <figcaption><small><strong>그림 3.</strong> 두 모델의 입력. PaliGemma는 이미지와 텍스트를 처리한다. action expert는 노이즈가 섞인 action chunk를 처리하고, 모든 층에서 PaliGemma의 key와 value를 읽는다.</small></figcaption>
</figure>

두 트랜스포머는 가중치가 따로 있고 깊이는 같다. 각 층에서 두 쪽의 토큰을 합쳐 attention을 한 번 계산한다. PaliGemma는 폭 2048, MLP 크기 16384이고, expert는 폭 1024, MLP 크기 4096이다. 둘 다 18층이다.

공개된 LIBERO 체크포인트에서 센 파라미터 수는 다음과 같다.

| 부분 | $$\pi_0$$ | $$\pi_{0.5}$$ |
| --- | ---: | ---: |
| SigLIP 이미지 인코더 | 414.8M | 414.8M |
| 토큰 임베딩 | 526.6M | 526.6M |
| Gemma 2B 층 | 1981.9M | 1981.9M |
| Action expert (adaRMSNorm 제외) | 311.5M | 311.4M |
| Expert의 adaRMSNorm | 없음 | 116.5M |
| 투영 층과 시간 MLP | 3.2M | 2.2M |
| **합계** | **3,238.0M** | **3,353.4M** |

### 입력 토큰 {#input-tokens}

| | $$\pi_0$$ | $$\pi_{0.5}$$ |
| --- | --- | --- |
| 이미지 | 3 × 256 토큰 | 3 × 256 토큰 |
| 텍스트 (패딩한 길이) | 48 | 200 |
| Prefix (PaliGemma) | 816 | 968 |
| Suffix (expert) | 상태 1 + 행동 $$H$$ | 행동 $$H$$ |
| 코드의 기본 $$H$$ | 50 | 50 |
| LIBERO 체크포인트의 $$H$$ | 50 | 10 |

### Attention {#attention}

토큰은 블록으로 나뉜다. 모든 토큰은 자기 블록과 앞 블록을 보고, 블록 안에서는 양방향으로 본다. $$\pi_0$$의 블록은 이미지와 텍스트, 상태, 행동의 세 개다. $$\pi_{0.5}$$는 상태가 텍스트에 들어 있어 두 개다.

<figure style="margin: 24px 0;" id="figure-4">
  <img src="{{ '/assets/images/research-notes/pi0-pi05-attention-mask.webp' | relative_url }}" alt="토큰 종류별로 묶은 LIBERO 체크포인트의 attention mask">
  <figcaption><small><strong>그림 4.</strong> LIBERO 관측 하나의 attention mask. 코드에서 읽어 토큰 종류별로 묶었다. 색칠한 칸은 query(행)가 key(열)를 본다는 뜻이다. 숫자는 텍스트 패딩을 뺀 토큰 수다. LIBERO는 카메라가 2대라서 세 번째 이미지 자리는 비어 있고 mask로 가려진다.</small></figcaption>
</figure>

이미지와 텍스트는 행동을 보지 않는다. 그래서 적분하는 동안 이들의 key와 value가 변하지 않고, [추론](#inference)에서 설명하는 캐시를 쓸 수 있다.

### Flow 시간이 들어가는 방식 {#how-the-flow-time-enters}

- $$\pi_0$$: 노이즈가 섞인 각 행동을 폭 1024로 투영하고, flow 시간의 사인파 임베딩과 이어 붙여 2층 MLP에 넣는다.
- $$\pi_{0.5}$$: 행동 토큰에는 투영한 행동만 들어간다. 시간 임베딩은 별도의 2층 MLP를 지나 벡터 $$c$$가 된다. expert의 모든 층에서 $$c$$의 선형 함수가 attention과 MLP의 스케일 $$\gamma$$, 이동 $$\beta$$, 게이트 $$g$$를 만든다.

$$
x \leftarrow x + g(c)\, f\big(\text{RMSNorm}(x)\,(1+\gamma(c)) + \beta(c)\big).
$$

이 함수들은 0으로 초기화한다. PaliGemma에는 쓰지 않는다.

### 상태가 들어가는 방식 {#how-the-state-enters}

$$\pi_0$$는 32차원으로 패딩한 상태를 토큰 하나로 투영한다. $$\pi_{0.5}$$는 정규화한 상태를 프롬프트에 적는다. 각 값은 $$[-1, 1]$$을 256칸으로 나눈 번호가 된다. 토크나이저로 만든 LIBERO 예시는 다음과 같다(첫 줄은 여기서 줄을 바꿨다).

```text
Task: pick up the black bowl next to the cookie box and place it on
the plate, State: 105 170 240 226 125 162 251 2;
Action: 
```

LIBERO에서 이 프롬프트는 44~61토큰이다. $$\pi_0$$ 형식의 지시문만은 6~21토큰이다. 무작위 상태도 토큰화해 봤다. 32차원이면 138~147토큰이므로, 지시문이 길면 한도인 200에 가까워질 수 있다.

## 논문의 학습 방법 {#training-in-the-papers}

이 절은 요약이다. 단계별 데이터, 손실, 배치와 파인튜닝 이후 강화 학습이 더하는 것은 [$$\pi_0$$와 $$\pi_{0.5}$$의 학습 과정](/notes/ko/pi0-pi05-training/)에 있다. 두 논문은 "post-training"을 다르게 쓴다. $$\pi_0$$에서는 한 과제에 대한 파인튜닝이고, $$\pi_{0.5}$$에서는 action expert를 추가하는 두 번째 범용 단계다.

### $$\boldsymbol{\pi_0}$$ {#pi0-training}

논문은 로봇 구성 7종, 과제 68개에서 모은 약 10,000시간의 로봇 데이터를 보고한다. 공개 데이터셋(OXE, Bridge v2, DROID)은 학습 혼합의 9.1%다. 샘플이 $$n$$개인 과제-로봇 조합에는 가중치 $$n^{0.43}$$을 주어 큰 조합이 지배하지 않게 한다. 이렇게 사전 학습한 뒤 목표 과제의 데이터로 파인튜닝한다.

### $$\boldsymbol{\pi_{0.5}}$$ {#pi05-training}

<figure style="margin: 24px 0;" id="figure-5">
  <img src="{{ '/assets/images/research-notes/pi0-pi05-stages.webp' | relative_url }}" alt="pi0.5의 두 학습 단계와 계층적 추론">
  <figcaption><small><strong>그림 5.</strong> 논문에 나온 $\pi_{0.5}$의 학습과 추론. OpenPI 공개판에는 하위 수준(low-level) 정책만 있다.</small></figcaption>
</figure>

- **Pre-training, 28만 스텝.** VLM은 다음 토큰 예측만으로 학습한다. 대상은 텍스트, 바운딩 박스, FAST 토큰으로 바꾼 행동이다.
- **Post-training, 8만 스텝.** action expert를 추가한다. 손실은 텍스트 손실에 flow matching 손실의 $$\alpha = 10$$배를 더한 것이다.
- **데이터.** 집 약 100곳의 이동형 로봇(약 400시간), 여러 환경의 고정형 로봇, 연구실 로봇, 하위 과제 라벨, 웹 데이터, 사람이 말로 한 지시. 논문에 따르면 첫 단계 예시의 97.6%는 집에서 일하는 이동형 로봇의 데이터가 아니다.

추론할 때는 같은 모델을 두 번 실행한다. 먼저 하위 과제 텍스트를, 그다음 행동을 예측한다.

$$
\hat\ell \sim \pi_\theta(\,\cdot \mid o_t, \ell\,) \ \text{(subtask text)}, \qquad a_{t:t+H-1} \sim \pi_\theta(\,\cdot \mid o_t, \hat\ell\,) \ \text{(actions)}.
$$

**공개된 체크포인트는 다르게 학습했다.** OpenPI README는 knowledge insulation([Driess et al., 2025](https://arxiv.org/abs/2505.23705))을 썼다고 밝힌다. 이 방법에서는 action expert의 그래디언트가 VLM으로 흐르지 않는다. $$\pi_{0.5}$$ 논문에는 이 단계가 나오지 않는다.

## 논문의 결과 {#results-in-the-papers}

결과가 대부분 막대그래프로만 나와 있어, 그림에서 숫자를 읽지 않고 결론만 적는다.

| 실험 | 보고된 결과 |
| --- | --- |
| $$\pi_0$$: 파인튜닝하지 않은 사전 학습 모델 | OpenVLA, Octo, VLM 사전 학습이 없는 작은 모델보다 높다 |
| $$\pi_0$$: 새로운 정교한 과제에 파인튜닝 | ACT와 Diffusion Policy보다 높다. 사전 학습이 도움이 된다 |
| $$\pi_{0.5}$$: 처음 보는 실제 집 3곳과 모형 집 | 몇 분이 걸리는 여러 단계의 집안일을 해낸다 |
| $$\pi_{0.5}$$: 학습한 집 3곳에서 104곳 | 104곳이면 테스트하는 집의 데이터로 학습한 비교 모델과 비슷하다 |
| $$\pi_{0.5}$$: 데이터 하나씩 빼기 | 연구실 데이터나 여러 환경의 데이터를 빼면 성능이 뚜렷이 떨어진다 |

LIBERO의 숫자는 논문이 아니라 OpenPI README에 있다. $$\pi_{0.5}$$ 체크포인트의 성공률은 98.8(Spatial), 98.2(Object), 98.0(Goal), 92.4(LIBERO-10)이고 평균은 96.85%다. 이 평가는 다시 실행하지 않았다.

## OpenPI 파이프라인 {#the-openpi-pipeline}

학습 예시 하나는 다음 단계를 순서대로 지난다.

| # | 변환 | 하는 일 |
| ---: | --- | --- |
| 1 | `LiberoInputs` | 필드 이름을 바꾸고, 없는 세 번째 이미지를 0으로 채워 mask로 가린다 |
| 2 | `DeltaActions` (설정한 경우) | 그리퍼를 뺀 chunk의 행동에서 현재 상태를 뺀다 |
| 3 | `Normalize` | $$\pi_0$$는 z-score, $$\pi_{0.5}$$는 분위수 |
| 4 | `ResizeImages` | 224 × 224 |
| 5 | `TokenizePrompt` | $$\pi_0$$는 텍스트, $$\pi_{0.5}$$는 텍스트와 선택적으로 상태 |
| 6 | `PadStatesAndActions` | 32차원까지 0으로 채운다 |

토큰화가 패딩보다 먼저이므로 $$\pi_{0.5}$$의 프롬프트에는 로봇에 실제로 있는 차원만 들어간다. 손실은 0으로 채운 차원까지 포함해 행동 32차원 전체를 평균한다. 추론할 때는 정규화와 delta 단계를 거꾸로 적용한다.

분위수 정규화는 다음과 같다.

$$
\tilde{x} = 2\,\frac{x - q_{01}}{q_{99} - q_{01}} - 1 .
$$

값을 자르지 않는다. 분위수 밖의 값은 $$[-1,1]$$을 벗어난다.

### 두 LIBERO 설정 {#the-two-libero-configurations}

| | `pi0_libero` | `pi05_libero` |
| --- | --- | --- |
| Action horizon $$H$$ | 50 | 10 |
| 상태를 입력으로 사용 | 예, 토큰 1개 | **아니요** (`discrete_state_input=False`) |
| 추가 delta 변환 | 예 | 아니요 |
| 학습 스텝 | 30,000 | 30,000 |
| 초기 가중치 | `pi0_base` | `pi05_base` |

이 파인튜닝은 [$$\pi_{0.5}$$를 LIBERO에 어떻게 파인튜닝하는가](/notes/ko/pi05-libero-sft/)에 자세히 있다.

## 추론 {#inference}

`sample_actions`는 이미지와 텍스트에 대해 PaliGemma를 한 번만 실행하고 key와 value를 저장한다. 그다음 각 오일러 스텝에서는 action expert만 실행한다.

```python
# src/openpi/models/pi0.py, sample_actions (줄인 것)
_, kv_cache = self.PaliGemma.llm([prefix_tokens, None], ...)

def step(carry):
    x_t, time = carry
    suffix_tokens, ..., adarms_cond = self.embed_suffix(...)
    (_, suffix_out), _ = self.PaliGemma.llm(
        [None, suffix_tokens], ..., kv_cache=kv_cache)
    v_t = self.action_out_proj(suffix_out[:, -self.action_horizon:])
    return x_t + dt * v_t, time + dt      # dt = -1 / num_steps
```

<figure style="margin: 24px 0;" id="figure-6">
  <img src="{{ '/assets/images/research-notes/pi0-pi05-steps.webp' | relative_url }}" alt="오일러 스텝 수에 따른 적분 오차, 데모와의 오차, 지연 시간">
  <figcaption><small><strong>그림 6.</strong> 오일러 스텝 수가 LIBERO 체크포인트에 주는 영향. (a) 같은 노이즈로 100스텝 적분한 해와의 차이. (b) 데모와의 차이. 둘 다 정규화 단위로 앞의 행동 10개를 쓴다. 선은 중앙값, 띠는 학습 관측 64개의 사분위 범위다. 점선은 기본값인 10스텝이다. (c) 배치 크기 1로 GPU 한 대에서 <code>sample_actions</code>를 한 번 부르는 시간의 중앙값.</small></figcaption>
</figure>

- **비용.** 오일러 스텝 하나에 약 1.8~1.9 ms, 한 번만 실행하는 부분에 약 30 ms가 걸린다. 10스텝이면 $$\pi_0$$는 47 ms, $$\pi_{0.5}$$는 50 ms다. $$\pi_0$$ 논문은 RTX 4090과 카메라 3대로 73 ms를 보고한다.
- **정확도.** 스텝을 늘리면 flow의 정확한 해에는 가까워지지만 데모에는 가까워지지 않는다. 데모와의 오차는 1스텝일 때 가장 작다. 1스텝 출력은 아마 행동 분포의 평균에 더 가까워서 제곱 오차가 작아지는 것 같다. 1스텝의 성공률이 더 높다는 뜻은 아니며, 성공률은 측정하지 않았다.

정책은 각 chunk의 일부만 실행한다. $$\pi_0$$ 논문은 0.5초마다, UR5e와 Franka에서는 0.8초마다 새 chunk를 예측한다. OpenPI의 LIBERO 스크립트는 행동 5개를 실행한 뒤 다시 예측한다.

## 어떤 입력이 행동을 바꾸는가 {#which-inputs-change-the-actions}

입력을 한 번에 하나씩 다른 LIBERO 스위트의 학습 예시 것으로 바꾸고, flow 노이즈는 고정했다. 변화량은 원래 action chunk와 새 chunk의 RMSE다.

<figure style="margin: 24px 0;" id="figure-7">
  <img src="{{ '/assets/images/research-notes/pi0-pi05-sensitivity.webp' | relative_url }}" alt="입력 하나를 바꿨을 때 두 LIBERO 체크포인트의 예측 행동 변화">
  <figcaption><small><strong>그림 7.</strong> 입력 하나를 바꾼 뒤 예측 행동의 변화. 학습 관측 64개를 썼다. 막대는 중앙값, 점은 관측 하나다. 행동은 각 모델의 정규화 단위이고 chunk 전체($\pi_0$는 50스텝, $\pi_{0.5}$는 10스텝)를 평균했으므로, 한 모델 안에서만 입력끼리 비교해야 한다.</small></figcaption>
</figure>

두 모델은 정규화 단위와 chunk 길이가 다르고, $$\pi_0$$는 상태에 대한 상대 행동을 예측한다. 그래서 다음 표는 LIBERO에 실제로 보내는 최종 행동(앞 10스텝, 7차원)을 쓴다.

| 바꾼 입력 | $$\pi_0$$, RMSE 중앙값 | $$\pi_{0.5}$$, RMSE 중앙값 |
| --- | ---: | ---: |
| 로봇 상태 | 0.103 | **0** |
| 지시문 | 0.109 | 0.057 |
| 메인 이미지 | 0.131 | 0.144 |
| 손목 이미지 | 0.470 | 0.547 |
| 없음 (데모와의 오차) | 0.063 | 0.025 |

- **`pi05_libero`는 로봇 상태를 쓰지 않는다.** 변화가 정확히 0이며, 설정에서 예상되는 결과다.
- **두 모델 모두 손목 이미지의 영향이 가장 크다.** 다른 스위트의 이미지로 바꾼 이 실험에서의 결과다.
- **$$\pi_0$$에서 상태의 영향은 정규화 단위에서는 크지만 최종 행동에서는 작다.** 네트워크는 행동에서 상태를 뺀 값을 예측하고, 출력 변환이 상태를 다시 더한다. 그래서 변화가 대부분 상쇄된다.

### 같은 장면에서 지시문의 영향 {#effect-of-the-instruction-in-the-same-scene}

다른 스위트의 지시문에는 이미지에 없는 물체가 자주 나온다. 그래서 위 표는 언어의 영향을 실제보다 작게 보일 수 있다. LIBERO-Goal로는 더 나은 실험을 할 수 있다. 과제 10개의 물체와 배치가 같고 목표만 다르기 때문이다. 지시문을 LIBERO-Goal의 다른 과제 것으로 바꿨다(관측 16개, 앞 10스텝, 최종 행동).

| RMSE 중앙값 | $$\pi_0$$ | $$\pi_{0.5}$$ |
| --- | ---: | ---: |
| 변화량, 다른 스위트의 지시문 | 0.189 | 0.081 |
| 변화량, 다른 LIBERO-Goal 과제의 지시문 | 0.272 | 0.135 |
| 데모와의 오차, 올바른 지시문 | 0.065 | 0.024 |
| 데모와의 오차, 다른 LIBERO-Goal 과제 | 0.247 | 0.153 |

두 모델 모두 지시문을 사용한다. 틀렸지만 실행할 수 있는 목표를 주면 행동이 데모에서 뚜렷이 멀어진다.

이 실험들은 네트워크가 한 스텝에서 무엇을 읽는지 보여 준다. 폐루프(closed-loop)에서 정책이 어떻게 움직이는지는 보여 주지 않는다.

## 논문과 코드의 차이 {#differences-between-the-papers-and-the-code}

| 항목 | 논문 | OpenPI |
| --- | --- | --- |
| Flow 시간 | $$\tau=0$$이 노이즈 | `time = 1`이 노이즈 |
| $$\pi_0$$: 행동 차원 | 18로 패딩 | 32로 패딩 |
| $$\pi_0$$: Attention head 수 | 18 | 8 |
| $$\pi_{0.5}$$: 하위 과제 예측 | 있음 | 없음 |
| $$\pi_{0.5}$$: 텍스트와 FAST 손실 | 있음 | 없음. README에 flow matching head만 지원한다고 나온다 |
| $$\pi_{0.5}$$ 가중치의 학습 | 위의 두 단계 | README에 따르면 knowledge insulation |
| $$\pi_{0.5}$$: 상태 입력 | 항상 프롬프트에 포함 | 끌 수 있고, LIBERO에서는 꺼져 있다 |

따라서 OpenPI로 얻은 결과는 하위 수준 정책의 결과이며, $$\pi_{0.5}$$ 시스템 전체의 결과가 아니다.

## 구현에서 주의할 점 {#implementation-pitfalls}

1. **시간 방향.** 코드를 논문과 비교할 때는 $$\tau = 1 - \texttt{time}$$으로 바꾸고 속도의 부호를 뒤집는다.
2. **`pi05_libero`의 상태.** 상태를 바꾸거나 흔들어도 아무 일도 일어나지 않는다. 쓰려면 `discrete_state_input=True`로 설정하고 다시 학습해야 한다.
3. **상태 번호 −1.** 정규화한 값이 −1보다 작으면 0번이 아니라 `-1`로 적힌다. LIBERO 상태 10,087개에서 값의 0.99%가 해당했다.
4. **Delta 행동.** LIBERO의 행동은 이미 상대값이다. 그래도 `pi0_libero`는 상태를 뺀다(`extra_delta_transform=True`). 체크포인트가 그렇게 학습되었기 때문이다. 쓰는 체크포인트의 설정을 그대로 유지한다.
5. **정규화 통계.** 체크포인트와 함께 저장된 통계를 쓴다. 정규화 단위의 오차는 $$\pi_0$$와 $$\pi_{0.5}$$ 사이에서 비교할 수 없다.
6. **이미지 방향.** 평가 스크립트는 LIBERO 이미지를 180° 돌린다. 원본 이미지는 상하로만 뒤집혀 있으므로, 모델은 학습과 평가 모두에서 좌우가 뒤집힌 장면을 본다.
7. **Action horizon.** `pi0_libero`는 행동 50개, `pi05_libero`는 10개를 예측한다. 같은 스텝 수로 비교한다.

## 어떤 체크포인트를 쓸까 {#which-checkpoint-to-use}

| 목적 | 선택 |
| --- | --- |
| LIBERO 베이스라인 | `pi05_libero`. 상태를 쓰지 않는다고 밝힌다 |
| 입력으로서의 로봇 상태 연구 | `pi0_libero`, 또는 상태를 넣어 다시 학습한 $$\pi_{0.5}$$ |
| 새 로봇에 파인튜닝 | `pi05_base` 또는 `pi0_base`. 정규화 통계를 새로 계산한다 |
| 하위 과제 예측 연구 | OpenPI만으로는 할 수 없다 |

## 측정 프로토콜 {#measurement-protocol}

공개된 벤치마크가 아니라 저장된 관측으로 직접 한 진단 실험이다.

| 항목 | 설정 |
| --- | --- |
| 데이터 | [`modified_libero_rlds`](https://huggingface.co/datasets/openvla/modified_libero_rlds). OpenPI의 변환 스크립트가 읽는 데이터셋이다. 에피소드 1,693개, 273,465스텝으로 OpenPI의 [학습 데이터셋](https://huggingface.co/datasets/physical-intelligence/libero)과 같다 |
| 관측 | 64개. 스위트마다 16개씩 서로 다른 에피소드에서 뽑았고, 스위트당 과제 6~9개를 포함한다. 에피소드에 50스텝 이상 남은 시점만 써서 끝부분은 포함하지 않는다 |
| 입력 처리 | OpenPI의 변환과 각 체크포인트의 정규화 통계. 증강 없음. 저장된 이미지가 이미 회전되어 있어 추가 회전 없음 |
| Flow 노이즈 | 관측마다 고정된 샘플 하나 |
| 지연 시간 | `sample_actions` 30회 호출. 데이터 처리와 네트워크 전송은 제외 |

절차를 두 가지로 확인했다. 관측 64개는 이미지, 상태, action chunk, 지시문이 모두 원본 데이터셋과 정확히 일치한다. 스위트마다 하나씩 관측 4개는 OpenPI의 `Policy.infer`로 10스텝 출력을 다시 계산했다. 이 노트의 값과의 RMSE가 정규화 단위로 0.005보다 작았다. 지연 시간은 다시 측정하지 않았다.

## 이 노트에서 확인하지 않은 것 {#what-this-note-did-not-check}

- 시뮬레이션이나 실제 로봇에서의 성공률
- OpenPI에 없는 사전 학습 데이터와 코드
- LIBERO 학습 데이터 밖의 관측
- 실행해 보지 않은 PyTorch 구현

## 참고 문헌과 재현 정보 {#references-and-reproducibility}

- 논문과 코드: 각 모델의 출처 줄 참고. 코드 커밋: `215abfb217dbac7d5f1273282331b9b1866c0479`.
- Knowledge insulation: [Driess et al., 2025](https://arxiv.org/abs/2505.23705)
- 주요 파일: [`pi0.py`](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/pi0.py), [`gemma.py`](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/gemma.py), [`tokenizer.py`](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/tokenizer.py), [`transforms.py`](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/transforms.py), [`config.py`](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/training/config.py), [LIBERO 평가](https://github.com/Physical-Intelligence/openpi/blob/main/examples/libero/main.py)
- 측정: JAX 구현과 공개된 체크포인트. [측정 프로토콜](#measurement-protocol) 참고.
- 그래프 스타일과 색: [figures4papers](https://github.com/ChenLiu-1996/figures4papers) (CC BY-NC 4.0). 그리기 코드는 새로 작성했다. 글씨: 개념도는 나눔펜, 그래프는 나눔스퀘어, 기호는 LaTeX.
