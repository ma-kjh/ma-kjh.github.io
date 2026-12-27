---
layout: research-notes
title: "π₀와 π₀.₅의 학습 과정: Pre-training, Post-training, RL"
math_title: '$\pi_0$와 $\pi_{0.5}$의 학습 과정: Pre-training, Post-training, RL'
subtitle: "단계별 데이터, 배치, 손실, 학습하는 파라미터, 그리고 SFT 이후 RL이 더하는 것"
note_authors:
  - name: "Jeonghyeon Kim"
    url: "https://ma-kjh.github.io/"
date: 2026-12-27
kind: "연구 노트"
topic: "VLA"
math: true
summary: "두 모델의 각 학습 단계가 무엇을 쓰고 무엇을 최적화하는지, 배치를 어떻게 만드는지, 파인튜닝한 정책을 RL로 개선하는 8가지 방법."
tags: ["VLA", "Flow Matching", "Pre-training", "Post-training", "Reinforcement Learning"]
lang: ko
translation_of: /notes/pi0-pi05-training/
permalink: /notes/ko/pi0-pi05-training/
---

$$\pi_0$$와 $$\pi_{0.5}$$는 VLA(vision-language-action) 정책이다. 카메라 이미지, 로봇 상태, 언어 지시문을 입력으로 받아 로봇 행동 $$H$$개의 묶음(action chunk)을 출력한다.

$$
a_{t:t+H-1} \sim \pi_\theta(\,\cdot \mid o_t, \ell\,), \qquad o_t = (I_t,\, q_t)
$$

- $$I_t$$: 카메라 이미지, $$q_t$$: 로봇 상태, $$\ell$$: 지시문
- $$a_{t:t+H-1}$$: action chunk
- $$\theta$$: VLM(vision-language model)과 그보다 작은 action expert의 가중치

이 노트는 $$\theta$$를 어떻게 얻는지 설명한다. 구조, 추론, OpenPI 코드는 [함께 보는 노트](/notes/ko/pi0-pi05-openpi/)에 있다. 논문이 보고한 것, 코드가 하는 것, 내가 측정한 것, 내가 추론한 것을 구분해서 적는다.

**두 논문은 "post-training"을 다른 뜻으로 쓴다.** $$\pi_0$$ 논문에서는 downstream 과제 하나에 대한 파인튜닝이다. $$\pi_{0.5}$$ 논문에서는 두 번째 범용 학습 단계이며, 이때 action expert도 추가한다. 내 과제에 대한 파인튜닝은 그다음이다. 두 논문 모두 강화 학습(RL)은 쓰지 않는다.

## 전체 흐름 {#overview}

<figure style="margin: 24px 0;" id="figure-1">
  <img src="{{ '/assets/images/research-notes/pitrain-pipeline.webp' | relative_url }}" alt="pi0와 pi0.5의 pre-training과 post-training, 그리고 선택적인 RL">
  <figcaption><small><strong>그림 1.</strong> 학습 단계. 왼쪽 두 열은 논문의 내용이고, 세 번째 열은 이 모델들에 RL을 적용한 후속 연구를 요약한 것이다.</small></figcaption>
</figure>

| | $$\pi_0$$ pre-training | $$\pi_0$$ post-training | $$\pi_{0.5}$$ pre-training | $$\pi_{0.5}$$ post-training |
| --- | --- | --- | --- | --- |
| <span style="white-space:nowrap">출발점</span> | PaliGemma VLM, 무작위 expert | 사전 학습된 $$\pi_0$$ | PaliGemma VLM | 사전 학습된 VLM, 무작위 expert |
| <span style="white-space:nowrap">스텝 수</span> | 70만 | 보고 없음 | 28만 | 8만 |
| <span style="white-space:nowrap">데이터</span> | 여러 로봇과 과제 | downstream 과제 하나 | 로봇, 하위 과제, 웹 | 가정용 로봇, 하위 과제, 웹, 언어 지시 |
| 손실 | Flow matching | Flow matching | 다음 토큰 예측 | 다음 토큰 예측과 flow matching |
| <span style="white-space:nowrap">행동 형식</span> | 연속값 | 연속값 | FAST 토큰 | FAST 토큰과 연속값 |
| 목적 | 폭넓은 물리적 기술 | 한 과제를 능숙하게 수행 | 폭넓은 기술과 의미 이해 | 가정 환경에 특화, 빠른 연속 행동 |

FAST는 action chunk를 이산 토큰으로 바꾸는 토크나이저다. 이산 코사인 변환(DCT), 양자화, BPE(byte-pair encoding)를 차례로 적용한다([Pertsch et al., 2025](https://arxiv.org/abs/2501.09747)).

## 단계마다 무엇을 학습하는가 {#what-is-trained-in-each-stage}

두 모델의 트랜스포머 구성은 같다. 폭 2048의 VLM과, 폭 1024에 파라미터 약 3억 개인 action expert이며, 둘 다 18층이다. 단계마다 어느 부분이 있고 어떤 손실이 거기에 닿는지가 다르다.

<figure style="margin: 24px 0;" id="figure-2">
  <img src="{{ '/assets/images/research-notes/pitrain-grad.webp' | relative_url }}" alt="pi0, pi0.5 post-training, knowledge insulation의 손실과 그래디언트 경로">
  <figcaption><small><strong>그림 2.</strong> 손실과 그래디언트. 검은 화살표: expert가 VLM의 key와 value를 읽는다. 빨간색과 초록색 화살표: 그래디언트. $\pi_{0.5}$ 논문에는 stop-gradient에 대한 언급이 없어서, 가운데 그림에서는 flow 손실이 VLM까지 닿는 것으로 그렸다.</small></figcaption>
</figure>

- **$$\pi_0$$.** Flow matching 손실만 있다. expert를 직접 갱신하고, attention 층을 거쳐 VLM도 갱신한다.
- **$$\pi_{0.5}$$ pre-training.** 모델은 평범한 자기회귀(autoregressive) VLM이다. 행동도 텍스트 같은 토큰이므로 cross-entropy 손실 하나로 모두 학습한다.
- **$$\pi_{0.5}$$ post-training.** 무작위 가중치의 expert를 추가한다. attention mask로 두 행동 형식을 분리한다. expert는 이미지, 프롬프트, 상태는 보지만 FAST 토큰은 보지 못한다. 정답을 읽지 못하게 막는 것이다.
- **Knowledge insulation (KI).** expert에서 나온 그래디언트가 VLM에 닿기 전에 막는다. VLM은 FAST 손실로 행동을 배운다.

### Knowledge insulation {#knowledge-insulation}

**출처:** Driess et al., *Knowledge Insulating Vision-Language-Action Models: Train Fast, Run Fast, Generalize Better*, 2025. [논문](https://arxiv.org/abs/2505.23705)

KI는 $$\pi_{0.5}$$의 두 단계를 하나로 합친다. OpenPI README에 따르면 공개된 $$\pi_{0.5}$$ 체크포인트는 이 방법으로 학습했다. 따라서 논문의 28만 + 8만 스텝 방식과 정확히 같지는 않다. 관련된 결과는 세 가지다.

- Flow matching만 쓰는 $$\pi_0$$는 table bussing에서 비슷한 성능에 도달하는 데 7.5배 많은 스텝이 필요하다.
- 새로 추가한 무작위 expert의 그래디언트는 지시문을 따르는 능력을 해친다. stop-gradient를 쓰면 나아진다.
- VLM을 완전히 고정하면 실패한다(셔츠 접기 실험에서 0%). VLM의 특징이 로봇 데이터로 학습된 적이 없기 때문이다.

## Pre-training {#pre-training}

### $$\boldsymbol{\pi_0}$$ {#pi0-pre}

**출처:** Black et al., $$\pi_0$$: *A Vision-Language-Action Flow Model for General Robot Control*, 2024. [논문](https://arxiv.org/abs/2410.24164) · [코드](https://github.com/Physical-Intelligence/openpi)

**학습 예시 하나는 에피소드가 아니라 한 시점(time step)이다.** 즉 $$(o_t, A_t)$$ 쌍이며, $$A_t = a_{t:t+H-1}$$이고 $$H = 50$$이다.

**데이터.** 저자들의 자체 데이터 9억 300만 시점(한 팔 1억 600만, 두 팔 7억 9700만)과 공개 데이터셋(OXE, Bridge v2, DROID)을 쓴다. 공개 데이터셋은 전체 혼합의 9.1%다. 자체 데이터의 과제는 68개다. 과제의 범위는 넓다. "bussing" 하나에 여러 종류의 그릇, 컵, 쓰레기가 들어간다.

| 로봇 | 카메라 | 상태 차원 | 행동 차원 |
| --- | ---: | ---: | ---: |
| UR5e | 2 | 7 | 7 |
| Bimanual UR5e | 3 | 14 | 14 |
| Franka | 2 | 8 | 8 |
| Bimanual Trossen | 3 | 14 | 14 |
| Bimanual ARX, AgileX | 3 | 14 | 14 |
| Mobile Trossen, ARX | 3 | 14 | 16 |
| Mobile Fibocom | 3 | 14 | 17 |

**손실.** 노이즈 $$\epsilon \sim \mathcal{N}(0, I)$$와 flow 시간 $$\tau$$에 대해 다음과 같다.

$$
\mathcal{L}_{\text{flow}} = \mathbb{E}\,\big\| v_\theta(\tau A_t + (1-\tau)\epsilon,\ \tau,\ o_t, \ell) - (A_t - \epsilon) \big\|^2
$$

$$\tau$$는 작은 값, 즉 노이즈가 큰 쪽을 더 자주 뽑는 베타(Beta) 분포에서 뽑는다.

**다양한 데이터를 쓰는 이유.** 논문에 따르면 pre-training 데이터는 품질이 조금 낮더라도 많은 과제와, 과제마다 다양한 행동을 담아야 한다. 그래야 실수에서 회복하는 법을 배운다. 깔끔한 데모에는 이런 장면이 거의 없다.

### $$\boldsymbol{\pi_{0.5}}$$ {#pi05-pre}

**출처:** Physical Intelligence et al., $$\pi_{0.5}$$: *a Vision-Language-Action Model with Open-World Generalization*, 2025. [논문](https://arxiv.org/abs/2504.16054) · [코드](https://github.com/Physical-Intelligence/openpi)

목표는 데이터에 없는 집에서 동작하는 것이다. 여러 종류의 데이터를 함께 학습한다.

| <span style="white-space:nowrap">데이터</span> | 내용 | <span style="white-space:nowrap">예측 대상</span> | <span style="white-space:nowrap">Pre</span> | <span style="white-space:nowrap">Post</span> |
| --- | --- | --- | :---: | :---: |
| MM | 이동형 로봇(mobile manipulator). 집 약 100곳에서 약 400시간 | 행동 | ✓ | ✓ |
| ME | 여러 집에서 모은 고정형 로봇 팔 | 행동 | ✓ | ✓ |
| CE | 연구실의 여러 로봇, 그리고 OXE | 행동 | ✓ | |
| HL | 로봇 데이터에 붙인 하위 과제 라벨과 바운딩 박스 | 텍스트 | ✓ | 여러 환경 데이터 부분만 |
| WD | 웹 데이터: 캡션, 질의응답, 물체 위치 찾기 | 텍스트 | ✓ | ✓ |
| VI | 언어 지시(verbal instructions): 사람이 로봇에게 말로 한 단계씩 지시한 데이터 | 텍스트(하위 과제) | | ✓ |

Pre-training 예시의 97.6%는 집안일을 하는 이동형 로봇의 데이터가 아니다. 목표 로봇의 데이터는 전체의 작은 일부다.

**손실.** 다음 토큰에 대한 cross-entropy다. 단어, 박스 좌표, FAST 행동 토큰에 똑같이 적용한다. Flow matching도 action expert도 없다.

**프롬프트.** 상태를 텍스트로 적는다. 목표가 관절 자세인지 엔드 이펙터 자세인지도 프롬프트에 적어서, 두 종류의 행동 데이터를 한 모델로 학습한다.

## Post-training {#post-training}

### $$\boldsymbol{\pi_0}$$: 한 과제에 대한 파인튜닝 {#pi0-post}

사전 학습된 모델을 목표 과제의 더 작은 데이터셋으로 파인튜닝한다. 가장 쉬운 과제는 약 5시간, 가장 복잡한 과제는 100시간 이상의 데이터가 필요하다. 데이터는 일관되고 능숙한 한 가지 전략을 보여야 한다.

이것이 SFT(supervised fine-tuning)다. 손실은 그대로이고, 데이터 분포만 넓은 것에서 좁은 것으로 바뀐다. 논문에 따르면 사전 학습된 모델을 파인튜닝한 쪽이 처음부터 학습한 쪽보다 대체로 좋고, 많게는 2배까지 차이 난다.

### $$\boldsymbol{\pi_{0.5}}$$: 두 번째 범용 단계 {#pi05-post}

손실은 두 행동 형식을 합친다.

$$
\mathcal{L} = \mathcal{L}_{\text{text}} + \alpha\, \mathcal{L}_{\text{flow}}, \qquad \alpha = 10
$$

$$\mathcal{L}_{\text{text}}$$에는 FAST 토큰도 들어간다. Pre-training과 비교해 네 가지가 바뀐다.

1. **Action expert를 추가한다.** FAST 토큰을 하나씩 디코딩하면 느리다. expert는 flow 10스텝으로 chunk 전체를 출력한다.
2. **연구실 데이터(CE)를 뺀다.** 집과 이동형 로봇에 집중하기 위해서다.
3. **로봇 데이터를 거른다.** 성공했고 길이가 기준보다 짧은 에피소드만 남긴다.
4. **언어 지시(VI)를 추가한다.** 다음에 어떤 하위 과제를 할지 가르친다. 이동형 로봇의 상위 수준(high-level) 예시 중 약 11%다.

웹 데이터는 계속 쓴다. 모델의 의미 지식을 유지하기 위해서다.

### 내 과제에 대한 파인튜닝 {#downstream}

그다음 OpenPI는 flow matching 손실만으로 SFT를 한다. `pi05_libero`는 `pi05_base`에서 시작해 모든 가중치를 배치 크기 256으로 30,000스텝 학습한다. `pi0_libero`는 기본 배치 크기인 32를 쓴다. LIBERO 학습 방법은 [별도 노트](/notes/ko/pi05-libero-sft/)에 있다.

## 배치를 만드는 방법 {#how-a-batch-is-built}

**보고되지 않은 것.** 두 논문 모두 배치 크기, 학습률, 배치 안에서 각 데이터의 정확한 비율을 밝히지 않았다. $$\pi_0$$는 가중치 규칙을, $$\pi_{0.5}$$는 위의 97.6%만 알려 준다. 이 절의 나머지는 논문의 손실과 OpenPI 코드를 합쳐 정리한 것이다.

### 서로 다른 과제를 한 배치에 넣기 {#different-tasks-in-one-batch}

과제마다 별도의 경로를 둘 필요가 없다. 모든 예시의 형태가 같고, 어떤 손실을 적용할지는 mask가 정한다. KI 논문은 이를 식으로 적었다.

$$
\mathcal{L} = -\sum_{j} M^{\ell}_j \log p_\theta(x_{j+1} \mid x_{1:j}) \;+\; \alpha\, M^{\text{act}}\, \big\| \omega - a_{1:H} - f_\theta(a^{\tau}_{1:H}) \big\|^2
$$

- $$M^{\ell}_j$$: 토큰 $$j+1$$이 예측 대상이면 1, 입력이면 0
- $$M^{\text{act}}$$: 예시에 행동이 있으면 1
- $$\omega$$: 노이즈. $$\pi_0$$와 부호 규약이 다르지만 같은 모델이다

<figure style="margin: 24px 0;" id="figure-3">
  <img src="{{ '/assets/images/research-notes/pitrain-batch.webp' | relative_url }}" alt="섞인 배치 안의 네 가지 예시와 각각의 입력, 예측 대상">
  <figcaption><small><strong>그림 3.</strong> 예시의 종류와 각각이 받는 손실. 논문에는 배치 그림이 없어서 본문을 바탕으로 직접 그렸다. 행은 합쳐질 수 있다. 하위 과제 라벨이 있는 에피소드에서는 명령으로 하위 과제를, 하위 과제로 행동을 예측한다. 로봇 이미지는 LIBERO에서 가져온 대체 이미지다.</small></figcaption>
</figure>

세 가지 규칙으로 예시들의 형태를 맞춘다.

- **이미지:** 없는 카메라는 mask로 가린다.
- **행동과 상태:** 차원이 작은 로봇은 0으로 채운다. $$\pi_0$$ 논문은 18차원, OpenPI는 32차원이다.
- **정규화:** $$\pi_{0.5}$$는 데이터셋별로 각 행동 차원을 1%, 99% 분위수로 $$[-1, 1]$$에 맞춘다. 움직임 범위가 다른 로봇도 비교할 수 있게 된다.

### 과제별 등장 비율 {#how-often-each-task-appears}

$$\pi_0$$는 샘플이 $$n$$개인 과제-로봇 조합에 가중치 $$n^{0.43}$$을 준다. 시점을 균일하게 뽑으면 $$n^{1}$$, 과제를 똑같은 비율로 뽑으면 $$n^{0}$$에 해당한다. 0.43이면 데이터가 100배 많은 과제도 $$100^{0.43} \approx 7$$배만 자주 나온다.

**OpenPI는 LIBERO에 이 규칙을 쓰지 않는다.** 데이터 로더는 모든 시점을 섞어 배치로 자른다. 그래서 긴 에피소드의 비중이 커진다. 데이터셋의 메타데이터로 이 비율을 계산하고, 실제 샘플에 토크나이저를 돌려 봤다.

<figure style="margin: 24px 0;" id="figure-4">
  <img src="{{ '/assets/images/research-notes/pitrain-libero.webp' | relative_url }}" alt="배치 256개 안의 LIBERO 과제별 기대 샘플 수, 프롬프트와 FAST 행동 토큰의 수">
  <figcaption><small><strong>그림 4.</strong> (a) 크기 256인 배치에 들어가는 과제별 기대 샘플 수. OpenPI LIBERO 데이터셋의 273,465개 시점 전체로 계산했다. 막대 하나가 40개 과제 중 하나이고, 아래 숫자는 스위트별 합계다. (b) 샘플 400개의 토큰 수. 과제마다 에피소드 1개에서 10개씩 뽑았다. FAST는 10스텝과 50스텝 chunk이며 delta 변환은 적용하지 않았다. 상자: 중앙값과 사분위 범위, 수염: 최솟값과 최댓값.</small></figcaption>
</figure>

- **LIBERO-10(Long)이 배치의 37%를 차지한다.** 40개 과제 중 10개일 뿐이다. 과제 하나당 평균 3.9~11.9개가 들어간다.
- $$n^{0.43}$$ 규칙을 쓰면 LIBERO-10의 비율은 30%, 똑같은 비율이면 25%가 된다.
- 배치 크기 256으로 30,000스텝이면 데이터셋을 약 28번 도는 셈이다.
- **에피소드 끝을 넘어가는 chunk**는 마지막 행동을 반복해 채우고, 손실에서 가리지 않는다. $$H = 10$$에서는 샘플의 5.6%, $$H = 50$$에서는 30%가 해당한다.
- FAST는 $$10 \times 7 = 70$$개 값의 chunk를 중앙값 15개 토큰으로, 350개 값의 chunk를 85개 토큰으로 줄인다.

### 예시 하나를 토큰으로 보기 {#one-example-as-tokens}

OpenPI의 FAST 토크나이저를 보면 입력과 예측 대상이 어떻게 한 시퀀스에 들어가는지 알 수 있다.

```python
# src/openpi/models/tokenizer.py, FASTTokenizer.tokenize (줄인 것)
prefix  = f"Task: {text}, State: {state_bins};\n"       # 입력
postfix = "Action: " + fast_tokens + "|"                # 예측 대상
ar_mask   = [0] * len(prefix) + [1] * len(postfix)      # 1: causal attention
loss_mask = [False] * len(prefix) + [True] * len(postfix)
```

OpenPI에서 이 경로는 $$\pi_0$$-FAST에만 있다. $$\pi_{0.5}$$에는 flow matching 손실만 구현되어 있다.

## 각 요소의 효과 {#what-each-ingredient-changes}

논문이 보고한 결과다. 값이 대부분 막대그래프로만 나와 있어서 방향만 적는다.

| 요소 | 보고된 효과 |
| --- | --- |
| ME, CE 데이터 ($$\pi_{0.5}$$) | 하나만 빼도 처음 보는 집에서 성능이 뚜렷이 떨어진다. 둘 다 빼면 더 나쁘다 |
| 웹 데이터 ($$\pi_{0.5}$$) | 전체 과제 점수에는 유의한 차이가 없다. 빼면 처음 보는 종류의 물체에서 뚜렷이 나빠지고, 하위 과제 예측도 나빠진다 |
| 하위 과제 예측, HL ($$\pi_{0.5}$$) | 없으면 크게 나빠진다 |
| 언어 지시, VI ($$\pi_{0.5}$$) | 없으면 상위 수준 정책이 크게 약해진다 |
| 학습한 집의 수, 3에서 104 ($$\pi_{0.5}$$) | 늘릴수록 좋아진다. 104곳이면 테스트하는 집에서 학습한 모델과 비슷하다 |
| 학습에 FAST 토큰 사용 | Flow matching만 쓸 때보다 학습이 빠르다 |
| Stop-gradient (KI) | 지시문을 더 잘 따른다 |
| Pre-training ($$\pi_0$$) | 파인튜닝 후 성능이 높다. 데이터가 적을 때 특히 그렇다 |

## SFT 다음: 강화 학습 {#after-sft-reinforcement-learning}

### SFT만으로 부족한 이유 {#why-sft-is-not-enough}

SFT는 데모를 모방한다. 그래서 세 가지가 빠진다.

- **성공을 최적화하지 않는다.** 중요하지 않은 시점과 부품을 끼우는 순간을 손실이 똑같이 다룬다.
- **실패에서 배우지 못한다.** 작은 오차가 쌓이면 데모에 없는 상태에 도달한다.
- **속도가 시연자의 속도에 묶인다.**

RL은 대신 기대 누적 보상을 최대화한다.

$$
J(\theta) = \mathbb{E}_{\pi_\theta}\Big[\textstyle\sum_t \gamma^t r_t\Big]
$$

보상 $$r_t$$는 대개 희소하다(sparse). 성공하면 1이고 아니면 0이거나, 성공할 때까지 스텝마다 비용 1을 준다. **그래도 SFT가 먼저다.** 정책이 한 번도 성공하지 못하면 희소한 보상에는 신호가 없다. $$\pi_{\mathrm{RL}}$$은 LIBERO의 모든 과제에서 성공률이 0보다 크도록 데모를 최소 40개 쓴다. EXPO-FT는 성공률이 약 40%가 될 때까지 파인튜닝한 뒤 RL을 시작한다.

### Flow matching에서 RL이 더 어려운 이유 {#why-flow-matching-makes-rl-harder}

PPO 같은 정책 경사(policy gradient) 방법에는 확률 $$\log \pi_\theta(a \mid o)$$가 필요하다. Flow 정책은 속도를 여러 스텝 적분해 행동을 만들기 때문에, 이 확률을 적당한 비용으로 바로 계산할 수 없다. critic의 그래디언트를 모든 flow 스텝으로 역전파하는 방법은 비싸고 불안정할 수 있다. 아래 방법들은 서로 다른 지점에서 이 문제를 피한다.

<figure style="margin: 24px 0;" id="figure-5">
  <img src="{{ '/assets/images/research-notes/pitrain-rlmap.webp' | relative_url }}" alt="RL이 작용할 수 있는 다섯 지점: 조건, 가중치, 시작 노이즈, 출력, 학습 데이터">
  <figcaption><small><strong>그림 5.</strong> RL이 flow matching VLA의 행동을 바꿀 수 있는 다섯 지점과, 이 노트에서 다루는 방법.</small></figcaption>
</figure>

### 1. $$\boldsymbol{\pi_{\mathrm{RL}}}$$: flow 스텝마다 무작위성을 넣는다 {#pirl}

**출처:** Chen et al., $$\pi_{\mathrm{RL}}$$: *Online RL Fine-tuning for Flow-based Vision-Language-Action Models*, 2025. [논문](https://arxiv.org/abs/2510.25889) · [문서와 코드](https://rlinf.readthedocs.io/en/latest/rst_source/resources/publications/pi_rl.html)

자세한 내용: [VLA 정책을 위한 PPO](/notes/ko/ppo-vla-pi0/).

- **아이디어.** Flow 스텝에 가우시안 노이즈를 더한다. 그러면 각 스텝의 확률 밀도를 알 수 있어 PPO를 쓸 수 있다. Flow-Noise 방식은 스텝 크기 $$\delta$$와 학습한 노이즈 크기 $$\sigma$$로 다음과 같이 쓴다.

$$
A^{\tau+\delta} \sim \mathcal{N}\big(A^\tau + \delta\, v_\theta(A^\tau, \tau, o),\ \sigma^2(A^\tau, o)\big)
$$

- Flow-SDE 방식은 정해진 노이즈 스케줄을 쓰고, 행동 분포가 그대로 유지되도록 drift를 보정한다.
- **학습 대상:** action expert(3억 개). VLM은 고정한다. 여기서 고정이 통하는 것은 아마 SFT가 VLM을 이미 로봇 데이터에 맞췄기 때문일 것이다. critic은 $$V(o)$$를 추정하며, $$\pi_{0.5}$$에서는 VLM 출력에, $$\pi_0$$에서는 expert에 붙인다.
- **배치:** 병렬 시뮬레이터 64개에서 모은 on-policy 롤아웃. 미니배치는 chunk 2048개다. chunk의 보상은 스텝 보상의 합이다.
- **효과:** SFT 데이터가 적을 때 크게 좋아진다(그림 6). LIBERO에서 PPO가 GRPO보다 좋다. $$\pi_{0.5}$$ 기준 97.9% 대 91.5%다.

### 2. FPO: flow 손실을 확률 대신 쓴다 {#fpo}

**출처:** Lyu et al., *Reinforcement Fine-Tuning of Flow-Matching Policies for Vision-Language-Action Models*, 2025. [논문](https://arxiv.org/abs/2510.09976)

- **아이디어.** 어떤 행동의 flow 손실이 줄었다면 그 행동의 확률이 커진 것이다. 이전 정책과 새 정책의 손실 차이를 표준화한 값 $$z_t$$로 PPO의 확률비를 대신한다: $$\rho_t = \exp(\beta z_t)$$.
- **효과:** $$\pi_0$$로 LIBERO 평균 87.2%. 논문의 다른 베이스라인은 $$\pi_0$$-FAST(85.5%)를 빼면 최고 81.0%다. $$\pi_{\mathrm{RL}}$$과 설정이 달라서 숫자를 서로 비교할 수 없다.

### 3. Q-VGM: critic의 그래디언트를 국소적으로 따라간다 {#qvgm}

**출처:** Wang et al., *Q-VGM: Q-Guided Value-Gradient Matching for Offline-to-Online RL of Flow-Matching VLA Policies*, 2026. [논문](https://arxiv.org/abs/2606.08015)

- **아이디어.** critic $$Q(s, A)$$가 chunk에 점수를 매긴다. 행동에 대한 $$Q$$의 그래디언트를 따라가면 조금 더 좋은 chunk가 나온다. expert는 그쪽을 향하도록 고친 속도를 배운다. 후반 flow 스텝에서만 하고, flow 전체로 역전파하지 않는다.
- **학습 대상:** $$\pi_{0.5}$$의 action expert와 critic. 먼저 저장된 롤아웃으로 오프라인 학습을 하고, 그다음 온라인으로 학습한다.
- **효과:** LIBERO 평균이 84.6%에서 오프라인만으로 90.7%(스위트당 롤아웃 150개), 온라인까지 하면 98.4%가 된다. 95%에 도달하는 데 필요한 에피소드가 on-policy RL의 5.3분의 1이다.

### 4. RECAP: 어떤 행동이 좋았는지 정책에 알려 준다 {#recap}

**출처:** Physical Intelligence et al., $$\pi^*_{0.6}$$: *a VLA That Learns From Experience*, 2025. [논문](https://arxiv.org/abs/2511.14759)

- **아이디어.** 모든 데이터로 가치 함수를 학습한다. 그리고 $$N = 50$$스텝 앞을 보고 각 chunk의 advantage를 계산한다.

$$
A(o_t, a_t) = \sum_{t'=t}^{t+N-1} r_{t'} + V(o_{t+N}) - V(o_t)
$$

- 이 값이 과제별 기준보다 크면 입력에 "Advantage: positive"를, 아니면 "Advantage: negative"를 붙인다. 정책은 좋은 데이터와 나쁜 데이터 모두로 평범한 지도 학습을 한다. 테스트할 때는 항상 "positive"를 넣는다.
- **학습 대상:** 모델 전체($$\pi_{0.5}$$의 후속인 $$\pi_{0.6}$$). RECAP은 이 방법을 **pre-training부터** 적용한다. 즉 첫 단계부터 오프라인 RL이다.
- **배치:** 데모, 자율 롤아웃, 사람의 교정. 이전 반복에서 모은 것도 모두 유지한다. 교정은 항상 positive로 둔다. 파인튜닝에서는 롤아웃 데이터의 약 40%가 positive가 된다. 예시의 30%에서는 이 라벨을 뺀다. 반복마다 사전 학습된 체크포인트에서 다시 시작해 드리프트를 막는다.
- **효과:** 오프라인 RL + SFT와 비교해 다양한 빨래 접기와 에스프레소에서 처리량이 2배 넘게 늘고, 실패는 약 절반으로 준다. 논문의 실험에서 같은 데이터를 쓴 AWR과 PPO는 뚜렷이 나빴다.

### 5. DSRL: 시작 노이즈를 고른다 {#dsrl}

**출처:** Wagenmaker et al., *Steering Your Diffusion Policy with Latent Space Reinforcement Learning*, 2025. [논문](https://arxiv.org/abs/2506.15799) · [코드](https://github.com/ajwagen/dsrl)

- **아이디어.** 네트워크가 고정되어 있으면 시작 노이즈가 행동을 결정한다. 작은 actor가 어떤 노이즈가 성공으로 이어지는지 배운다.
- **학습 대상:** 작은 actor와 critic뿐이다. VLA는 블랙박스로 둔다.
- **실제 로봇에서 $$\pi_0$$에 적용한 효과:** 토스터 켜기는 80에피소드 후 5/20에서 18/20으로, 숟가락을 접시에 놓기는 65에피소드 후 15/20에서 19/20으로 올랐다.
- **한계:** 주로 정책이 이미 만들 수 있는 행동 중에서 고른다.

### 6. RL Token: 압축된 특징 위의 작은 actor {#rlt}

**출처:** Xu et al., *RL Token: Bootstrapping Online RL with Vision-Language-Action Models*, 2026. [논문](https://arxiv.org/abs/2604.23073) · [프로젝트](https://pi.website/research/rlt)

- **아이디어.** 인코더가 VLA의 특징을 벡터 하나 $$z_{rl}$$로 압축한다. 작은 actor는 $$z_{rl}$$, 상태, VLA가 제안한 chunk $$\tilde a$$를 받아 다듬은 chunk를 출력한다. 손실은 제안에서 멀어지지 않게 한다.

$$
\mathcal{L}_\pi = \mathbb{E}\big[-Q(x, a) + \beta\, \| a - \tilde a \|^2\big]
$$

- **학습 대상:** 2~3층짜리 작은 네트워크 두 개. VLA($$\pi_{0.6}$$)는 고정한다.
- **배치:** 리플레이 버퍼. VLA로 미리 모은 데이터, 온라인 롤아웃, 필요하면 사람의 교정이 들어간다.
- **효과:** 끼우기와 조이기 과제 4개의 정밀한 구간에서 최대 3배 빨라진다. 로봇 데이터는 15분에서 5시간이다. 한 나사 과제는 20%에서 65%로 올랐다.

### 7. EXPO-FT: 고친 다음 가장 좋은 것을 고른다 {#expo}

**출처:** Dong et al., *EXPO-FT: Sample-Efficient Reinforcement Learning Finetuning for Vision-Language-Action Models*, 2026. [논문](https://arxiv.org/abs/2605.25477) · [프로젝트](https://pd-perry.github.io/expo-ft/)

- **아이디어.** VLA가 chunk를 $$N$$개 제안한다. 작은 정책이 각각에 크기가 제한된 수정 $$\hat a$$를 더한다. 원래 chunk와 고친 chunk 전체에서 critic이 가장 좋은 것을 고른다.
- **학습 대상:** 수정 정책과 critic은 RL로 학습한다. VLA($$\pi_{0.5}$$)도 갱신하지만 지도 학습 손실만 쓴다. 그래서 critic의 그래디언트가 flow를 지나지 않는다.
- **효과:** 실제 과제 8개에서 모두 30/30 성공. 온라인 로봇 데이터는 평균 19.1분이다. SFT만 하면 20.5/30이다.

### 8. PLD: RL로 더 좋은 SFT 데이터를 만든다 {#pld}

**출처:** Xiao et al., *Self-Improving Vision-Language-Action Models with Data Generation via Residual RL*, 2025. [논문](https://arxiv.org/abs/2511.00091)

- **아이디어.** 세 단계다. 첫째, VLA를 고정하고 과제마다 작은 residual 정책을 off-policy RL로 학습한다. 둘째, VLA가 에피소드를 시작하고 RL 전문가가 이어받는다. 이렇게 하면 VLA가 실제로 도달하는 상태에서 회복하는 과정이 기록된다. 셋째, 이 에피소드로 VLA를 SFT한다.
- **학습 대상:** 최종적으로는 VLA 자체이며, 평범한 지도 학습 손실을 쓴다.
- **효과:** $$\pi_0$$가 LIBERO 스위트 3개에서 93.4%에서 97.2%로 오른다. 새로운 사람 데모는 쓰지 않는다. 실제 큐브 집기 과제에서는 이 데이터로 학습한 정책이 30/30, 같은 수의 사람 데모로 학습한 정책이 10/30 성공했다.

### 그 밖의 방법 {#other-options}

| 방법 | 원리 | $$\pi$$ 계열에서의 근거 |
| --- | --- | --- |
| 걸러서 SFT | 성공한 롤아웃만 남겨 SFT를 반복 | LIBERO, $$\pi_{0.5}$$: 84.6%에서 오프라인 85.1%, 온라인 90.3% (Q-VGM 논문) |
| Best-of-$$N$$ | chunk $$N$$개를 뽑아 $$Q$$가 가장 높은 것을 실행. 정책은 갱신하지 않음 | 84.6%에서 86.5% (Q-VGM 논문) |
| 사람의 교정 (HG-DAgger) | 사람이 개입하고, 그 교정으로 SFT | 22.1/30, SFT는 20.5/30 (EXPO-FT 논문) |
| 조건 강화 (CFG) | 테스트할 때 "Advantage: positive"의 영향을 키움 | RECAP에서 1.5~2.5 정도로 사용. 더 키우면 움직임이 거칠어졌다 |
| 월드 모델 안에서 RL | 로봇 대신 학습한 비디오 모델에서 롤아웃 ([WMPO](https://arxiv.org/abs/2511.09515)) | OpenVLA-OFT에서 실험. flow 정책에서는 하지 않음 |
| 텍스트 출력에 RL | 하위 과제 텍스트와 FAST 토큰은 확률이 정확해서 PPO나 GRPO를 바로 쓸 수 있음 | 내 추론이다. $$\pi_{0.5}$$로 실험한 연구는 찾지 못했다 |

## RL이 개선하는 것과 못 하는 것 {#what-rl-improves-and-what-it-does-not}

<figure style="margin: 24px 0;" id="figure-6">
  <img src="{{ '/assets/images/research-notes/pitrain-rlresults.webp' | relative_url }}" alt="LIBERO와 ManiSkill에서 RL 전후 pi0.5의 성공률">
  <figcaption><small><strong>그림 6.</strong> RL 전후의 $\pi_{0.5}$. $\pi_{\mathrm{RL}}$ 논문의 표 3과 표 4에서 가져왔다. LIBERO는 스위트당 500에피소드로 평가했고, few-shot SFT 정책은 데모 40개로 학습했다. 논문의 표에는 오차 막대가 없다.</small></figcaption>
</figure>

| 효과 | 근거 |
| --- | --- |
| **필요한 데모가 줄어든다** | LIBERO에서 데모 40개 + RL은 98.3%, 전체 데모로 SFT하면 96.9% |
| **긴 과제** | LIBERO-10이 43.9%에서 94.0%로 |
| **정밀도와 속도** | RL Token: 최대 3배 빠르다. RECAP: 성공률이 이미 최대에 가까운 과제에서도 처리량이 늘어난다 |
| **회복** | PLD와 RECAP은 정책이 실수한 뒤 도달한 상태에서 학습한다 |
| **특정 실패 제거** | RECAP: SFT 정책이 자주 실패하던 엄격한 기준에서 97% 성공 |
| **강건성** | ManiSkill, 분포 밖: 시각 변화 40.2%에서 69.9%, 실행 변화 22.4%에서 54.9% |

**한계.**

- **새로운 목표는 여전히 어렵다.** 의미가 바뀌는 조건에서는 35.5%까지만 오른다. $$\pi_{\mathrm{RL}}$$ 저자들은 RL이 새로운 과제 목표로는 잘 일반화되지 않는다고 결론짓는다. 이 능력은 아마 pre-training에서 나와야 할 것이다.
- **이미 높으면 얻을 것이 적다.** LIBERO-Object(98.2%)처럼 전체 데이터 SFT로 이미 성공하는 경우다.
- **On-policy RL은 에피소드가 많이 필요하다.** 시뮬레이션에서는 괜찮다. 실제 로봇에서는 작은 부분만 학습하는 off-policy 방법이 더 현실적이다.
- **실제 로봇에는 보상, 초기화, 감독이 필요하다.** RECAP, RL Token, EXPO-FT 모두 일부를 사람이 맡는다.
- **다른 과제가 나빠질 수 있다.** 한 과제의 RL이 공유 가중치를 바꾸기 때문이다. 여기 논문 대부분은 다른 과제의 성능 저하를 측정하지 않는다.

## 상황별 선택 {#which-method-for-which-situation}

위 결과를 바탕으로 한 내 추천이며, 직접 비교 실험한 것은 아니다.

| 상황 | 먼저 고려할 방법 |
| --- | --- |
| 시뮬레이터가 있고 병렬 환경을 많이 쓸 수 있음 | PPO를 쓰는 $$\pi_{\mathrm{RL}}$$. 에피소드가 비싸면 Q-VGM |
| 저장된 롤아웃만 있고 새로 상호작용할 수 없음 | Q-VGM 오프라인, 또는 RECAP 방식의 조건화 |
| 실제 로봇, 정밀하고 짧은 과제 | RL Token 또는 EXPO-FT |
| 실제 로봇, 긴 과제, 큰 팀 | RECAP |
| VLA 가중치에 접근할 수 없음 | DSRL |
| 정책 하나로 여러 과제 | PLD: 전문가를 학습한 뒤 증류 |

과제 하나에 적용할 때의 순서는 다음과 같다.

1. 정책이 가끔 성공할 때까지 SFT를 한다. 충분한 에피소드로 성공률을 기록한다.
2. 롤아웃을 모아 성공 여부를 표시한다. 실패 원인이 정밀도인지, 속도인지, 잘못된 목표인지 확인한다. RL은 앞의 둘에 도움이 된다.
3. 비용이 적은 방법부터 해 본다. 걸러서 SFT와 best-of-$$N$$이다. critic이 쓸 만한지도 확인할 수 있다.
4. 정책이 SFT 정책에서 멀어질 수 있는 정도를 제한하고 RL을 한다.
5. 고정된 초기 상태, 바뀐 조건, RL로 학습하지 않은 과제에서 모두 평가한다.

## 이 노트에서 확인하지 않은 것 {#what-this-note-did-not-check}

- 학습이나 평가를 직접 실행하지 않았다. 성공률은 모두 논문의 값이고, 논문마다 설정이 다르다.
- 원래 $$\pi_0$$와 $$\pi_{0.5}$$ 학습의 배치 구성은 공개되지 않았다.
- 토큰 수는 LIBERO 과제마다 에피소드 1개로 측정했다.
- RL 분야는 빠르게 바뀐다. 이 목록은 $$\pi_0$$, $$\pi_{0.5}$$, $$\pi_{0.6}$$에서 실험한 방법 중 내가 읽은 것이며, 전부는 아니다.

## 참고 문헌과 재현 정보 {#references-and-reproducibility}

- 논문과 코드: 각 항목의 출처 줄 참고. FAST: [Pertsch et al., 2025](https://arxiv.org/abs/2501.09747). WMPO: [Zhu et al., 2025](https://arxiv.org/abs/2511.09515).
- OpenPI 커밋 `215abfb217dbac7d5f1273282331b9b1866c0479`: [`config.py`](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/training/config.py), [`data_loader.py`](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/training/data_loader.py), [`tokenizer.py`](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/tokenizer.py), [`pi0.py`](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/pi0.py)
- 그림 4의 데이터: [`physical-intelligence/libero`](https://huggingface.co/datasets/physical-intelligence/libero) (에피소드 1,693개), [FAST 토크나이저](https://huggingface.co/physical-intelligence/fast), `pi05_libero`의 정규화 통계.
- RECAP의 기준값: 부록 F는 pre-training에서 데모 데이터의 약 30%가 positive라고 하고, 본문은 기준값을 가치의 30번째 백분위수라고 설명한다. 이 노트는 파인튜닝의 숫자만 썼다.
- 그래프 스타일과 색: [figures4papers](https://github.com/ChenLiu-1996/figures4papers) (CC BY-NC 4.0). 그리기 코드는 새로 작성했다. 글씨: 개념도는 나눔펜, 그래프는 나눔스퀘어, 기호는 LaTeX.
