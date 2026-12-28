---
layout: research-notes
title: "PEAR: RL을 준비하는 SFT 가중치"
subtitle: "Good SFT Optimizes for SFT, Better SFT Prepares for Reinforcement Learning"
note_authors:
  - name: "Jeonghyeon Kim"
    url: "https://ma-kjh.github.io/"
date: 2026-12-28
kind: "연구 노트"
topic: "VLA"
math: true
summary: "PEAR는 답의 나머지 부분이 학습 중인 모델에게 얼마나 그럴듯한지에 따라 언어 모델의 SFT 손실에 가중치를 준다. 가중치의 원리, RL 후에 좋아지는 것, 논문의 수치가 서로 어긋나는 곳을 정리했다."
tags: ["LLM", "SFT", "Reinforcement Learning", "Importance Sampling", "Off-Policy Evaluation"]
lang: ko
translation_of: /notes/pear-sft-for-rl/
permalink: /notes/ko/pear-sft-for-rl/
---

언어 모델은 정책 $$\pi_\theta(y_t \mid x, y_{<t})$$이다. 프롬프트 $$x$$와 이전 토큰 $$y_{<t}$$를 입력으로 받아 다음 토큰 $$y_t$$의 분포를 출력한다. 추론 모델은 두 단계로 학습하는 경우가 많다. 먼저 SFT(supervised fine-tuning)로 정해진 답 모음을 따라 한다. 그다음 강화 학습(RL)으로 모델이 스스로 만든 답을 써서 개선한다.

SFT에 쓰는 답은 다른 모델이 만든 것이다. 이 모델을 **행동 정책(behavior policy)** $$\pi_\beta$$라고 한다. 학습 중인 모델은 **목표 정책(target policy)** $$\pi_\theta$$이다. PEAR는 둘의 차이를 보정하는 SFT 방법이며, 목적은 RL의 더 좋은 출발점을 만드는 것이다.

**핵심 결과.** 같은 RL을 한 뒤에는 PEAR로 준비한 모델이 대체로 일반 SFT로 준비한 모델보다 점수가 높다. 논리 게임에서 Qwen3-1.7B-Base는 15%가 아니라 45%에 도달한다. (논문의 다른 표에는 SFT가 30%로 나온다. [근거의 한계](#limits-of-the-evidence) 참고.) 수학에서는 모델 세 개의 평균 향상이 4~6%p이고, 네 번째 모델은 25%p이다.

**출처:** Zhang, Xu, Wang, Chen, Peng, *Good SFT Optimizes for SFT, Better SFT Prepares for Reinforcement Learning*, ICML 2026. [논문](https://arxiv.org/abs/2602.01058) · [학회 논문집](https://proceedings.mlr.press/v306/zhang26hd.html). 공개된 코드는 찾지 못했다(2026년 12월 28일 확인).

**범위.** 이 논문은 언어 모델만 다룬다. [VLA 정책](#what-this-means-for-vla-policies)에 관한 절은 나의 추론이다.

## 문제 {#the-problem}

### RL 전 점수로는 RL 후 점수를 알 수 없다 {#scores-before-rl-do-not-predict-scores-after-rl}

저자들은 같은 기본 모델을 여러 SFT 목적 함수로 학습한 뒤, 각 결과에 같은 RL 방법인 GRPO를 적용했다. 지표는 **pass@k**이다. 답을 $$k$$개 뽑았을 때 하나라도 맞는 문제의 비율이다.

<figure style="margin: 24px 0;" id="figure-1">
  <img src="{{ '/assets/images/research-notes/pear-sft-for-rl-rank.webp' | relative_url }}" alt="두 모델 크기에서 SFT 목적 함수별 RL 전 pass@1과 RL 후 pass@1. 순서가 바뀐다.">
  <figcaption><small><strong>그림 1.</strong> 논리 게임에서 RL 전후의 pass@1. 점 하나가 SFT 목적 함수 하나다. 논문은 1.7B 모델의 PEAR를 두 번 싣고, 두 실험이 어떻게 다른지는 밝히지 않았다. 데이터는 논문의 표 12와 13.</small></figcaption>
</figure>

1.7B 모델의 두 목적 함수를 보면 이 현상이 드러난다.

| 목적 함수 | RL 전 | RL 후 |
| --- | ---: | ---: |
| TopLogP: 모델이 이미 그럴듯하다고 보는 토큰만 학습 | 20.0% | 10.0% |
| 기본 모델 쪽으로 약한 KL 벌점을 준 SFT($$\beta=0.03$$) | 10.0% | **42.75%** |

두 표에서 RL 전후 점수의 피어슨 상관을 직접 계산했다. 1.7B 모델은 0.28(실험 12개), 4B 모델은 0.50(실험 8개)이다. 둘 다 0과 유의하게 다르지 않다($$p=0.37$$, $$p=0.21$$). 실험 수가 적으므로, 이 결과는 RL 전 점수가 믿을 만한 기준이 아니라는 뜻이지 정보가 전혀 없다는 뜻은 아니다.

### 왜 이런 일이 생길 수 있나 {#why-this-can-happen}

일반 SFT는 기록된 답의 모든 토큰에 같은 가중치를 준다. RL은 현재 모델이 뽑은 답으로 학습한다. $$\pi_\beta$$는 자주 쓰지만 $$\pi_\theta$$는 거의 쓰지 않을 전개가 있다면, SFT는 RL이 거의 방문하지 않을 전개에 업데이트를 쓰게 된다. 저자들은 순서가 바뀌는 원인을 이 불일치로 본다.

## 방법 {#method}

### 중요도 가중치 {#importance-weights}

**중요도 샘플링(importance sampling)**은 한 분포의 평균을 다른 분포의 표본으로 추정한다. 각 표본에 두 확률의 비율을 곱한다. 토큰 하나의 비율은 다음과 같다.

$$
\Delta_t = \frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_\beta(y_t \mid x, y_{<t})}.
$$

$$\Delta_t < 1$$이면 목표 정책이 이 토큰을 고를 확률이 행동 정책보다 낮다.

### 토큰 단위 가중치 {#token-level-weight}

PEAR는 토큰을 그 토큰 자신의 비율로 가중하지 않는다. 이 토큰 다음에 오는 **답의 나머지**가 목표 정책에게 얼마나 그럴듯한지를 본다.

$$
G_t = \gamma^{\,T-t} \prod_{j=t+1}^{T} \Delta_j,
$$

여기서 $$T$$는 답의 길이이고 $$\gamma \in (0,1]$$은 할인 계수다. 손실은 보통의 손실에 이 가중치를 곱한 것이다.

$$
\mathcal{L}(\theta) = \mathbb{E}_{(x,y)\sim\mathcal{D}} \Biggl[ \sum_{t=1}^{T} \mathrm{sg}[G_t]\, \bigl(-\log \pi_\theta(y_t \mid x, y_{<t})\bigr) \Biggr].
$$

$$\mathcal{D}$$는 SFT 데이터셋이고, $$\mathrm{sg}$$는 가중치로 기울기를 흘리지 않는다는 뜻이다.

<figure style="margin: 24px 0;" id="figure-2">
  <img src="{{ '/assets/images/research-notes/pear-sft-for-rl-method.webp' | relative_url }}" alt="토큰 네 개에 대한 토큰 단위 PEAR, 시퀀스 단위 PEAR, 단일 토큰 비율의 가중치.">
  <figcaption><small><strong>그림 2.</strong> 지어낸 네 토큰짜리 답의 가중치. 할인 계수는 1이고 클리핑은 없다. 토큰 3이 목표 정책에게 그럴듯하지 않은 토큰이다. 설명용 숫자이며 데이터가 아니다.</small></figcaption>
</figure>

그림 2에서 그럴듯하지 않은 토큰은 3번이다. PEAR는 3번으로 이어지는 토큰 1과 2의 가중치를 낮춘다. $$G_1 = 0.5 \times 0.2 \times 1 = 0.1$$이고 $$G_2 = 0.2 \times 1 = 0.2$$이다. 토큰 3 자신은 뒤가 그럴듯하므로 가중치 1을 유지한다. 단일 토큰 가중치(single-step weight)는 반대로 움직인다. 토큰 3을 낮추고 토큰 1은 그대로 둔다.

### 변형 {#variants}

| 변형 | 가중치 |
| --- | --- |
| 토큰 단위 | 위의 $$G_t$$, 토큰마다 값 하나 |
| 블록 단위 | 토큰 $$B$$개 블록마다 값 하나, 블록 뒤의 비율로 계산 |
| 시퀀스 단위 | 모든 비율의 곱, 모든 토큰에 같은 값 |
| 오답 데이터 추가 | 틀린 답의 확률을 낮추는 항, 시퀀스마다 가중 |

### 클리핑 {#clipping}

비율 수천 개를 곱하면 금방 0이 되거나 매우 커진다. 그래서 논문은 로그로 계산하고 두 번 자른다(clipping). 각 $$\log \Delta_t$$는 $$[-0.08, 0.3]$$으로, 최종 $$\log G_t$$는 $$[-10, 5]$$로 자르며, $$\gamma = 0.999$$를 쓴다.

이 숫자에서 세 가지가 따라 나온다(직접 계산).

- 토큰 하나는 앞쪽 토큰의 가중치를 최대 8% 낮추거나($$e^{-0.08}=0.92$$) 최대 35% 높일 수 있다($$e^{0.3}=1.35$$). 가중치는 많은 토큰이 함께 움직여야 크게 바뀐다.
- 최대 비율의 토큰이 약 17개면 위쪽 한계에 닿는다. 아래쪽 한계에는 최소 비율의 토큰이 125개 필요하다.
- 할인 계수만으로도 끝에서 1,000토큰 떨어진 곳의 가중치는 0.37, 2,000토큰이면 0.14가 된다. 따라서 두 정책이 같더라도 긴 답의 앞부분은 가중치가 낮다.

즉 실제로 쓰는 방법은 안정화한 휴리스틱이며, 편향 없는 중요도 샘플링 추정이 아니다.

### 알고리즘 {#algorithm}

1. 알려진 모델에서 답을 뽑고 맞은 답만 남긴다.
2. 모든 토큰의 $$\log \pi_\beta(y_t \mid x, y_{<t})$$를 저장한다.
3. SFT 중에 같은 토큰의 $$\log \pi_\theta$$와 클리핑한 로그 비율을 계산한다.
4. 답을 끝에서 앞으로 훑으며 로그 비율을 누적한다. 한 번에 모든 가중치가 나온다.
5. 토큰 손실에 가중치를 곱하고 모델을 업데이트한다.
6. 이 결과에서 RL을 시작한다. RL 방법은 바꾸지 않는다.

## 실험 {#experiments}

### 설정 {#setup}

| | 논리 게임 | 수학 |
| --- | --- | --- |
| <span style="white-space:nowrap">문제</span> | SynLogic과 Enigmata, 자동 생성 퍼즐 | SYNTHETIC-2, 33,400문제 |
| <span style="white-space:nowrap">SFT 데이터</span> | Qwen3-8B의 정답 약 100,000개 | 검증한 Qwen3-8B의 답 100,000개 |
| <span style="white-space:nowrap">RL 데이터</span> | SynLogic, 전이 실험은 Enigmata | DAPO-17k |
| <span style="white-space:nowrap">평가</span> | 따로 둔 퍼즐의 pass@1과 pass@8 | AIME 2024, AIME 2025, AMC 2023, MATH-500, 올림피아드 문제 |

SFT는 1 에폭이다. RL은 학습률 $$10^{-6}$$, 배치 크기 128, KL 계수 0.01의 GRPO이며 모든 출발점에 똑같이 적용한다.

### RL 후 결과 {#results-after-rl}

<figure style="margin: 24px 0;" id="figure-3">
  <img src="{{ '/assets/images/research-notes/pear-sft-for-rl-results.webp' | relative_url }}" alt="논리 게임과 수학에서 SFT, 단일 토큰 가중치, PEAR의 RL 후 정확도.">
  <figcaption><small><strong>그림 3.</strong> 같은 RL을 한 뒤의 정확도. (a) 논리 게임, 논문의 그림 4a. (b) 수학, 문제당 답 64개의 평균 정답률을 벤치마크 5개에서 평균한 값, 논문의 표 2. 논문은 오차 막대를 제시하지 않았다.</small></figcaption>
</figure>

- **증류 모델에서 가장 크게 오른다.** DeepSeek-distill 1.5B는 수학에서 14%에서 39%로 오른다. AIME 2025의 pass@8은 5%에서 35%로 오르며, 논문이 내세우는 수치가 이것이다. 저자들은 이 모델과 데이터 출처의 불일치가 더 크기 때문이라고 설명한다.
- **다른 모델에서는 덜 오른다.** 나머지 세 모델의 평균 향상은 4~6%p이다. 오르지 않는 항목도 있다. Qwen2.5-Math의 AMC 2023 pass@8은 80%가 아니라 78%이다.
- **토큰 하나보다 그 뒤가 중요하다.** 4B 모델의 논리 게임에서 단일 토큰 가중치는 일반 SFT보다 낮다(40% 대 42.5%).
- **전이.** SynLogic으로 SFT하고 Enigmata로 RL하면 Qwen3 네 크기 모두에서 PEAR가 4.7~25.2%p 더 좋다.

### 가중치의 단위 {#granularity}

논리 게임의 1.7B 모델이다(논문의 표 7).

| 가중치 단위 | Pass@1 | Pass@8 |
| --- | ---: | ---: |
| 토큰 단위($$B=1$$) | 45.00% | 70.00% |
| 블록 4 | 60.00% | **83.75%** |
| 블록 8 | **68.75%** | 77.50% |
| 시퀀스 단위 | 57.50% | 67.50% |

여기서는 블록이 가장 좋고, 저자들도 블록을 기본값으로 권한다. 그러나 주요 표는 토큰 단위를 쓴다.

### 행동 정책을 모를 때 {#when-the-behavior-policy-is-unknown}

PEAR에는 $$\pi_\beta(y_t \mid x, y_{<t})$$가 필요한데, 비공개 모델이 만든 데이터에는 이 값이 없다. 저자들은 $$\pi_\beta$$를 비슷한 공개 모델, 즉 **대리 모델(proxy)**로 바꾼다. 1.7B 모델의 pass@1은 대리 모델을 쓰면 35~45%이고, SFT는 15%, 실제 $$\pi_\beta$$를 쓰면 45%이다. 가장 좋은 대리 모델인 Qwen3-32B는 실제 모델의 토큰 확률과 상관도 가장 높다(0.73). 대리 모델은 모두 실제 모델과 같은 Qwen3 계열이므로, 덜 비슷한 대리 모델은 시험하지 않은 셈이다.

### 그 밖의 확인 {#other-checks}

- **다른 RL 방법:** GRPO 대신 DAPO를 쓰면 pass@1이 PEAR 60%, SFT 42%이다.
- **다른 과제:** 0.6B 모델의 지시 따르기에서 IF-Eval이 37.34%에서 57.67%로 오른다.
- **RL 중 파라미터 변화:** PEAR 모델은 SFT 중에 기본 모델에서 더 멀리 움직이고, RL 중에는 덜 움직인다. 저자들은 이를 더 잘 준비된 증거로 본다.

## 근거의 한계 {#limits-of-the-evidence}

1. **반복 실험이 없다.** 논문은 주요 결과의 랜덤 시드나 오차 막대를 제시하지 않았다. 논리 게임 점수는 대부분 1.25%의 배수여서 시험 퍼즐이 약 80개인 것으로 보인다. 그렇다면 45% 근처 점수의 표본 오차는 약 5.6%p이다. 1.7B 모델의 향상은 이보다 훨씬 크지만, 그림 1에서 목적 함수 사이의 차이는 그렇지 않은 것이 많다.
2. **SFT 기준값이 바뀐다.** 1.7B 모델의 SFT + GRPO는 논문의 그림 4a에서 15%, 표 12에서 30%이다. PEAR는 둘 다 45%이다. 따라서 향상은 출처에 따라 30%p 또는 15%p이다.
3. **그림과 표가 맞지 않는다.** 논문 그림 17의 RL 전 점수는 표 12, 13과 다르다. 4B 모델의 PEAR는 그림에서 약 19%, 표에서 32.5%이다. 나는 표를 썼다. 그림에 적힌 상관은 0.09와 0.28이고, 내가 계산한 값은 0.28과 0.50이다. 순서가 바뀐다는 결론은 양쪽에서 모두 성립한다.
4. **"PEAR는 RL 전 점수가 더 높을 필요가 없다"는 주장은 모든 크기에서 확인되지 않았다.** 표 13에서 4B 모델의 PEAR는 출발점부터 SFT보다 훨씬 높다(32.5% 대 10%).
5. **원인이 분리되지 않았다.** 가중치는 손실의 전체 크기도 바꾼다. 논문은 클리핑 범위를 바꿔 보았지만, 평균 가중치는 같고 위치만 섞은 대조 실험은 찾지 못했다.

## VLA 정책에 주는 의미 {#what-this-means-for-vla-policies}

이 절은 나의 추론이다. 논문에는 로봇 실험이 없다.

- **질문은 그대로 옮겨진다.** VLA(vision-language-action) 정책도 다른 정책, 흔히 사람의 데모로 학습한 뒤 자기 롤아웃으로 개선한다.
- **비율을 구하기가 더 어렵다.** 사람의 데모에는 $$\pi_\beta(a \mid s)$$가 없다. 대리 모델이라면 같은 데모로 학습한 정책이어야 할 것이다.
- **행동 출력 방식이 중요하다.** 이산 행동 토큰을 쓰는 정책은 $$\pi_\theta$$를 바로 준다. Flow matching 정책은 우도(likelihood)를 싸게 구할 수 없어서 비율을 근사해야 한다.
- **커버리지와 충돌할 수 있다.** PEAR는 현재 모델이 만들지 않을 답의 가중치를 낮춘다. 다른 연구들은 실패에서 회복하기처럼 모델에 없는 행동을 SFT로 넣으라고 한다. [SCORE](/notes/ko/score-demonstrations/)와 [RL의 초기 정책으로서의 SFT 정책](/notes/ko/sft-init-for-rl/)을 참고하라. RL에 필요한 것이 바로 그 없는 행동이라면 PEAR는 좋지 않은 선택일 수 있다. 논문은 이 우려를 언어에서만, 추론 단어의 수와 전이 실험으로 다룬다.

## 실무 권장 사항 {#practical-recommendations}

앞의 두 항목은 실험에서 나온 것이고, 나머지는 나의 추론이다.

1. SFT 방법은 같은 RL 예산을 쓴 뒤의 결과로 비교한다.
2. SFT 데이터를 만든 모델을 안다면, 데이터를 만들 때 토큰 확률도 저장한다. PEAR에 필요하고, 그 시점에는 저장 비용이 작다.
3. 토큰 단위보다 블록 4나 8을 먼저 시도한다.
4. 향상을 해석하기 전에 SFT 기준 실험을 여러 시드로 반복한다.
5. 데이터의 출처와 학습할 모델이 많이 다를 때 효과가 가장 클 것으로 예상한다.

## 참고 문헌과 재현 정보 {#references-and-reproducibility}

- 모든 수치는 arXiv 2판(2026년 5월 28일)에서 가져왔다. 상관, 표본 오차, 클리핑 계산은 직접 했다. 방법을 실행하지는 않았다.
- 논문 그림 17의 RL 전 점수는 그래프에서 읽었다.
- 그래프 스타일과 색: [figures4papers](https://github.com/ChenLiu-1996/figures4papers) (CC BY-NC 4.0). 그리기 코드는 새로 작성했다.
