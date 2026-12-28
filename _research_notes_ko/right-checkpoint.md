---
layout: research-notes
title: "알맞은 체크포인트: 이후의 RL을 위한 VLA 파인튜닝"
subtitle: "Finetuning VLAs for Dexterous Manipulation: The Right Checkpoint Is All You Need"
note_authors:
  - name: "Jeonghyeon Kim"
    url: "https://ma-kjh.github.io/"
date: 2026-12-28
kind: "연구 노트"
topic: "VLA"
math: true
summary: "π0.5를 파인튜닝하는 다섯 방법을 RL 후 성공률로 비교한다. 액션 전문가만 학습하는 것이 가장 좋고, SFT를 오래 하면 이후의 RL이 어려워진다. 논문의 표를 다시 계산해 보니 핵심 주장 하나는 한 과제에서만 성립한다."
tags: ["VLA", "SFT", "Reinforcement Learning", "DSRL", "Checkpoint Selection"]
lang: ko
translation_of: /notes/right-checkpoint/
permalink: /notes/ko/right-checkpoint/
---

VLA(vision-language-action) 정책은 카메라 이미지, 언어 지시, 로봇 상태를 입력으로 받아 로봇 행동의 청크(chunk)를 출력한다. **SFT(supervised fine-tuning)**는 새 로봇이나 과제의 데모로 이 정책을 학습한다. 그다음 강화 학습(RL)이 성공 보상으로 정책을 개선할 수 있다.

이 논문은 어떤 SFT가 **RL 후에** 가장 좋은 정책을 만드는지 묻는다. 바꾸는 것은 두 가지, VLA의 어느 부분을 학습하는지와 얼마나 오래 학습하는지이다. 기반 모델은 $$\pi_{0.5}$$이다. RL 방법은 DSRL로, VLA를 고정하고 입력으로 들어가는 노이즈만 학습한다.

**핵심 결과.** 액션 전문가(action expert)만 학습하면 RL 후 학습 위치의 성공률이 두 과제의 모든 체크포인트에서 95~100%이다. 한 과제에서 같은 정책들의 RL 전 성공률은 20~32%뿐이고, 다른 방법의 어떤 정책보다도 낮다. SFT 성공률로 고르면 이 정책들을 버리게 된다.

**주의할 주장이 하나 있다.** 논문은 RL 전 성공률이 RL 후 성공률을 예측하지 못한다고 말한다. 논문의 결과 표로 상관을 직접 계산했다. 성공률을 재는 두 방식 중 하나에서는, 한 과제에 강한 양의 상관이 있고 다른 과제에 강한 음의 상관이 있다. [확인한 내용](#does-sft-success-predict-the-result)을 보라.

**출처:** Kuramshin, Cloutier, Przystupa, Ellis, Akhter, Berseth, *Finetuning VLAs for Dexterous Manipulation: The Right Checkpoint Is All You Need*, Workshop on Dexterous Manipulation at CoRL 2026. [논문](https://arxiv.org/abs/2611.23676). 공개된 코드는 찾지 못했다(2026년 12월 28일 확인).

**다른 노트와의 관계.** [SCORE](/notes/ko/score-demonstrations/)는 데모를 바꾸고 [PostBC](/notes/ko/postbc/)는 행동 목표를 바꾼다. 이 논문은 학습할 파라미터와 학습 길이를 바꾼다.

## 문제 {#the-problem}

보통은 여러 SFT 체크포인트를 시험해서 성공률이 가장 높은 것을 남긴다. SFT 정책이 최종 결과물이라면 합리적이다. 뒤에 RL을 한다면 SFT 정책은 출발점일 뿐이고, 가장 좋은 출발점은 다른 것일 수 있다.

논문은 SFT가 어려운 경우를 다룬다. 새 로봇에는 관절이 16개인 LEAP hand가 달려 있고, $$\pi_{0.5}$$는 이 손으로 사전 학습되지 않았다. 데모는 과제마다 33개 또는 56개뿐이다.

## 방법 {#method}

### 다섯 가지 SFT 방법 {#five-sft-recipes}

$$\pi_{0.5}$$는 두 부분으로 되어 있다. **VLM(vision-language model)**은 시각 인코더, 프로젝터, 언어 모델(LM)로 이루어진다. **액션 전문가**는 더 작은 트랜스포머로, VLM의 특징을 읽고 flow matching으로 행동을 만든다. **레시피(recipe)**는 어느 부분을 학습할지에 대한 선택이다.

<figure style="margin: 24px 0;" id="figure-1">
  <img src="{{ '/assets/images/research-notes/right-checkpoint-recipes.webp' | relative_url }}" alt="레시피 다섯 개와 모델의 세 부분을 나타낸 표. 각 부분이 고정인지, LoRA인지, 전부 학습인지 보여 준다.">
  <figcaption><small><strong>그림 1.</strong> 레시피마다 학습하는 부분과 학습하는 파라미터 수. LoRA의 수에는 어댑터와 전부 학습하는 부분이 들어 있다. 데이터는 논문의 표 1.</small></figcaption>
</figure>

**LoRA**는 원래 가중치를 고정하고, 거기에 더하는 작은 저랭크(low-rank) 행렬만 학습한다. 랭크는 32이다.

모든 레시피는 같은 데이터, 학습 20,000스텝, 배치 크기 32, 최대 학습률 $$2.5 \times 10^{-5}$$를 쓴다. LoRA 파라미터의 학습률은 열 배 높다. 학습 손실은 표준 flow matching 손실이다.

레시피 몇 쌍은 한 부분만 다르다.

| 비교 | 분리해서 보는 것 |
| --- | --- |
| Expert-only와 Frozen-LM | 시각 인코더와 프로젝터의 학습 |
| Frozen-LM과 LoRA-LM | 언어 모델에 LoRA를 더하는 것 |
| Full-FT와 LoRA-LM | 언어 모델을 전부 학습하는지, LoRA로 학습하는지 |
| LoRA-LM과 LoRA | 액션 전문가를 전부 학습하는지, LoRA로 학습하는지 |

마지막 비교는 완전히 깨끗하지 않다. LoRA에서는 flow 시간을 받는 액션 전문가의 일부 정규화 층이 어댑터 없이 고정된다. LoRA-LM에서는 이 층을 학습한다.

### 입력 노이즈에 대한 RL {#rl-on-the-input-noise}

Flow matching 정책은 노이즈 $$A_0$$에서 출발해 이것을 행동 청크로 바꾼다.

$$
A_t = f_\theta(o_t, A_0), \qquad A_0 \sim \mathcal{N}(0, I).
$$

$$o_t$$는 관측, $$\theta$$는 가중치다. 관측이 정해지면 노이즈만이 행동을 결정한다. **DSRL**(diffusion steering RL)은 이 점을 이용한다. $$\theta$$를 고정하고, 노이즈를 고르는 액터 $$\pi_\phi(w \mid o_t)$$를 학습한다. 따라서 RL은 고정된 정책이 어떤 노이즈에서 이미 만들어 내는 행동 중에서만 고를 수 있다.

<figure style="margin: 24px 0;" id="figure-2">
  <img src="{{ '/assets/images/research-notes/right-checkpoint-steering.webp' | relative_url }}" alt="SFT는 서로 다른 노이즈 열 32개를 쓰고, DSRL은 학습한 노이즈 벡터 하나를 32번 반복하며 정책을 고정한다.">
  <figcaption><small><strong>그림 2.</strong> SFT와 DSRL의 노이즈 입력. 열 하나가 행동 한 스텝의 노이즈다. 색은 설명용이며 데이터가 아니다.</small></figcaption>
</figure>

행동 청크는 32스텝이고 스텝마다 32차원이다. 탐색 공간을 작게 하려고, 액터는 벡터 $$w \in [-1,1]^{32}$$ 하나를 출력하고 이것을 모든 스텝에 반복한다. SFT에서는 스텝마다 노이즈가 다르므로, DSRL은 정책이 학습하지 않은 형태의 입력을 쓰는 셈이다.

그래서 논문은 RL 전 성공률을 두 가지로 잰다.

- **독립 노이즈(i.i.d. noise):** 정책을 실행하는 보통의 방식이다.
- **반복 노이즈(repeated noise):** 모든 스텝에 무작위 벡터 하나를 쓴다. DSRL이 탐색하는 공간이다.

액터는 off-policy RL 방법인 SAC로 환경 500,000스텝 동안 학습한다. 보상은 성공할 때까지 실행한 청크마다 $$-1$$이다. RL 설정은 모든 레시피에서 같다.

## 실험 {#experiments}

### 설정 {#setup}

| | ScrewLightbulb | CoffeePressButton |
| --- | --- | --- |
| 목표 | 전구를 잡아 램프에 돌려 끼우기 | 커피 머신의 버튼 누르기 |
| 팔 | xArm6 | Franka Panda |
| 데모 | 33 | 56 |
| 시험한 SFT 스텝 | 2k, 4k, 8k, 16k | 4k, 8k, 14k, 18k |

두 과제 모두 RoboCasa 시뮬레이터에서 실행한다. 레시피 다섯 개에 체크포인트가 네 개씩이므로 과제마다 구성이 20개다. 각각 SFT 시드 1개, RL 시드 3개를 썼다.

과제마다 물체 하나의 위치가 직선을 따라 바뀐다. RL은 두 위치에서 학습하며, 이것이 **학습 위치(training placements)**다. 이 범위 밖의 두 위치인 **외삽 위치(extrapolation placements)**는 시험에만 쓴다.

### RL 후 성공률 {#success-after-rl}

<figure style="margin: 24px 0;" id="figure-3">
  <img src="{{ '/assets/images/research-notes/right-checkpoint-results.webp' | relative_url }}" alt="레시피 다섯 개, 과제 두 개, 두 종류의 위치에서 SFT 스텝에 따른 DSRL 후 성공률.">
  <figcaption><small><strong>그림 3.</strong> SFT 체크포인트별 DSRL 후 성공률. RL 시드 3개의 평균이다. 논문의 표에는 편차가 없다. 데이터는 논문의 표 5.</small></figcaption>
</figure>

- **Expert-only가 가장 안정적이다.** ScrewLightbulb의 8k 스텝에서 학습 위치 100%, 외삽 위치 88%이다. 다른 레시피는 어느 쪽에서도 33%를 넘지 못한다.
- **SFT를 오래 하면 이후의 RL이 어려워진다.** 외삽 위치에서는 열 경우 중 아홉에서 첫 번째로 시험한 체크포인트가 가장 좋다. 예외는 CoffeePressButton의 Frozen-LM으로, 4k에서 85%, 8k에서 89%이다.
- **첫 체크포인트에서는 모든 레시피가 잘 된다**(학습 위치에서 95~100%). 레시피의 차이는 주로 이 능력을 얼마나 빨리 잃는지에 있다.

체크포인트 네 개의 평균, 단위는 %(표 5로 직접 계산).

| 레시피 | Bulb, 학습 | Bulb, 외삽 | Coffee, 학습 | Coffee, 외삽 |
| --- | ---: | ---: | ---: | ---: |
| Expert-only | **100.0** | **76.0** | **97.8** | **88.5** |
| Frozen-LM | 49.8 | 39.2 | 90.2 | 69.8 |
| Full-FT | 61.5 | 22.0 | 91.8 | 45.2 |
| LoRA | 50.0 | 17.0 | 77.5 | 35.5 |
| LoRA-LM | 35.0 | 22.0 | 92.0 | 55.2 |

Expert-only 아래의 순서는 무엇으로 재는지에 따라 다르다. 외삽 위치에서는 논문의 말대로 언어 모델을 바꾸는 세 레시피가 가장 나쁘다. 학습 위치에서는 그렇지 않다. ScrewLightbulb에서 Full-FT가 Frozen-LM보다 좋다.

### SFT 성공률이 결과를 예측하는가 {#does-sft-success-predict-the-result}

논문은 두 노이즈 모두에서 ScrewLightbulb에는 유의한 양의 상관이 없고 CoffeePressButton에는 음의 상관이 있다고 보고한다. 계수는 적혀 있지 않다. 과제마다 구성 20개로 순위 상관(스피어만 $$\rho$$)을 직접 계산했다. 1이면 RL 전과 후의 순서가 같고, $$-1$$이면 순서가 반대다.

| RL 전(학습 위치) | RL 후 | ScrewLightbulb | CoffeePressButton |
| --- | --- | ---: | ---: |
| 독립 노이즈 | 학습 | 0.15 | -0.51 |
| 독립 노이즈 | 외삽 | -0.05 | -0.48 |
| 반복 노이즈 | 학습 | **0.86** | -0.86 |
| 반복 노이즈 | 외삽 | **0.87** | -0.82 |

<figure style="margin: 24px 0;" id="figure-4">
  <img src="{{ '/assets/images/research-notes/right-checkpoint-correlation.webp' | relative_url }}" alt="두 과제의 DSRL 전과 후 성공률 산점도. 한 과제는 양의 경향, 다른 과제는 음의 경향이다.">
  <figcaption><small><strong>그림 4.</strong> DSRL 전 반복 노이즈 성공률과 DSRL 후 성공률. 점 하나가 한 레시피의 한 체크포인트다. 데이터는 논문의 표 5이고, 상관은 직접 계산했다.</small></figcaption>
</figure>

- **독립 노이즈에서는 표가 주장을 뒷받침한다.** 보통의 SFT 성공률은 결과를 예측하지 못하거나 반대 방향으로 예측한다.
- **ScrewLightbulb의 반복 노이즈에서는 그렇지 않다.** 강한 양의 상관이 있다.
- **실용적인 결론은 그대로다.** 과제에 따라 부호가 바뀌므로, 반복 노이즈 성공률도 믿을 만한 기준이 아니다.

**부호가 바뀌는 이유**는 학습 길이일 수 있다. RL 후 성공률은 두 과제 모두에서 SFT가 길수록 떨어진다. 반복 노이즈 성공률은 ScrewLightbulb에서 평균 42%에서 14%로 같이 떨어지지만, CoffeePressButton에서는 15%에서 53%로 오른다. 이것은 나의 해석이다. 또 점 네 개씩은 같은 학습에서 나왔으므로 점 20개는 서로 독립이 아니다.

### SFT 성공률로 고를 때의 손해 {#the-cost-of-choosing-by-sft-success}

레시피마다 RL 전 성공률(독립 노이즈)이 가장 높은 체크포인트를 고르고, 그 체크포인트의 RL 후 외삽 위치 성공률을 찾았다.

| 과제 | 레시피 | SFT 성공률로 고른 것 | 가장 좋은 체크포인트 |
| --- | --- | ---: | ---: |
| ScrewLightbulb | Expert-only | 45 | 98 |
| | LoRA | 0 | 63 |
| | LoRA-LM | 0 | 85 |
| CoffeePressButton | Expert-only | 94 | 94 |
| | Frozen-LM | 43 | 89 |
| | Full-FT | 31 | 81 |
| | LoRA | 35 또는 17(동점) | 83 |
| | LoRA-LM | 34 | 91 |

이 규칙은 여덟 경우 중 하나에서만 가장 좋은 체크포인트를 찾는다. ScrewLightbulb의 Frozen-LM과 Full-FT는 모든 체크포인트가 RL 전에 0%여서 규칙으로 고를 수 없으므로 뺐다.

### 이른 성공이 늘 의도한 기술은 아니다 {#early-success-is-not-always-the-intended-skill}

ScrewLightbulb에서 가장 좋은 수치는 2k 체크포인트에서 나온다. 논문은 이 정책이 RL 후에 안정된 잡기 없이 손바닥으로 전구를 돌린다는 것을 보여 준다. 시뮬레이터는 이것을 성공으로 센다. 16k 정책은 데모처럼 전구를 잡고 돌리지만, 외삽 위치의 성공률은 45%뿐이다.

그래서 저자들은 단순히 가장 이른 것이 아니라, **시연된 기술을 눈으로 보기에 재현하는 가장 이른 체크포인트**를 권한다.

## 이런 결과가 나오는 이유 {#why-this-could-happen}

논문의 설명은 하나다. 보통의 SFT 성공률은 정책이 무작위 노이즈로 무엇을 하는지를 잰다. DSRL에는 새로운 상황에서도 안정적으로 성공으로 이어지는 노이즈 영역이 필요하다. 논문은 이 영역을 측정하지 않는다.

다음은 나의 해석이다. 데모 수십 개로 오래 학습하면 정책이 어떤 노이즈에서도 거의 같은 행동을 만들 수 있다. 그러면 액터가 고를 것이 거의 없다. 늦은 체크포인트에서 RL이 실패하는 것이 이것으로 설명된다. VLM을 고정하면 그 특징이 적은 수의 학습 장면에 맞춰지지 않으므로 이 과정이 느려질 수 있다. 체크포인트마다 노이즈에 따라 행동이 얼마나 달라지는지 재면 직접 확인할 수 있다.

## 근거의 한계 {#limits-of-the-evidence}

처음 세 가지는 저자들이 말한 것이다.

1. **레시피마다 SFT 시드가 1개다.** RL 시드 3개로는 결과가 SFT 실행에 얼마나 좌우되는지 알 수 없다.
2. **시뮬레이션뿐이다.** 손바닥 전략은 시뮬레이터의 성공률이 실제 기술을 과장할 수 있음을 보여 준다.
3. **체크포인트를 미리 고르는 기준이 없다.** 움직임을 눈으로 보라는 것은 제안이며 시험한 규칙이 아니다.
4. **RL 방법이 하나다.** DSRL은 정책의 가중치를 바꿀 수 없다. PPO처럼 VLA를 바꾸는 RL에서도 같은 레시피가 가장 좋은지는 시험하지 않았다.
5. **레시피인가, 체크포인트인가.** 논문은 체크포인트가 레시피보다 덜 중요하다고 말한다. 학습 위치의 Expert-only에서는 맞다. 외삽 위치에서 모든 레시피를 보면 두 효과의 크기가 비슷하다. 평균의 차이는 ScrewLightbulb에서 체크포인트 사이 72점, 레시피 사이 59점이고, CoffeePressButton에서 각각 48점과 53점이다.
6. **일부 수치는 시험 횟수가 적다.** ScrewLightbulb의 RL 후 외삽 결과는 구성마다 에피소드 60개에서 나온다(위치 2개, 시드 3개에 10개씩).
7. **과제 두 개, 손 하나, 기반 모델 하나다.** 정책마다 데모 수십 개로만 학습한다. 데이터가 더 많으면 레시피의 순서가 바뀔 수 있다.

본문과 다른 세부 사항도 하나 있다. 논문은 CoffeePressButton에서 Frozen-LM의 SFT 성공률이 가장 높다고 한다. 표에서 이것은 외삽 위치에서 성립한다. 학습 위치에서는 LoRA-LM이 더 높다(독립 노이즈의 최고값이 88%와 78%).

## RL 전의 SFT에 주는 의미 {#what-this-means-for-sft-before-rl}

이 절은 나의 추론이다.

- **SFT는 RL 후의 결과로 평가한다.** RL 전 성공률은 다른 질문에 대한 답이다. 재시도 데모가 RL 전이 아니라 RL 후 성공률을 바꾸는 SCORE의 결과와도 맞는다.
- **이른 체크포인트를 저장한다.** 학습 길이는 추가 비용 없이 바꿔 볼 수 있고, 레시피만큼 결과를 바꾼다.
- **VLA의 PPO에 대해서는 가설이다.** PPO도 현재 정책으로 데이터를 모으므로 행동의 다양성에 의존한다. 그러나 가중치를 바꿀 수 있어서 잃은 행동을 되찾을 수도 있다. [PPO 노트](/notes/ko/ppo-vla-pi0/)는 RL 동안 VLM을 고정하는 설정을 설명한다. SFT 동안 고정하는 것은 별개의 선택이다.
- **커버리지가 더 나은 기준일 수 있다.** 같은 시작 상태에서 여러 번 시도할 때의 성공률(pass@k)은 성공으로 이어지는 노이즈가 있는지를 잰다. [다른 연구](https://arxiv.org/abs/2611.01565)는 이것으로 체크포인트를 비교한다. 이 논문은 이 값을 보고하지 않는다.

## 실무 권장 사항 {#practical-recommendations}

앞의 세 항목은 DSRL 실험에서 나온 것이고, 나머지는 나의 추론이다.

1. VLM을 고정하고 액션 전문가를 전부 학습하는 것에서 시작한다.
2. SFT 성공률만으로 레시피나 체크포인트를 고르지 않는다.
3. 이른 체크포인트와 늦은 체크포인트 최소 하나씩에서 RL을 해 본다. 이른 쪽은 영상을 확인한다.
4. RL이 학습하지 않은 위치에서 시험한다. 학습 위치보다 레시피의 차이가 뚜렷하게 드러난다.
5. RL 전에 노이즈에 따라 행동이 얼마나 달라지는지 재고, 성공률과 함께 보고한다.

## 참고 문헌과 재현 정보 {#references-and-reproducibility}

- 모든 수치는 arXiv 1판(2026년 11월 18일)에서 가져왔다. 표 5의 40행을 모두 옮기고 스크립트로 PDF의 텍스트와 대조했다. 평균, 상관, 선택 규칙 시험은 직접 계산했다. 모델을 학습하거나 실행하지 않았다.
- 언급한 방법: [DSRL](https://arxiv.org/abs/2506.15799), [LoRA](https://arxiv.org/abs/2106.09685), [SCORE](https://arxiv.org/abs/2606.27475), [PostBC](https://arxiv.org/abs/2512.16911).
- 그래프 스타일과 색: [figures4papers](https://github.com/ChenLiu-1996/figures4papers) (CC BY-NC 4.0). 그리기 코드는 새로 작성했다.
