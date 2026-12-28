---
layout: research-notes
title: "SCORE: RL로 개선할 정책에는 어떤 데모를 넣을까"
subtitle: "재시도 데이터, 플레이 데이터, 기본 정책의 support"
note_authors:
  - name: "Jeonghyeon Kim"
    url: "https://ma-kjh.github.io/"
date: 2026-12-28
kind: "연구 노트"
topic: "VLA"
math: true
summary: "지도 학습한 정책을 나중에 강화 학습으로 개선할 때 어떤 데모를 넣어야 하는지, SCORE의 실험이 보여 주는 것과 보여 주지 않는 것."
tags: ["VLA", "SFT", "Reinforcement Learning", "Demonstrations", "Flow Steering"]
lang: ko
translation_of: /notes/score-demonstrations/
permalink: /notes/ko/score-demonstrations/
---

로봇 정책은 관측 $$o$$를 입력으로 받아 행동 $$a$$를 출력한다. 학습은 두 단계로 하는 경우가 많다. 먼저 데모로 지도 학습을 해서 기본 정책 $$\pi_{\text{base}}$$를 얻는다. 이를 BC(behavioral cloning) 또는 SFT(supervised fine-tuning)라고 한다. 그다음 강화 학습(RL)이 과제 보상으로 이 정책을 개선한다.

SCORE는 두 번째 단계의 방법이다. 이 노트는 SCORE의 실험으로 첫 번째 단계를 살펴본다. 질문은 하나다. **나중에 RL을 한다면 어떤 데모를 모아야 하는가?**

**핵심 결과.** 크기가 같은 두 데이터셋으로 학습한 기본 정책은 실제 로봇 성공률이 30%로 같았다. 같은 방법으로 RL을 한 뒤에는 하나가 40%, 다른 하나가 100%가 되었다. 더 좋은 쪽에는 로봇이 놓친 뒤 다시 잡는 재시도(retry) 데모가 들어 있었다. RL 전 성공률에는 이 차이가 드러나지 않았다.

**출처:** Yu, Huey, Mukadam, Nagabandi, Gupta, *Support-Constrained RL Enables Real-World Policy Improvement without Real-World Experience*, 2026. [논문](https://arxiv.org/abs/2606.27475) · [프로젝트 페이지](https://weirdlabuw.github.io/score/). 프로젝트 페이지에는 코드가 "coming soon"으로 표시되어 있다(2026년 12월 28일 확인).

**범위.** 이 논문의 기본 정책은 VLA(vision-language-action) 모델이 아니다. 과제당 실제 데모 90~170개로 학습한 flow matching 정책이며, 포인트 클라우드와 관절 위치를 입력으로 받고 언어 지시문은 쓰지 않는다. VLA 정책에도 같은 질문을 할 수 있지만, 수치가 그대로 옮겨진다는 보장은 없다.

## 방법 {#method}

<figure style="margin: 24px 0;" id="figure-1">
  <img src="{{ '/assets/images/research-notes/score-demonstrations-pipeline.webp' | relative_url }}" alt="세 종류의 실제 데모로 기본 정책을 학습해 고정하고, 시뮬레이션 RL이 잠재 입력과 작은 보정을 학습하는 과정.">
  <figcaption><small><strong>그림 1.</strong> SCORE의 구조. 실제 데모로 기본 정책을 학습한 뒤 고정한다. 시뮬레이션 RL은 어떤 잠재 변수 <em>z</em>를 넣을지와 작은 보정을 학습한다. 둘을 합친 정책은 추가 학습 없이 실제 로봇에서 실행한다.</small></figcaption>
</figure>

### 기본 정책 {#base-policy}

기본 정책은 조건부 flow matching 모델이다. 잠재 변수(latent) $$z \sim \mathcal{N}(0, I)$$에서 출발해 학습된 속도장을 적분하면 행동 $$a = \pi_{\text{base}}(o, z)$$가 나온다. 관측이 같아도 $$z$$가 다르면 행동이 달라진다.

**도달 가능 집합(reachable set)**은 한 관측에서 기본 정책이 만들 수 있는 모든 행동의 집합이다.

$$
\mathcal{A}_{\text{base}}(o) = \{\, \pi_{\text{base}}(o, z) : z \in \mathcal{Z} \,\}, \qquad \mathcal{Z} = [-3, 3]^d .
$$

### Support 제약 {#support-constraint}

SCORE는 시뮬레이션의 보상 합을 최대화하되, 모든 행동을 도달 가능 집합에서 거리 $$\epsilon$$ 이내로 제한한다. 논문은 이 범위를 soft support라고 부른다.

$$
\max_{\pi}\; J_{\text{sim}}(\pi) \quad \text{subject to} \quad \pi \in \text{soft-supp}(\pi_{\text{base}}) .
$$

목적은 실제 로봇으로의 전이다. 이 제약이 없으면 RL이 시뮬레이터의 오차를 이용할 수 있다.

### Flow steering {#flow-steering}

제약은 Residual Flow Steering으로 구현한다. RL은 PPO로 작은 정책 두 개를 학습하고, $$\pi_{\text{base}}$$의 가중치는 바꾸지 않는다.

$$
a = \pi_{\text{base}}\big(o, \text{clip}(z)\big) + \text{clip}(a_r), \qquad z \sim \pi_{\text{steer}}(\cdot \mid o), \quad a_r \sim \pi_{\text{res}}(\cdot \mid o) .
$$

- $$\pi_{\text{steer}}$$는 잠재 변수를 고른다. 곧 도달 가능 집합 안에서 행동을 고르는 것이다.
- $$\pi_{\text{res}}$$는 관절 목표마다 최대 1.72°의 보정을 더한다.
- 보상은 희소(sparse)하다. 과제에 성공했을 때만 주어진다. 관절 속도와 행동 변화율에 대한 작은 벌점이 추가된다.

**데이터에 대한 의미.** RL은 도달 가능한 행동을 더 자주 하게 만들 수 있다. 도달 가능 집합에서 멀리 떨어진 행동은 만들지 못한다. 이 집합을 정하는 것이 데모이므로, 데모가 RL로 얻을 수 있는 성능을 제한한다.

## 데모에 관한 실험 {#experiments-on-demonstrations}

이 절의 성공률은 모두 실제 로봇에서 측정한 값이다. 로봇은 Franka FR3 팔에 관절 16개의 LEAP 손을 단 것이다. RL은 시뮬레이션에서 했다.

<figure style="margin: 24px 0;" id="figure-2">
  <img src="{{ '/assets/images/research-notes/score-demonstrations-demos.webp' | relative_url }}" alt="재시도 데이터, 플레이 데이터, 데모 개수에 따른 RL 전후 성공률.">
  <figcaption><small><strong>그림 2.</strong> RL 전후의 실제 로봇 성공률. 논문의 그림 6, 10, 11을 다시 그렸다. (a) Cube Pinch. (b) 큐브 잡기를 작업 공간의 왼쪽에서 평가한 결과. (c) Cube Pinch. 이 패널의 값은 그래프에서 읽었으며 오차는 약 1%p이다. 논문은 이 실험들의 시행 횟수와 불확실성을 밝히지 않았다.</small></figcaption>
</figure>

### 재시도 데모 {#retry-demonstrations}

재시도 데모에는 일부러 놓치기, 떨어뜨리기, 큐브 건드리기와 그 뒤의 회복이 담겨 있다. 두 데이터셋 모두 데모가 110개다.

| 데이터셋 | RL 전 | RL 후 |
| --- | ---: | ---: |
| 최적 70 + 최적 잡기 40 추가 | 30% | 40% |
| 최적 70 + 재시도 40 | 30% | **100%** |

논문에서 가장 잘 통제된 비교다. 데이터셋 크기, 과제, RL 전 성공률이 모두 같다.

### 플레이 데이터 {#play-data}

플레이(play) 데이터는 과제에 성공하지 않은 상호작용이다. 여기서는 팔이 작업 공간 왼쪽의 큐브 쪽으로 움직이지만 한 번도 잡지 않는다.

| 데이터셋 | 왼쪽, RL 전 | 왼쪽, RL 후 |
| --- | ---: | ---: |
| 오른쪽 데모 40 | 10% | 30% |
| 같은 데모 40 + 왼쪽 플레이 10 | 10% | **64%** |

두 번째 데이터셋은 크기도 40개가 아니라 50개로 더 크다. 따라서 향상을 데이터의 종류만으로 설명할 수는 없다.

### 데모 개수 {#number-of-demonstrations}

데모를 10개에서 100개로 늘리면 기본 정책은 약 22%에서 30%로, RL 후 정책은 약 44%에서 100%로 올랐다. RL 전의 작은 변화에 RL 후의 큰 변화가 따라왔다.

### 다른 과제의 데모 {#demonstrations-of-other-tasks}

세 과제의 데모를 합쳐 기본 정책 하나를 학습한 실험도 있다. 마지막 행은 큐브의 초기 위치 범위를 더 넓은 Bottle Grasp의 범위로 바꾼 것이다.

| 평가 | 기본, 한 과제 | 기본, 세 과제 | RL 후, 한 과제 | RL 후, 세 과제 |
| --- | ---: | ---: | ---: | ---: |
| Bottle Grasp | 88% | 60% | 100% | 100% |
| Cube Pinch | 30% | 25% | 100% | 100% |
| Credit Card Pick | 10% | 10% | 81% | 75% |
| Cube Pinch, 넓은 초기 위치 | 10% | 10% | 55% | **95%** |

RL 전에는 세 과제를 합친 정책이 모든 행에서 같거나 더 낮았다. RL 후에는 다른 과제의 행동을 다시 쓸 수 있는 마지막 행에서 더 높았다.

### 데이터에 없는 행동 {#a-missing-behavior}

저자들은 데모에 없던 물체인 당근을 집는 RL도 했다. 병 정책에서 출발하면 67%, 컵 정책에서 출발하면 0%였다. 저자들에 따르면 병 정책은 필요한 집기 동작을 가끔 하지만 컵 정책은 하지 않는다.

## 해석 {#interpretation}

<figure style="margin: 24px 0;" id="figure-3">
  <img src="{{ '/assets/images/research-notes/score-demonstrations-support.webp' | relative_url }}" alt="잡기에 실패한 상태에서 재시도 데이터가 없으면 들어 올리기만, 있으면 다시 잡기도 도달 가능 집합에 들어 있다.">
  <figcaption><small><strong>그림 3.</strong> 재시도 결과에 대한 가능한 설명. 개념도이며 데이터가 아니다. 최적 데모만으로 학습한 정책은 놓친 뒤 다시 잡는 예를 본 적이 없다.</small></figcaption>
</figure>

RL 전 성공률과 도달 가능 집합은 서로 다른 성질이다.

- **RL 전 성공률**은 정책이 좋은 행동을 얼마나 자주 뽑는지에 달려 있다.
- **RL 후 결과**는 중요한 상태에서 좋은 행동을 한 번이라도 뽑을 수 있는지에 달려 있다.

재시도 데모는 실패한 뒤의 상태에서 할 행동을 추가한다. 기본 정책은 아마 이 행동을 너무 드물게 하거나 부정확하게 해서 자기 성공률을 올리지 못한다. RL은 이 행동을 자주 하게 만들 수 있다. 저자들은 SCORE가 Cube Pinch에서 잡기에 실패한 뒤 일관되게 회복하는 법을 배웠다고 보고한다. 다만 두 데이터셋에서 놓친 뒤의 도달 가능 집합을 직접 재지는 않았다. 따라서 그림 3의 설명은 추론이다.

이 결과는 RL의 출발점으로서 지도 학습 정책을 다룬 다른 연구들과도 맞는다. 그 연구들은 [RL의 초기 정책으로서의 SFT 정책](/notes/ko/sft-init-for-rl/)에 정리했다.

## 전체 결과 {#overall-results}

참고로 과제 8개의 실제 로봇 성공률은 다음과 같다. 방법마다 과제당 30~60회 시행했다.

| 과제 | 데모 수 | 기본 정책 | SCORE |
| --- | ---: | ---: | ---: |
| Bottle Grasp | 100 | 88% | 100% |
| Cup Grasp | 100 | 57% | 100% |
| Lightbulb Screw | 90 | 56% | 100% |
| Dishrack Place | 100 | 53% | 90% |
| Cube Pinch | 100 | 30% | 100% |
| Soccer Push | 170 | 15% | 60% |
| Credit Card Pick | 130 | 10% | 81% |
| Ball Pour | 100 | 0% | 84% |
| **평균** | | **38.6%** | **89.3%** |

- 가장 좋은 비교 방법의 평균은 59.8%였다.
- Bottle Grasp, Cube Pinch, Soccer Push의 데이터셋에는 실패 뒤의 재시도가 이미 들어 있었다.
- Ball Pour는 0%에서 84%로 올랐다. 측정한 성공률이 0%라고 해서 필요한 행동이 도달 가능 집합 밖에 있다는 뜻은 아니다.

## 근거의 한계 {#limits-of-the-evidence}

1. **재시도 비교는 과제 하나뿐이다.** 통제된 비교는 Cube Pinch에서만 했다.
2. **불확실성을 알 수 없다.** 그림 2 실험의 시행 횟수가 나와 있지 않다. 똑같이 30%인 두 기본 정책도 실제로는 다를 수 있다.
3. **RL 방법이 하나다.** SCORE는 기본 정책을 고정하고 그 support 근처에 머물기 때문에 도달 가능 집합에 크게 의존한다. 모든 가중치를 바꾸는 방법은 덜 의존할 수 있다. 논문은 이를 시험하지 않았다.
4. **학습 설정에도 관련된 변화가 있다.** 병과 큐브 과제에서는 시뮬레이션 학습 중에 물체를 옮겨 회복할 실패를 일부러 만들었다. 이 인위적 실패를 빼면 실제 성공률이 100%에서 95%로 떨어졌다.
5. **재시도 데이터의 비율이 하나다.** 110개 중 40개인 경우만 시험했다.

## 실무 권장 사항 {#practical-recommendations}

앞의 두 항목은 실험에서 나온 것이고, 나머지는 나의 추론이다.

1. 나중에 RL을 한다면 지도 학습 정책의 성공률만으로 데이터셋을 고르지 않는다.
2. 실패에서 회복하는 데모를 넣고, 정책을 쓸 작업 공간의 영역을 모두 포함한다.
3. 회복 과정을 끝까지 기록한다. 놓친 순간에 끝나는 기록은 실패만 보여 주고 빠져나오는 방법은 보여 주지 않는다.
4. 두 데이터셋을 비교할 때는 데모 수와 RL 예산을 맞추고, RL 전후의 성공률을 함께 보고한다.
5. RL 없이 지도 학습 정책을 그대로 쓴다면, 이 결과는 재시도 데이터를 넣을 근거가 되지 않는다. 기본 정책의 성공률은 오르지 않았다.

## 참고 문헌과 재현 정보 {#references-and-reproducibility}

- 모든 수치는 논문 arXiv 2판(2026년 12월 11일)에서 가져왔다. 방법을 직접 실행하지는 않았다.
- 그림 2c의 수치는 논문 그림 6의 픽셀에서 측정했다. 나머지 수치는 논문에 인쇄되어 있다.
- Residual Flow Steering은 논문의 참고 문헌 [4]이다. 이 논문에 설명된 내용만 읽었다.
- 그래프 스타일과 색: [figures4papers](https://github.com/ChenLiu-1996/figures4papers) (CC BY-NC 4.0). 그리기 코드는 새로 작성했다.
