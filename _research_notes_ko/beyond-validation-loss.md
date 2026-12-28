---
layout: research-notes
title: "검증 손실 너머: SFT 다음 단계를 정하는 커버리지"
subtitle: "Beyond Validation Loss: Coverage and Reliability Dynamics in Robot Policy Pretraining"
note_authors:
  - name: "Jeonghyeon Kim"
    url: "https://ma-kjh.github.io/"
date: 2026-12-28
kind: "연구 노트"
topic: "VLA"
math: true
summary: "지도 학습을 오래 하면 로봇 정책은 쉬운 시작 상태에서 더 확실해지고 어려운 시작 상태를 잃는다. pass@k로 이것을 재는 방법, 롤아웃 없이 체크포인트를 고르는 방법, 데이터 증강으로 손실을 막는 방법, VLA에서 시험한 범위를 정리했다."
tags: ["VLA", "SFT", "Reinforcement Learning", "Coverage", "Checkpoint Selection"]
lang: ko
translation_of: /notes/beyond-validation-loss/
permalink: /notes/ko/beyond-validation-loss/
---

로봇 정책 $$\pi_\theta(a \mid o)$$는 관측 $$o$$를 입력으로 받아 행동 청크 $$a$$의 분포를 출력한다. 먼저 데모로 지도 학습을 하고, 그다음 강화 학습(RL)이나 추가 SFT(supervised fine-tuning)로 개선한다. 지도 학습은 **체크포인트**를 여러 개 만들고, 그중 하나를 골라 다음 단계로 넘겨야 한다.

보통은 마지막 체크포인트나, 검증 손실 또는 성공률이 가장 좋은 것을 고른다. 이 논문은 이런 기준이 중요한 성질을 놓친다는 것을 보인다. 여러 번 시도할 수 있다면, 정책이 **한 번이라도** 성공할 수 있는 시작 상태는 얼마나 되는가? 논문은 이것을 **커버리지(coverage)**라고 부르고 pass@k로 잰다.

**핵심 결과.** 지도 학습을 오래 하면 커버리지는 일찍 최대가 된 뒤 떨어지고, 성공률은 거의 그대로이거나 계속 오른다. 성공률이 비슷하면서 커버리지가 더 큰 이른 체크포인트가 RL 후에 더 좋다. 시뮬레이션 과제 다섯 개에서 마지막 체크포인트보다 6~12%p 높다.

**VLA에서 시험한 범위.** VLA(vision-language-action) 모델인 $$\pi_{0.5}$$를 학습할 때도 커버리지가 줄었다. 거기서 다음 단계는 RL이 아니라 SFT였다. RL 실험은 모두 더 작은 정책으로 했다.

**출처:** Sun, Simchowitz, Song, *Beyond Validation Loss: Coverage and Reliability Dynamics in Robot Policy Pretraining*, 2026. [논문](https://arxiv.org/abs/2611.01565) · [프로젝트 페이지](https://zhanyisun.github.io/robot-policy-learning-dynamics/) · [코드](https://github.com/real-stanford/policy-learning-dynamics) · [데이터와 체크포인트](https://huggingface.co/datasets/wintermelontree/robot_policy_overfitting_study)

**다른 노트와의 관계.** [알맞은 체크포인트](/notes/ko/right-checkpoint/)도 SFT를 오래 하면 이후의 RL이 나빠진다는 것을 보이지만, 체크포인트를 미리 고르는 방법은 제안하지 않는다. 이 논문은 하나를 제안한다. [PostBC](/notes/ko/postbc/)는 이 논문의 비교 대상이다.

## 커버리지와 신뢰도 {#coverage-and-reliability}

### pass@k의 정의 {#definition-of-passk}

시작 상태 $$c$$를 고정한다. 예를 들면 모든 물체의 위치다. $$c$$에서 롤아웃 한 번이 성공할 확률을 $$q(c)$$라고 하면

$$
\text{pass@}k = \mathbb{E}_{c}\left[\,1 - (1 - q(c))^k\,\right].
$$

같은 시작에서 독립적으로 $$k$$번 실행했을 때 한 번이라도 성공할 확률을 시작 상태에 대해 평균한 값이다.

- **pass@1**은 보통의 성공률이다. 논문은 이것을 **신뢰도(reliability)**라고 부른다.
- **k가 큰 pass@k**는 **커버리지**, 곧 성공이 아직 가능한 시작 상태의 비율을 잰다.

### 성공률만으로 부족한 이유 {#why-the-success-rate-is-not-enough}

<figure style="margin: 24px 0;" id="figure-1">
  <img src="{{ '/assets/images/research-notes/beyond-validation-loss-coverage.webp' | relative_url }}" alt="지어낸 두 정책이 시작 상태 다섯 개에서 다섯 번씩 시도한 결과. 하나는 모든 시작을 한 번씩 풀고, 다른 하나는 한 시작만 늘 푼다.">
  <figcaption><small><strong>그림 1.</strong> 성공 횟수가 같은 두 정책의 지어낸 예. 정책 A는 모든 시작을 다섯 번 중 한 번 푼다. 정책 B는 한 시작을 늘 풀고 나머지는 한 번도 풀지 못한다.</small></figcaption>
</figure>

두 정책의 성공률은 모두 20%이다. RL에는 매우 다르다. RL이 배우려면 성공한 롤아웃이 필요하다. 정책 A는 모든 시작에서 성공을 만들고, 정책 B는 이미 푸는 시작에서만 만든다.

## 지도 학습 동안 일어나는 일 {#what-happens-during-supervised-training}

<figure style="margin: 24px 0;" id="figure-2">
  <img src="{{ '/assets/images/research-notes/beyond-validation-loss-dynamics.webp' | relative_url }}" alt="Threading 과제와 VLA의 학습 중 pass@k, 그리고 체크포인트를 고르는 데 쓰는 두 오프라인 점수.">
  <figcaption><small><strong>그림 2.</strong> (a) 한 과제의 데모 200개로 학습한 diffusion 정책. (b) 과제 65개로 학습한 π<sub>0.5</sub>. (c) 아래에서 설명하는 오프라인 점수. 낮을수록 좋다. 점선은 논문의 기준이 고른 체크포인트다. 값은 논문 그림 1과 4의 곡선에서 읽었다.</small></figcaption>
</figure>

- **k가 클수록 최대가 일찍 온다.** Threading에서 pass@32는 에폭 200에 가장 높고(0.94) 에폭 800에는 0.74로 떨어진다. pass@1은 에폭 350 무렵까지 오른 뒤 0.33 근처에 머문다.
- **성공이 양극화된다.** 쉬운 시작은 더 확실해지고, 어려운 시작은 마지막 성공 가능성을 잃는다. 평균은 이것을 가린다. 논문은 시작 상태 500개마다 성공 횟수를 세어 확인한다.
- **$$\pi_{0.5}$$에서는 마지막 체크포인트가 두 면에서 모두 나쁘다.** pass@32는 0.84에서 0.66으로 떨어진다. pass@1도 30,000스텝의 0.43에서 100,000스텝의 0.40으로 떨어진다. 그러므로 "신뢰도는 계속 좋아진다"는 이 실험의 VLA에서는 성립하지 않는다.

### 원인: 낮은 노이즈에서의 과적합 {#the-cause-overfitting-at-low-noise}

Diffusion 정책은 노이즈에서 출발해 조금씩 노이즈를 없앤다. 저자들은 커버리지 손실의 원인을 이 과정의 마지막 스텝에서 찾는다.

- **정책이 자기 학습 데이터 쪽으로 움직인다.** 서로 다른 데이터로 학습한 두 정책은 처음에 비슷해지다가 나중에 갈라진다.
- **검증 오차는 낮은 노이즈에서만 커진다.** 높은 노이즈에서는 오래 학습하는 것이 여전히 도움이 된다.
- **직접 시험.** 마지막 체크포인트를 실행하되 노이즈 제거 10스텝 중 마지막 두 스텝에만 이른 가중치를 쓴다. 그러면 이른 체크포인트의 pass@10이 대부분 돌아온다. 다른 두 스텝을 바꾸면 거의 효과가 없다.
- **이미지 인코더가 주된 원인은 아니다.** 인코더를 고정하거나 상태를 입력으로 써도 커버리지가 떨어진다.

데모가 200개가 아니라 500개이면 손실이 대체로 더 작고, 여러 경우에 더 늦게 시작된다.

## 롤아웃 없이 체크포인트 고르기 {#choosing-a-checkpoint-without-rollouts}

pass@k를 재려면 같은 시작에서 롤아웃을 많이 해야 하는데, 실제 로봇에서는 어렵다. 논문은 이것을 학습에 쓰지 않은 데모에 대한 예측 오차로 대신한다.

1. **떼어 둔 데모(held-out demonstrations)**에서 관측을 많이 가져온다.
2. 관측마다 체크포인트에서 행동 청크 64개를 뽑고, 시연된 청크와의 제곱 오차를 각각 계산한다.
3. 오차를 정렬해서 5%부터 95%까지 백분위수 19개를 구한다. 백분위수마다 관측에 대해 평균하면 체크포인트 $$\tau$$와 백분위수 $$u$$의 $$\bar{Q}_\tau(u)$$가 된다.
4. 백분위수마다 로그를 취하고 모든 체크포인트에 대해 정규화한다. 0이 가장 좋은 체크포인트, 1이 가장 나쁜 체크포인트다.
5. 50% 미만의 백분위수를 평균한 것이 **커버리지 위험(coverage risk)**, 나머지를 평균한 것이 **신뢰도 위험(reliability risk)**이다.
6. 둘 중 큰 값이 가장 작은 체크포인트를 고른다.

$$
\tau^\star = \arg\min_\tau \max\{\, r_{\text{cov}}(\tau),\; r_{\text{rel}}(\tau) \,\}.
$$

**두 위험의 의미.** 낮은 백분위수는 **일부** 표본이 시연에 가까운지를 묻는다. 높은 백분위수는 **거의 모든** 표본이 가까운지를 묻는다. 그림 2c에서 앞의 것은 에폭 200 뒤에 나빠지고 뒤의 것은 계속 좋아진다. 둘이 만나는 에폭 350이 선택된다.

**64개 중 가장 좋은 것만 보면 안 되는 이유.** 그러면 너무 이른 체크포인트를 고르게 된다. 그런 정책은 아주 좋은 표본도 있지만 나쁜 표본도 많고, 롤아웃에는 모든 스텝에서 좋은 행동이 필요하다.

**선택의 품질.** 저자들은 측정한 pass@k로 정한 이상적인 선택과 비교한다. 대부분의 설정에서 둘은 같거나 가깝다. 학습을 1,600에폭까지 계속해도 선택은 안정적이다.

## 손실을 막기: JointAug {#avoiding-the-loss-jointaug}

체크포인트를 고르는 것은 학습 한 번 안에서 타협점을 찾는 것일 뿐이다. 두 번째 제안은 커버리지가 떨어지지 않도록 학습을 바꾼다.

**JointAug**는 관측과 행동의 쌍에 대한 생성 모델 $$G(o, a)$$를 학습한다. 그다음 정책을 진짜 쌍 절반과 생성한 쌍 절반으로 학습한다. 이미지와 행동을 함께 생성하므로 서로 맞는다. 생성한 쌍은 생성 모델이 학습 데이터 쪽으로 치우치기 시작하는 무렵의 체크포인트 다섯 개에서 뽑는다.

**VLA용 변형**은 더 단순하다. 과제 65개의 이미지를 생성하는 것은 비싸기 때문이다. 선택한 체크포인트에서 관측마다 뽑은 행동이 얼마나 달라지는지 재고, 그 크기의 노이즈를 행동에 더해 학습을 이어 간다.

<figure style="margin: 24px 0;" id="figure-3">
  <img src="{{ '/assets/images/research-notes/beyond-validation-loss-augmentation.webp' | relative_url }}" alt="두 과제와 VLA에서 표준 학습, PostBC, 증강의 학습 중 pass@10과 pass@1.">
  <figcaption><small><strong>그림 3.</strong> 학습 중 pass@10(실선)과 pass@1(점선). "Augmentation"은 (a)와 (b)에서 JointAug, (c)에서 행동만 바꾸는 변형이다. 값은 논문의 그림 5에서 읽었다.</small></figcaption>
</figure>

- **JointAug는 커버리지를 지킨다.** 3-Piece Assembly에서 마지막 pass@10은 0.86이고, 표준 학습은 0.59이다. pass@1도 0.33에서 0.50으로 오른다.
- **PostBC도 표준 학습보다 커버리지를 더 지킨다.** 다만 일부 과제에서 pass@1이 더 낮다(Threading에서 0.27과 0.33).
- **VLA에서** 마지막 pass@10은 단순한 변형이 0.75, PostBC가 0.71, 표준 학습이 0.60이다.

## 다음 단계에 주는 이득 {#what-it-brings-for-the-next-step}

### 잔차 RL {#residual-rl}

RL 방법은 DICE-RL이다. 정책을 고정하고, 그 행동에 더할 작은 보정만 학습한다.

<figure style="margin: 24px 0;" id="figure-4">
  <img src="{{ '/assets/images/research-notes/beyond-validation-loss-rl.webp' | relative_url }}" alt="다섯 과제에서 마지막 체크포인트, 선택한 체크포인트, JointAug의 RL 전 pass@10과 RL 후 성공률 막대그래프.">
  <figcaption><small><strong>그림 4.</strong> (a) RL 전 pass@10. (b) RL 곡선 끝의 성공률. RL 예산은 과제마다 다르다. 값은 논문의 그림 5와 6에서 읽었다. 논문에는 표가 없다.</small></figcaption>
</figure>

- **다섯 과제 모두에서 선택한 체크포인트가 마지막 것보다 좋다.** 차이는 0.06~0.12이다.
- **JointAug가 다섯 과제 모두에서 가장 좋다.** 게다가 마지막 체크포인트를 쓴다. 고를 필요가 없다.
- **pass@10이 모든 것을 설명하지는 않는다.** Square에서 선택한 것과 마지막 것의 pass@10은 거의 같지만(0.40과 0.39), RL 후에는 0.73과 0.67이 된다.

### 더 이른 체크포인트 {#an-even-earlier-checkpoint}

저자들은 커버리지가 더 크고 성공률이 더 낮은 체크포인트(에폭 100 또는 200)에서도 RL을 시작해 본다. RL이 끝났을 때 Hammer Cleanup(0.90과 0.81)과 Mug Cleanup(0.98과 0.92)에서는 선택한 것보다 좋고, Threading(0.90과 0.97)에서는 나쁘다. Threading과 Mug Cleanup에서는 처음에 더 느리다. **그러므로 가장 좋은 출발점은 RL 예산에 달려 있고,** 이 기준이 그것을 찾는다고 주장하지도 않는다.

### 정책 전체를 바꾸는 RL {#rl-that-updates-the-whole-policy}

잔차 RL은 고정된 정책의 표본에 직접 의존한다. 그래서 저자들은 PPO와 비슷한 목적 함수로 모든 가중치를 바꾸는 OGPO도 시험한다. 다섯 과제 중 네 개에서 선택한 체크포인트가 더 좋다. 이 정책들은 작고, 이미지 대신 시뮬레이터 상태를 쓰며, flow matching으로 행동을 만든다.

### 다른 쓰임 {#other-uses}

| 다음 단계 | 설정 | 선택한 체크포인트 | 마지막 체크포인트 |
| --- | --- | ---: | ---: |
| 과제 18개에 대한 $$\pi_{0.5}$$의 SFT, pass@1 | RoboCasa | 0.58 | 0.49 |
| 과제 18개에 대한 $$\pi_{0.5}$$의 SFT, pass@32 | RoboCasa | 0.90 | 0.81 |
| 자기 성공으로 다시 학습, pass@1 | Threading | 0.371 | 0.321 |
| 자기 성공으로 다시 학습, pass@1 | Mug Cleanup | 0.558 | 0.502 |
| 다음 단계 없는 실제 로봇, pass@1 | Push-T | 0.62 | 0.52 |
| 다음 단계 없는 실제 로봇, pass@5 | Push-T | 0.95 | 0.75 |

실제 로봇 시험은 시작 상태 20개에서 다섯 번씩 시도한다. pass@5의 차이는 시작 20개 중 19개와 15개다. 피셔 정확 검정으로 계산하면 $$p = 0.18$$이므로, 이 결과만으로는 근거가 약하다.

## 근거의 한계 {#limits-of-the-evidence}

1. **VLA에서 RL을 하지 않았다.** $$\pi_{0.5}$$에서는 SFT만 이어진다. 커버리지가 VLA의 PPO 결과도 예측하는지는 아직 모른다.
2. **RL 방법이 커버리지에 유리할 수 있다.** DICE-RL은 탐색할 때 고정된 정책에서 행동 16개를 뽑아 크리틱이 가장 좋다고 보는 것을 쓴다. 아주 좋은 표본이 몇 개 있는 정책이 바로 이득을 본다. 설정 표를 보고 내가 판단한 것이다. 그래서 OGPO 실험이 중요하지만, 거기 쓴 정책은 작다.
3. **수치가 적다.** RL 결과는 곡선으로만 나온다. RL 시드는 3개다. 지도 학습을 반복했는지는 적혀 있지 않다.
4. **커버리지는 일반적인 예측 지표가 아니다.** 저자들도 그렇게 말한다. 성공률이 비슷한 체크포인트끼리 비교할 때 도움이 된다. 훨씬 이른 체크포인트의 순서는 과제와 예산에 달려 있다.
5. **떼어 둔 데모가 필요하다.** 공개된 코드는 데모 200개로 학습한 정책에 떼어 둔 데모 800개를 쓴다. 실제 로봇 실험은 740개 중 60개를 썼다. 데모가 수십 개뿐이면 그만큼 학습 데이터가 줄고 추정도 불확실해진다. 몇 개면 충분한지는 시험하지 않았다.
6. **시뮬레이션 데모의 일부는 생성된 것이다.** MimicGen 과제는 사람의 데모 몇 개로 프로그램이 만든 데모를 쓴다. 사람이 만든 데이터보다 서로 더 비슷할 수 있다.

그림 10에는 맞지 않는 부분이 하나 있다. Square에서 선택한 체크포인트가 한 칸에는 0.5M 스텝, 다음 칸에는 0.6M 스텝으로 적혀 있다.

## RL 전의 SFT에 주는 의미 {#what-this-means-for-sft-before-rl}

이 절은 나의 추론이다.

- **커버리지는 비어 있던 기준의 후보다.** 알맞은 체크포인트 논문은 SFT 성공률이 RL 후 결과를 안정적으로 예측하지 못한다는 것을 보인다. 이 논문은 RL 전에 계산할 수 있는 지표를 제시한다. 내가 찾은 범위에서는 VLA와 RL의 조합으로 시험한 연구가 아직 없다.
- **바로 해 볼 실험이 있다.** $$\pi_{0.5}$$를 파인튜닝하면서 체크포인트 8~16개를 저장하고, pass@1, pass@k, 오프라인 점수를 잰 뒤, 그중 몇 개에서 같은 RL을 한다. 그리고 어떤 지표가 순서를 예측하는지 비교한다.
- **실패의 두 이유도 구분된다.** $$q(c) = 0$$인 시작에는 새 데이터가 필요하다. $$q(c)$$가 작지만 0보다 큰 시작은 RL로 좋아질 수 있다. 시작마다 pass@k를 재면 어느 쪽인지 알 수 있다.
- **RL 동안에도 커버리지를 관찰할 수 있다.** 같은 지표로 RL 자체가 시작 상태를 잃는지 볼 수 있다. 논문은 이것을 다루지 않는다.

## 실무 권장 사항 {#practical-recommendations}

앞의 네 항목은 실험에서 나온 것이고, 마지막은 논문이 쓰는 추정 방법이다.

1. SFT 내내 체크포인트를 저장하고, 습관적으로 마지막 것을 쓰지 않는다.
2. 성공률만이 아니라, 고정한 시작 상태에서 여러 k의 pass@k를 보고한다.
3. 데모 일부를 검증용으로 남기고, 평균만이 아니라 오차 분포 전체를 본다.
4. RL 예산이 크면 선택한 것보다 더 이른 체크포인트도 시도한다.
5. pass@k는 한 시작의 롤아웃 $$K$$개를 모두 써서 계산한다. 성공이 $$s$$번이면 $$1 - \binom{K-s}{k} / \binom{K}{k}$$를 쓴다. 처음 $$k$$개만 쓰는 것보다 잡음이 적다.

## 참고 문헌과 재현 정보 {#references-and-reproducibility}

- 모든 결과는 arXiv 1판(2026년 11월 1일)에서 가져왔다. 논문에 표가 적어서 PDF의 벡터 그래픽에서 곡선 값을 읽었다. 본문에도 나오는 값 네 개와 비교하면 차이가 최대 0.004이다.
- 그림 2c에서는 추출한 곡선으로 논문의 선택(에폭 350)을 다시 얻었다. 표본 수, 백분위수, 떼어 둔 데모의 수는 공개된 코드에서 확인했다. 코드를 실행하거나 정책을 학습하지 않았다.
- 피셔 검정은 직접 계산했다. 실제 로봇 수치는 프로젝트 페이지에도 있다.
- 언급한 방법: [DICE-RL](https://arxiv.org/abs/2603.10263), [PostBC](https://arxiv.org/abs/2512.16911). 부록은 [TMRL](https://arxiv.org/abs/2605.12236)과도 비교하는데, 이 설정에서는 JointAug보다 커버리지를 덜 지켰다.
- 그래프 스타일과 색: [figures4papers](https://github.com/ChenLiu-1996/figures4papers) (CC BY-NC 4.0). 그리기 코드는 새로 작성했다.
