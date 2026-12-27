---
layout: research-notes
title: "RL의 초기 정책으로서의 SFT 정책"
subtitle: "성공률, 행동 커버리지, 체크포인트 고르는 법"
note_authors:
  - name: "Jeonghyeon Kim"
    url: "https://ma-kjh.github.io/"
date: 2026-12-27
kind: "연구 노트"
topic: "VLA"
math: true
summary: "어떤 지도 학습 정책이 RL의 좋은 출발점인지 정리한 노트. 로봇 정책과 언어 모델의 근거, 지표, VLA에서 아직 하지 않은 실험."
tags: ["VLA", "SFT", "Reinforcement Learning", "Initialization", "Exploration"]
lang: ko
translation_of: /notes/sft-init-for-rl/
permalink: /notes/ko/sft-init-for-rl/
---

VLA(vision-language-action) 정책은 카메라 이미지, 로봇 상태, 언어 지시문을 입력으로 받아 로봇 행동을 출력한다. 과제에 맞출 때는 보통 두 단계를 거친다. 먼저 데모로 지도 학습(SFT)을 해서 정책 $$\pi_{\text{SFT}}$$를 얻는다. 이를 BC(behavioral cloning)라고도 한다. 그다음 이 정책에서 출발해 강화 학습(RL)으로 $$\pi_{\text{RL}}$$을 얻는다.

이 노트의 질문은 어떤 $$\pi_{\text{SFT}}$$가 RL을 **마친 뒤** 가장 좋은 결과를 내는가이다. 정책 $$\pi$$의 성공률을 $$J(\pi)$$라고 하자. 다음 두 값은 혼동하기 쉽다.

- **RL 전 성능:** $$J(\pi_{\text{SFT}})$$. SFT 체크포인트는 보통 이 값으로 고른다.
- **초기 정책으로서의 가치:** $$\pi_{\text{SFT}}$$에서 출발해 정해진 양의 RL을 마친 뒤의 $$J(\pi_{\text{RL}})$$.

**짧은 답.** RL 전 성공률만으로는 충분하지 않다. 아래 연구들은 세 가지 조건을 가리킨다.

1. 정책이 가끔은 성공한다. 그래야 보상에 신호가 있다.
2. 가장 자주 하는 행동 외의 좋은 행동에도 어느 정도 확률을 준다. 이를 **커버리지(coverage)**라고 한다.
3. 실패가 지나치게 다양하지 않다. 무작위 노이즈는 커버리지를 늘리지만 새로운 실패도 늘린다.

<figure style="margin: 24px 0;" id="figure-1">
  <img src="{{ '/assets/images/research-notes/sftinit-concept.webp' | relative_url }}" alt="세 가지 행동 분포: 너무 좁은 분포, 가치가 높은 행동을 포함하는 분포, 노이즈가 전체에 퍼진 분포">
  <figcaption><small><strong>그림 1.</strong> 한 상태에서 SFT 정책이 가질 수 있는 세 가지 행동 분포. 데이터가 아니라 설명용 그림이다. 초록색 띠는 성공으로 이어지는 행동이다.</small></figcaption>
</figure>

## 다루는 연구 {#the-studies}

| 연구 | 분야 | 내용 |
| --- | --- | --- |
| PostBC (2025년 12월, ICML 2026) | 로봇 정책 | 커버리지 이론과, 커버리지를 늘리는 SFT 방법 |
| TMRL (2026년 5월) | 로봇 정책. VLA인 $$\pi_0$$ 포함 | 입력 노이즈로 커버리지를 만들고 RL 정책이 조절 |
| DICE-RL (2026년 3월) | 로봇 정책 | SFT 체크포인트를 비교하는 지표 |
| Quagmires (2025년 10월, ICLR 2026) | 언어 모델 | RL 후 결과를 예측하는 지표 |
| SFT Overtraining (2026년 6월, 워크숍) | 언어 모델 | 메커니즘과, 그것이 적용되지 않는 사례 |

SFT 단계를 바꿔 가며 RL 후 결과를 측정한 연구를 골랐다. 로봇 분야에는 몇 편뿐이어서, 이 질문을 더 큰 규모로 실험한 언어 모델 연구를 포함했다. 그 결과가 연속적인 로봇 행동에도 적용되는지는 확인되지 않았다.

## 1. PostBC: SFT는 RL에 필요한 행동을 없앨 수 있다 {#postbc-sft-can-remove-the-actions-that-rl-needs}

**출처:** Wagenmaker et al., *Posterior Behavioral Cloning: Pretraining BC Policies for Efficient RL Finetuning*, 2025. [논문](https://arxiv.org/abs/2512.16911) · [ICML 2026](https://icml.cc/virtual/2026/poster/65049)

**문제.** 대부분의 RL 파인튜닝은 현재 정책을 실행해 데이터를 모은다. 정책이 한 번도 뽑지 않는 행동은 평가되지 않는다. 논문은 **데모 행동 커버리지(demonstrator action coverage)**를 $$\gamma > 0$$에 대해 다음과 같이 정의한다.

$$
\pi(a \mid s) \ge \gamma\, \pi^{\beta}(a \mid s) \quad \text{for all } s, a
$$

$$\pi^\beta$$는 데모를 만든 사람의 정책이다. $$\gamma$$가 작으면 그 사람이 하는 행동을 보기까지 약 $$1/\gamma$$배의 샘플이 필요하다. 저자들은 데이터가 적을 때 일반 BC가 이런 행동을 놓칠 수 있음을 증명한다. 어떤 문제에서는 그 정책으로 롤아웃을 아무리 많이 모아도 데모 수준의 성능에 도달할 수 없다.

**방법.** 균일한 노이즈는 커버리지를 만들지만 성능을 떨어뜨린다. PostBC는 데이터만으로 행동이 불확실한 곳에만 노이즈를 더한다.

1. 데이터셋을 복원 추출한 여러 버전으로 행동 예측기 앙상블을 학습한다.
2. 상태마다 예측의 공분산 $$\mathrm{cov}(s)$$를 계산한다.
3. 노이즈를 더한 목표 $$a + \alpha w$$, $$w \sim \mathcal{N}(0, \mathrm{cov}(s))$$로 생성 정책을 학습한다.

여전히 지도 학습이며 보상이 필요 없다.

<figure style="margin: 24px 0;" id="figure-2">
  <img src="{{ '/assets/images/research-notes/sftinit-postbc.webp' | relative_url }}" alt="Robomimic 과제 3개와 LIBERO에서 BC, 균일 노이즈 BC, PostBC의 RL 전후 성공률">
  <figcaption><small><strong>그림 2.</strong> RL 전에는 비슷하지만 RL 후에는 다르다. Best-of-N은 롤아웃 2,000개로 가치 함수를 학습하고, 뽑은 행동 N개 중 가장 좋은 것을 실행한다. LIBERO는 과제 16개의 평균이다. 오차 막대는 표준오차다. 논문 Table 1, 2의 데이터.</small></figcaption>
</figure>

**결과.** LIBERO에서 BC와 PostBC는 22.2%와 23.5%에서 출발한다. Best-of-N을 적용하면 36.3%와 63.4%가 된다. 효과는 과제마다 다르며, Square에서는 차이가 작다(54.4% 대 56.8%). 다른 RL 방법인 DSRL과 DPPO에서도 Robomimic의 일부 설정에서 PostBC는 BC의 절반 정도 샘플로 75% 성공률에 도달한다. 데모 10개를 쓴 실제 로봇의 “put corn in pot” 과제에서는 20회 중 성공 횟수가 BC는 3회에서 5회로, PostBC는 7회에서 13회로 늘었다.

**이득의 원인.** 저자들은 Lift 과제에서 데이터를 모으는 정책과 테스트 때 행동하는 정책을 서로 바꿔 보았다. PostBC로 행동하는 것은 중요했다(BC로 모은 데이터에서 82.7%). PostBC로 데이터를 모으는 것만으로는 도움이 되지 않았다(테스트 때 BC를 쓰면 29.4%). 이 실험에서 이득은 탐색 데이터가 좋아져서가 아니라, 가치 함수가 고를 수 있는 행동이 많아져서 생긴다.

**한계.** 커버리지는 일부 문제에서 필요조건이지만, 효율적인 RL을 보장하지는 않는다. 실험한 정책은 저자들이 학습한 디퓨전 정책이며, 대규모로 사전학습된 VLA가 아니다.

## 2. TMRL: 입력 노이즈로 만드는 커버리지 {#tmrl-coverage-from-noisy-inputs}

**출처:** Hong et al., *TMRL: Diffusion Timestep-Modulated Pretraining Enables Exploration for Efficient Policy Finetuning*, 2026. [논문](https://arxiv.org/abs/2605.12236) · [프로젝트](https://weirdlabuw.github.io/tmrl/)

**문제.** 행동마다 독립적인 노이즈를 더하면 움직임이 일관성을 잃을 수 있다. 에피소드 내내 같은 양의 노이즈를 쓰는 것도 맞지 않다. 물체에 다가갈 때는 넓은 탐색이 도움이 되고, 나중에는 정밀함이 필요하다.

**방법.** SFT 중에 정책의 입력 $$c$$, 즉 컨텍스트에 노이즈를 더한다.

$$
\tilde c \sim q_\sigma(\tilde c \mid c), \qquad \min_\theta\; \mathbb{E}\big[\ell(\theta;\, a, \tilde c, \sigma)\big]
$$

정책은 노이즈 크기 $$\sigma$$도 입력으로 받는다. $$\sigma = 0$$이면 보통의 조건부 정책 $$p(a \mid c)$$다. $$\sigma$$가 크면 데이터셋 어디서든 나온 행동의 분포 $$p(a)$$에 가까워진다. 그래서 다른 상황의 온전하고 일관된 행동 시퀀스를 다시 쓸 수 있다. RL 중에는 작은 정책이 스텝마다 $$\sigma$$와 생성 정책의 초기 노이즈를 함께 고른다. $$\pi_0$$에서는 VLM 임베딩에 노이즈를 더한다.

**결과.** 실험은 학습 데이터에 없는 과제에서 한다. 시뮬레이션의 큐브 조작 과제에서 BC와 PostBC는 $$K$$번의 시도 중 한 번도 성공하지 못하지만, TMRL로 사전학습한 정책은 성공한다. 논문은 $$\pi_0$$로 실제 과제 3개에서 약 1시간의 실험으로 RL 후 거의 완벽한 성공률을 얻었다고 보고한다. DSRL은 이 과제들을 학습하지 못했다.

**PostBC와의 관계.** 저자들은 OGBench 과제 2개에서 PostBC가 일반 BC에 DSRL을 쓴 것과 매우 비슷했다고 보고한다. 주로 학습 데이터에 있는 과제를 실험한 PostBC 논문과 모순되지는 않는다. 새 과제에 다른 상황의 행동이 필요할 때는 데모 행동의 커버리지만으로 부족하다는 뜻으로 볼 수 있다.

**한계.** 분포가 넓어지면 위험한 움직임이 나올 수 있다. 저자들은 안전 필터나 월드 모델을 권한다.

## 3. DICE-RL: RL 전에 체크포인트 측정하기 {#dice-rl-measuring-a-checkpoint-before-rl}

**출처:** Sun and Song, *From Prior to Pro: Efficient Skill Mastery via Distribution Contractive RL Finetuning*, 2026. [논문](https://arxiv.org/abs/2603.10263) · [프로젝트](https://zhanyisun.github.io/dice.rl.2026/)

**RL을 보는 관점.** 논문은 RL을 수축(contraction)으로 설명한다. SFT는 넓은 분포를 만들고, RL은 가치가 높은 행동으로 확률을 모은다. 고정된 SFT 정책이 행동을 제안하고, 작은 잔차(residual) 네트워크가 이를 보정한다.

**지표.** 데모의 상태 $$s$$마다 SFT 정책에서 행동을 뽑아 critic $$Q$$로 평가한다. $$Q(s,a) \ge \alpha\, \hat G(s)$$이면 좋은 행동이다. $$\hat G(s)$$는 그 상태부터 데모가 얻은 누적 보상이다.

- **GoodCov:** 뽑은 행동 중 좋은 행동의 비율. 높을수록 좋다.
- **BadEnt:** 나쁜 행동의 엔트로피. 낮을수록 좋다. 비슷한 실패는 작은 수정 하나로 고칠 수 있기 때문이다.

<figure style="margin: 24px 0;" id="figure-3">
  <img src="{{ '/assets/images/research-notes/sftinit-dicerl.webp' | relative_url }}" alt="GoodCov는 중간 에폭에서 가장 높고, BadEnt는 에폭이 늘수록 줄어든다">
  <figcaption><small><strong>그림 3.</strong> Tool Hang 과제의 SFT 체크포인트 5개. 회색으로 칠한 체크포인트가 RL 후 최종 성공률이 가장 높았다. 이는 논문 Figure 4의 곡선에서 읽은 것이다. 세로축은 0에서 시작하지 않는다. 같은 그림에 있는 표의 데이터.</small></figcaption>
</figure>

**결과.**

- **학습 길이:** 중간 체크포인트가 가장 좋다. SFT를 오래 하면 BadEnt는 줄지만 좋은 행동도 사라진다.
- **데모의 질:** Transport 과제에서 숙련도가 섞인 여러 사람의 데이터는 숙련자의 데이터보다 RL 전 성공률이 높다(약 43% 대 30%). RL 후에는 순서가 뒤집힌다(약 80% 대 90%, 논문 Figure 3에서 읽은 값). 섞인 데이터는 GoodCov가 높지만(0.248 대 0.217) BadEnt도 높다(0.279 대 0.244).
- **데모 수:** Transport에서 데모를 50개에서 150개까지 늘리면 RL 결과가 좋아진다.

**한계.** 지표를 구하려면 critic이 필요하므로 비용이 든다. 체크포인트와 과제 몇 개에서 결과와 비교했을 뿐 통계 검정은 없다. 두 지표가 엇갈릴 수도 있는데, 논문은 이를 합치는 규칙을 주지 않는다.

## 4. 언어 모델: 가장 높은 SFT 점수가 오해를 부를 수 있다 {#language-models-the-best-sft-score-can-mislead}

**출처:** Kang et al., *Quagmires in SFT-RL Post-Training: When High SFT Scores Mislead and What to Use Instead*, 2025 (ICLR 2026). [논문](https://arxiv.org/abs/2510.01624) · [OpenReview](https://openreview.net/forum?id=uLM3BfKo19)

**출처:** Aphale and Liu, *SFT Overtraining Predicts Rank Inversion via Entropy Collapse Under RLVR*, 2026 (ICML 2026 워크숍). [논문](https://arxiv.org/abs/2606.18487) · [코드](https://github.com/siddharthaphale/entropy-collapse-rlvr)

**pass@k**는 답을 $$k$$개 뽑았을 때 하나 이상 맞을 확률이다. pass@1은 보통의 성공률이다.

<figure style="margin: 24px 0;" id="figure-4">
  <img src="{{ '/assets/images/research-notes/sftinit-llm.webp' | relative_url }}" alt="SFT를 늘리면 두 모델 모두 pass@1이 오르지만 RL 후 결과는 Qwen에서 떨어지고 DeepSeek에서는 거의 같다. 예측 지표 3개의 순위 상관">
  <figcaption><small><strong>그림 4.</strong> (a, b) SFT를 늘리면 두 모델 모두 RL 전 pass@1이 오른다. RL 후 결과는 Qwen 3B에서는 떨어지고 DeepSeek 6.7B에서는 거의 변하지 않는다. 시드 3개의 평균이며 (b)의 축은 0.4에서 시작한다. Aphale and Liu의 Table 1 데이터. (c) 각 예측 지표와 RL 후 결과의 스피어만 상관. Kang et al.의 Table 1 데이터.</small></figcaption>
</figure>

**예측 지표.** Kang et al.은 데이터 크기와 에폭이 다른 SFT 모델들을 비교한다. RL 후의 순서는 pass@1보다 pass@64와 검증 데이터의 손실이 더 잘 예측한다(0.90~0.95 대 0.75와 0.78). pass@1도 여전히 양의 상관을 보인다. 쓸모없는 기준이 아니라 불완전한 기준이다. 둘째 연구는 이 결과에 한계를 보여 준다. Qwen 체크포인트들은 RL 전 pass@64가 거의 같았지만(0.897~0.932) RL 후 결과는 크게 달랐다. $$k$$가 아주 크면 풀이가 존재하는지를 측정할 뿐, 얼마나 자주 나오는지는 알 수 없다.

**메커니즘.** critic이 없는 RL 알고리즘인 GRPO는 같은 질문에 대한 답 $$g$$개를 서로 비교한다. 이진 보상에서 성공 확률이 $$p$$이면, 그룹 안 advantage의 기대 분산은 다음과 같다.

$$
\mathbb{E}[\sigma^2] = p(1-p)\,\frac{g-1}{g}
$$

그룹의 답이 모두 틀리거나 모두 맞으면 학습 신호가 없다. $$g = 8$$일 때 $$p$$가 0.083보다 작으면 절반 이상의 그룹이 이런 상태다. Qwen에서는 SFT를 오래 하면 답의 엔트로피가 줄고, RL 초반에 $$p$$가 이 값 아래로 떨어진다. DeepSeek은 이 값보다 훨씬 높은 곳에서 출발하며, 순위 역전이 일어나지 않는다.

**중요한 부정적 결과.** 나중에 엔트로피를 높이는 것은 도움이 되지 않았다. label smoothing을 쓴 SFT는 pass@1을 0.600까지 올렸지만 RL 후 결과는 가장 나빴다(0.214, 시드 1개). 따라서 높은 엔트로피 자체가 목표는 아니다.

## RL이 다양성에 미치는 영향 {#what-rl-does-to-diversity}

**출처:** Li et al., *Many Ways to Succeed: Diversity-Driven RL Fine-Tuning for VLA Generalization*, 2026. [논문](https://arxiv.org/abs/2610.09943)

RL 중의 $$\pi_0$$와 $$\pi_{0.5}$$를 측정한 연구다. SFT 초기 정책을 비교하지는 않지만, 관련된 관찰이 두 가지 있다.

- 전체 롤아웃에서는 RL이 진행될수록 궤적이 서로 비슷해진다. **성공한** 롤아웃만 보면 오히려 더 달라진다. 따라서 성공한 경우의 다양성은 따로 측정해야 한다.
- 한 번만 시도하면 SFT 정책의 성공률은 RL 정책보다 훨씬 낮다. 여러 번 시도하면 차이가 줄어든다. 많은 풀이가 SFT 정책 안에 이미 있지만 드물게 나온다.

저자들은 다양한 성공에 보상을 더한다. 조건이 바뀐 환경의 평균 성공률이 $$\pi_0$$에서는 48.1%에서 53.4%로, $$\pi_{0.5}$$에서는 71.1%에서 73.1%로 오른다.

## 성공률과 다양성 {#success-rate-and-diversity}

이 연구들은 둘 중 하나만 고르라는 결론을 뒷받침하지 않는다.

| 주장 | 근거 | 강도 |
| --- | --- | --- |
| RL 전 성공률이 같아도 RL 후 결과는 다를 수 있다 | PostBC | 통제된 비교, 여러 시드, RL 방법 3개 |
| RL 전 성공률이 더 높아도 결과는 더 나쁠 수 있다 | DICE-RL (Transport), 언어 모델 연구 2편 | 여러 설정에서 나타나지만 항상은 아님 |
| SFT를 너무 오래 하면 RL에 해롭다 | DICE-RL (과제 1개), 언어 모델 연구 2편 | 방향은 일관됨. DeepSeek은 예외 |
| 균일한 노이즈는 더 약한 해결책이다 | PostBC, label smoothing 실험 | 중간. 일부 과제에서는 균일한 노이즈도 BC보다 나았음 |
| 실패가 다양하면 RL에 해롭다 | DICE-RL | 적은 사례의 상관관계 |

내 해석으로는, 유용한 것은 전체 엔트로피가 아니라 **좋은 행동들 사이의 다양성**이다. pass@k는 그 일부를 나타낸다. 같은 실패를 반복하는 정책은 시도를 늘려도 나아지지 않기 때문이다. 다만 성공들이 서로 얼마나 다른지는 보여 주지 않는다.

## 실용적인 권장 사항 {#practical-recommendations}

위 결과에서 이끌어 낸 것이며, VLA에서 직접 확인하지는 않았다.

1. **SFT 체크포인트를 여러 개 저장한다.** 마지막 것이나 성공률이 가장 높은 것만 남기지 않는다.
2. **같은 초기 상태에서 체크포인트마다 $$n$$번 실행한다.** 행동 샘플링을 켜고 pass@k를 계산한다. $$n$$번 중 $$c$$번 성공하면 다음과 같다.
   
   $$
   \text{pass@}k = 1 - \binom{n-c}{k}\Big/\binom{n}{k}
   $$
3. **pass@k 곡선 전체를 비교한다.** 성공률이 0이 아닌 체크포인트들에서 예를 들어 $$k = 1, 4, 8$$을 본다. 큰 $$k$$ 하나만 보면 차이가 가려질 수 있다. 검증 데이터의 행동 손실은 비용이 적은 보조 지표로 쓴다.
4. **실패를 살펴본다.** 서로 관련 없는 많은 실패보다 반복되는 몇 가지 실패가 RL로 고치기 쉽다.
5. **결정론적 정책은 따로 다룬다.** OpenVLA-OFT처럼 L1 회귀를 쓰는 정책은 관측마다 행동 하나만 출력한다. 같은 상태에서 반복해도 환경 때문에만 결과가 달라지므로, RL을 하려면 변화를 만드는 장치를 추가해야 한다.

시뮬레이션에서는 비용이 적다. 실제 로봇에서는 체크포인트 5개 × 초기 상태 10개 × 시행 8번만 해도 에피소드 400개이며, 일부 RL 방법의 온라인 데이터보다 많다. 실제 로봇에서 쓸 더 저렴한 예측 지표는 아직 없다.

## VLA에서 아직 하지 않은 실험 {#an-open-experiment-for-vla-policies}

대규모로 사전학습된 VLA에서 RL 전 성공률을 같게 맞추고 다양성만 바꾼 연구는 찾지 못했다. 모든 문헌을 조사한 것은 아니다. 직접 검증하는 실험은 다음과 같이 할 수 있다.

| 요소 | 제안 |
| --- | --- |
| 기반 모델 | $$\pi_{0.5}$$. 성공 신호가 있는 시뮬레이터 하나, 예를 들어 LIBERO |
| 초기 정책 | 에폭, 데모 수, 데모를 만든 사람을 바꾼 SFT와, PostBC 또는 입력 노이즈를 쓴 SFT |
| 짝짓기 | RL 전 성공률은 같고 pass@k는 다른 쌍 |
| RL 방법 | VLA를 업데이트하는 방법($$\pi_{\text{RL}}$$ 또는 EXPO-FT)과 고정하는 방법(DSRL 또는 RL Token) |
| 결과 지표 | 정해진 양의 RL 후 성공률, 기준에 도달하는 데 필요한 샘플 수, 조건이 바뀐 환경의 성공률 |
| 검증할 예측 | VLA를 고정할 때 다양성이 더 중요하다. RL이 VLA의 제안 안이나 근처에서만 고를 수 있기 때문이다 |

마지막 행은 내 가설이다. 가장 큰 위험은 교란(confounding)이다. 에폭과 데이터셋을 바꾸면 정책의 여러 성질이 함께 바뀐다. PostBC는 성공률을 거의 바꾸지 않고 분포의 폭을 바꾸므로 이 실험에 유용하다.

## 참고 자료와 재현성 {#references-and-reproducibility}

- PostBC, TMRL, DICE-RL, Quagmires, SFT Overtraining, DRIVE는 arXiv 전문에서 방법과 주요 결과를 읽었다.
- 그림 2~4는 논문의 표를 다시 그린 것이다. 읽은 값이라고 표시한 숫자는 그래프에서 읽은 근삿값이다. 코드는 실행하지 않았다.
- 관련 연구(초록만 읽음): [PEAR](https://arxiv.org/abs/2602.01058)는 RL에 대비해 언어 모델의 SFT 손실에 가중치를 다시 준다. 이 연구도 더 강한 SFT 체크포인트가 결국 더 약해질 수 있다고 보고한다.
- 언급한 RL 방법: [$$\pi_{\text{RL}}$$](https://arxiv.org/abs/2510.25889), [EXPO-FT](https://arxiv.org/abs/2605.25477), [RL Token](https://arxiv.org/abs/2604.23073), [DSRL](https://arxiv.org/abs/2506.15799).
- 2026년 마지막 몇 주의 연구는 빠졌을 수 있다.
- 그래프 스타일과 색상: [figures4papers](https://github.com/ChenLiu-1996/figures4papers) (CC BY-NC 4.0). 그림 코드는 새로 작성했다.
