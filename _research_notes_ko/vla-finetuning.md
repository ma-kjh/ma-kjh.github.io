---
layout: research-notes
title: "VLA 정책의 파인튜닝: SFT에서 RL까지"
subtitle: "논문 5편의 목적 함수, 학습하는 파라미터, 로봇 데이터, 결과"
note_authors:
  - name: "Jeonghyeon Kim"
    url: "https://ma-kjh.github.io/"
date: 2026-12-27
kind: "연구 노트"
topic: "VLA"
math: true
summary: "VLA 정책을 downstream 과제에 맞추는 논문 5편 정리: OpenVLA-OFT, πRL, RECAP, RL Token, EXPO-FT."
tags: ["VLA", "Fine-tuning", "SFT", "Reinforcement Learning", "Survey"]
lang: ko
translation_of: /notes/vla-finetuning/
permalink: /notes/ko/vla-finetuning/
---

VLA(vision-language-action) 정책은 카메라 이미지, 로봇 상태, 언어 지시문을 입력으로 받아 로봇 행동의 시퀀스를 출력한다. 이 시퀀스를 action chunk라고 한다.

$$
a_{t:t+H-1} \sim \pi_\theta(\,\cdot \mid o_t, \ell\,)
$$

- $$o_t$$: 관측. 카메라 이미지와 로봇 상태
- $$\ell$$: 언어 지시문(instruction)
- $$H$$: 한 번에 예측하는 행동의 수
- $$\theta$$: 정책 파라미터. 많은 과제와 대개 여러 로봇의 데이터로 사전학습되어 있다

**파인튜닝**은 $$\theta$$ 또는 정책에 붙인 작은 네트워크를 downstream 과제에 맞추는 것이다. 크게 두 갈래가 있다.

- **SFT(supervised fine-tuning)**: 예측한 행동과 데모 행동의 차이를 최소화한다. 데모가 필요하지만, 학습 중에 보상도 로봇 상호작용도 필요 없다.
- **RL(reinforcement learning)**: 기대 누적 보상 $$\mathbb{E}_{\pi}\big[\sum_t \gamma^t r_t\big]$$을 최대화한다. 롤아웃(rollout, 정책을 실제로 실행한 기록)과 보상이 필요하다. 이 논문들의 보상은 성공과 실패만 나타내며, 스텝당 비용이 더해지는 경우도 있다.

보통은 둘을 차례로 쓴다. 아래 5편 중 4편은 먼저 SFT로 파인튜닝한 정책에 RL을 적용한다.

<figure style="margin: 24px 0;" id="figure-1">
  <img src="{{ '/assets/images/research-notes/vlaft-pipeline.webp' | relative_url }}" alt="사전학습, 데모를 쓰는 SFT, 롤아웃을 쓰는 RL의 순서와 논문별 데이터 출처">
  <figcaption><small><strong>그림 1.</strong> 일반적인 적응 순서와 논문별 과제 데이터의 출처.</small></figcaption>
</figure>

## 논문 5편 {#the-five-papers}

| 논문 | 갈래 | 고른 이유 |
| --- | --- | --- |
| OpenVLA-OFT (2025년 2월) | SFT | 마일스톤. 이후 논문들이 베이스라인이나 출발점으로 쓰는 SFT 방법을 정립했다 |
| $$\pi_{\text{RL}}$$ (2025년 10월) | 시뮬레이션 온라인 RL | 마일스톤. flow matching VLA에 정책 경사(policy gradient) RL을 쓸 수 있게 했다 |
| RECAP / $$\pi^*_{0.6}$$ (2025년 11월) | 실제 로봇, 반복적 오프라인 RL | 마일스톤. 긴 실제 과제에서 VLA 전체를 RL로 학습한다 |
| RL Token (2026년 4월) | 실제 로봇 온라인 RL | 최근 활발한 주제. VLA는 고정하고 작은 actor와 critic만 학습한다 |
| EXPO-FT (2026년 5월) | 실제 로봇 온라인 RL | 논문의 과제 8개 모두에서 30/30 성공. 로봇 데이터는 평균 19.1분 |

인용 수 순위가 아니라 내 판단으로 골랐다. 다른 연구의 토대가 된 메커니즘을 제안했거나, 최근 가장 좋은 결과를 보고한 논문을 찾았다. 다섯 자리 중 넷이 RL인 것은 내가 찾은 최근 방법의 대부분이 RL이기 때문이다. **전체를 통틀어 SOTA인 논문은 없다.** 다섯 편은 로봇, 과제, 기반 모델, 지표가 서로 다르다. 순위가 얼마나 달라질 수 있는지는 [후속 논문의 비교](#later-papers)에서 다룬다.

다섯 편 모두 arXiv에 있으며, arXiv 버전을 읽었다.

### 방법별로 학습하는 부분 {#what-each-method-trains}

<figure style="margin: 24px 0;" id="figure-2">
  <img src="{{ '/assets/images/research-notes/vlaft-trained.webp' | relative_url }}" alt="논문별로 VLM 백본, 행동 모듈, 추가 네트워크를 학습하는지 고정하는지">
  <figcaption><small><strong>그림 2.</strong> 방법별로 업데이트하는 파라미터. RL Token은 VLA를 먼저 SFT할 수 있으며, RL 중에는 고정한다. EXPO-FT에서 VLM의 이미지 인코더는 고정된다.</small></figcaption>
</figure>

여기서 VLA는 두 부분으로 나눈다. **VLM 백본**은 이미지와 텍스트를 인코딩하는 vision-language model이다. **행동 모듈(action module)**은 그 특징을 행동으로 바꾼다. $$\pi_0$$, $$\pi_{0.5}$$, $$\pi_{0.6}$$에서는 flow matching action expert가 이 역할을 하며, 노이즈에서 시작해 여러 디노이징 스텝을 거쳐 행동을 만든다.

## 1. OpenVLA-OFT: SFT 방법의 정립 {#openvla-oft-the-sft-recipe}

**출처:** Kim et al., *Fine-Tuning Vision-Language-Action Models: Optimizing Speed and Success*, 2025 (RSS 2025). [논문](https://arxiv.org/abs/2502.19645) · [코드](https://github.com/moojink/openvla-oft) · [프로젝트](https://openvla-oft.github.io/)

**문제.** OpenVLA는 행동 차원마다 이산 토큰을 하나씩 차례로 출력한다. $$D$$차원 행동 $$K$$개를 예측하려면 디코더를 $$KD$$번 순차 실행해야 한다. 그래서 느리고, action chunk를 쓰기 어렵다.

**방법.** 사전학습 모델은 그대로 두고 세 가지를 바꾼다.

1. **병렬 디코딩과 action chunk.** 디코더에 빈 행동 임베딩을 넣고 양방향 어텐션을 쓴다. 한 번의 실행으로 $$KD$$개 값을 모두 예측한다.
2. **연속 행동.** 256구간 행동 토큰 대신 MLP 헤드를 쓴다.
3. **L1 회귀** 손실을 쓴다.

$$
\mathcal{L}_{\text{SFT}}(\theta) = \mathbb{E}_{(o_t,\ell,a)\sim\mathcal{D}}\left[\frac{1}{KD}\,\big\lVert \hat a_\theta(o_t,\ell) - a_{t:t+K-1} \big\rVert_1\right]
$$

백본은 LoRA로 학습한다. LoRA는 가중치의 저랭크(low-rank) 변화량만 학습하는 방법이다. LIBERO에서는 $$K=8$$이다.

<figure style="margin: 24px 0;" id="figure-3">
  <img src="{{ '/assets/images/research-notes/vlaft-oft.webp' | relative_url }}" alt="OFT 구성 요소를 추가할 때의 LIBERO 성공률과 LIBERO-Long의 처리량 대비 성공률">
  <figcaption><small><strong>그림 3.</strong> OpenVLA-OFT. 스위트당 500회 시행. PD는 병렬 디코딩이다. (a) 구성 요소를 하나씩 추가한 결과. 축은 40%에서 시작한다. 마지막 단계는 손목 카메라와 로봇 상태도 추가한다. (b) 성공률과 처리량. 빨간 선의 숫자는 테스트 시 디노이징 스텝 수다. 논문 Table I, II의 데이터.</small></figcaption>
</figure>

**결과.** LIBERO 평균 성공률이 같은 입력에서 76.5%에서 95.3%로, 손목 카메라와 로봇 상태를 더하면 97.1%로 오른다. 처리량은 초당 행동 4.2개에서 109.7개로 늘어난다. 디퓨전 헤드도 성공률은 비슷하지만(95.4%), 디노이징 스텝이 많으면 느리다.

**한계.** L1 회귀는 행동의 중앙값 쪽으로 수렴한다. 그래서 저자들은 데모에 서로 다른 풀이가 섞여 있으면 어려울 것으로 본다. 양팔 로봇에서는 FiLM(언어 임베딩으로 이미지 특징을 조절하는 층)을 추가하지 않으면 정책이 지시문을 따르지 않았다. 더 일반적으로, SFT에는 데모의 어떤 행동이 느리거나 나빴는지 알려 주는 신호가 없다.

**현재 상황.** LIBERO는 거의 포화 상태다. 2026년의 한 SFT 방법은 98.4%를 보고한다([NF-VLA](https://arxiv.org/abs/2611.20314), 전문을 읽지 않음). 최근 SFT 연구는 다른 문제를 다룬다. 사전학습된 능력을 잃지 않으면서 새 과제를 배우는 것이다. [RETAIN](https://arxiv.org/abs/2512.08333)(초록만 읽음)은 사전학습 모델과 파인튜닝 모델의 가중치를 보간한다. [ConSFT](https://arxiv.org/abs/2605.08879)(초록만 읽음)는 확신도가 낮은 샘플의 그래디언트를 줄인다.

## 2. πRL: flow matching VLA를 위한 정책 경사 RL {#pirl}

**출처:** Chen et al., *π<sub>RL</sub>: Online RL Fine-tuning for Flow-based Vision-Language-Action Models*, 2025. [논문](https://arxiv.org/abs/2510.25889) · [코드 (RLinf)](https://github.com/RLinf/RLinf)

**문제.** PPO 같은 정책 경사 방법에는 로그 우도 $$\log \pi_\theta(a \mid o)$$가 필요하다. flow matching 정책은 노이즈 $$A^0 \sim \mathcal{N}(0, I)$$에서 시작해, 학습된 속도장 $$v_\theta$$를 크기 $$\delta$$의 스텝으로 적분한다.

$$
A^{\tau+\delta} = A^{\tau} + v_\theta(A^{\tau}, o)\,\delta
$$

스텝 수가 적으면 정확한 우도를 구하기 어렵다. 또 이 업데이트는 결정론적이어서 탐색이 일어나지 않는다.

**방법.** $$\pi_{\text{RL}}$$은 각 디노이징 스텝을 우도를 아는 가우시안 분포로 만든다.

$$
p(A^{\tau+\delta} \mid A^{\tau}) = \mathcal{N}(\mu_\tau, \Sigma_\tau)
$$

- **Flow-Noise:** $$\mu_\tau$$는 위의 업데이트와 같다. 작은 네트워크가 $$\Sigma_\tau$$를 학습하며, 학습이 끝나면 버린다.
- **Flow-SDE:** 상미분방정식을 주변 분포(marginal distribution)가 같은 확률미분방정식으로 바꾼다. $$\mu_\tau$$에 보정 항이 더해지고, 노이즈 크기는 고정된다.

그다음 PPO가 새 우도와 이전 우도의 비율 $$\rho$$와 advantage 추정값 $$\hat A$$로 action expert를 업데이트한다.

$$
\mathcal{J}(\theta) = \mathbb{E}\Big[\min\big(\rho\,\hat A,\; \mathrm{clip}(\rho, 1-\epsilon, 1+\epsilon)\,\hat A\big)\Big]
$$

VLM은 고정한다. LIBERO 학습에는 병렬 환경 64개와 성공 여부만 나타내는 이진 보상을 쓰며, H100 GPU 8개를 사용한다.

<figure style="margin: 24px 0;" id="figure-4">
  <img src="{{ '/assets/images/research-notes/vlaft-pirl.webp' | relative_url }}" alt="LIBERO 스위트와 ManiSkill의 학습 조건, 변화된 테스트 조건에서 SFT와 RL의 성공률">
  <figcaption><small><strong>그림 4.</strong> Flow-Noise로 RL을 하기 전과 후의 π<sub>0.5</sub>. (a) LIBERO, 스위트당 초기 상태 500개. (b) ManiSkill의 학습 조건과, 시각·실행·의미 조건이 바뀐 경우. 논문 Table 3, 4의 데이터.</small></figcaption>
</figure>

**결과.** 데모 40개로 SFT한 $$\pi_{0.5}$$는 LIBERO에서 77.1%다. RL을 하면 98.3%가 되어, 전체 데이터로 SFT한 결과(96.9%)보다 높다. PPO는 critic이 없는 방법인 GRPO보다도 낫다(둘 다 Flow-SDE에서 97.9% 대 91.5%).

**한계.** 시뮬레이터가 필요하다. on-policy RL은 롤아웃을 현재 업데이트에만 쓰기 때문이다. 시각 조건과 실행 조건이 바뀌어도 향상이 유지되지만, 학습하지 않은 MetaWorld 과제에서는 뚜렷한 향상이 없었다. sim-to-real 실험에서 SFT 정책은 실패했고 RL 정책은 40% 성공했다.

**표를 읽을 때.** 이 논문은 OpenVLA-OFT의 LIBERO 성공률을 91.0%로 적었지만, 원 논문의 값은 97.1%다. 논문 사이에 옮겨 적은 베이스라인 숫자는 설정이 다를 수 있다.

## 3. RECAP: 실제 로봇에서 VLA 전체를 RL로 학습 {#recap-rl-of-the-whole-vla-on-real-robots}

**출처:** Physical Intelligence, *π<sup>*</sup><sub>0.6</sub>: a VLA That Learns From Experience*, 2025. [논문](https://arxiv.org/abs/2511.14759)

RECAP은 학습 방법의 이름이고, $$\pi^*_{0.6}$$은 그 결과로 얻은 모델이다.

**문제.** 실제 로봇은 롤아웃을 모으는 속도가 느려 PPO 같은 on-policy 방법을 쓰기 어렵다. 데이터도 섞여 있다. 데모, 이전 정책의 자율 시도, 사람의 교정(correction)이 함께 있다.

**방법.** RECAP은 RL을 입력이 하나 늘어난 지도 학습으로 바꾼다. 세 단계를 반복한다.

1. **수집.** 정책을 실행하고 에피소드마다 성공 또는 실패를 표시한다. 작업자가 개입할 수도 있다.
2. **가치 함수 학습.** 보상은 스텝마다 $$-1$$, 성공으로 끝나면 $$0$$, 실패로 끝나면 큰 벌점 $$-C_{\text{fail}}$$이다. 따라서 가치 $$V(o_t,\ell)$$은 남은 스텝 수 기댓값에 음수를 붙인 값이고, 실패하면 낮다. 파라미터 670M개의 별도 VLM이 이 값을 201개 구간의 분포로 예측한다.
3. **advantage 표시로 정책 학습.** advantage는 다음 $$N=50$$스텝이 예상보다 얼마나 좋았는지를 나타낸다.

$$
A_t = \sum_{t'=t}^{t+N-1} r_{t'} + V(o_{t+N},\ell) - V(o_t,\ell), \qquad I_t = \mathbb{1}[A_t > \epsilon_\ell]
$$

$$I_t$$는 “Advantage: positive” 또는 “Advantage: negative”라는 텍스트로 정책에 입력된다. 학습은 이 텍스트를 조건으로 **모든** 데이터를 모방하는 것이다.

$$
\min_\theta\; \mathbb{E}\big[-\log \pi_\theta(a_t \mid o_t, \ell) - \alpha \log \pi_\theta(a_t \mid I_t, o_t, \ell)\big]
$$

테스트할 때는 “positive”를 입력한다. 사람의 교정은 항상 positive로 표시한다. 우도 비율이 필요 없으므로 flow matching 정책에도 쓸 수 있다. 정확한 로그 우도 대신 flow matching 손실을 쓴다.

**결과.** 과제는 빨래 개기, 에스프레소 만들기, 상자 조립이다. 논문은 최종 모델을, 오프라인 RL 사전학습과 SFT까지만 한 같은 모델과 비교한다.

| 지표 | 보고된 변화 |
| --- | --- |
| 처리량(시간당 성공 횟수), 다양한 빨래와 에스프레소 | 2배 이상 |
| 실패율, 다양한 빨래와 에스프레소 | 약 절반 |
| 최종 성공률 | 다양한 빨래를 제외한 모든 과제에서 90% 이상 |
| 엄격한 기준의 티셔츠 개기, 궤적 600개씩 2회 반복 | 97% 성공 |

티셔츠·반바지 과제에서 같은 데이터를 썼을 때, RECAP의 처리량은 advantage-weighted regression과 PPO보다 높았다. 정확한 막대 값은 논문 그림에만 있어서 적지 않았다.

**한계.** 사람이 결과를 표시하고, 개입하고, 장면을 원래대로 되돌린다. 데이터도 많이 필요하다. 상자 조립은 반복마다 자율 에피소드 600개와 교정 에피소드 360개를 썼다. 수집과 오프라인 업데이트를 번갈아 하므로 완전한 온라인 학습은 아니다.

## 4. RL Token: 고정된 VLA 위의 작은 actor {#rl-token-a-small-actor-on-a-frozen-vla}

**출처:** Xu et al., *RL Token: Bootstrapping Online RL with Vision-Language-Action Models*, 2026. [논문](https://arxiv.org/abs/2604.23073) · [프로젝트](https://pi.website/research/rlt) · [제3자 구현 (RLinf)](https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/rlt.html)

**문제.** 로봇 에피소드 몇 개마다 수십억 개의 파라미터를 업데이트하면 느리다. 작은 네트워크는 빨리 배우지만, 보통 VLA의 지식을 쓰지 못한다.

**방법.** 두 단계로 이루어진다.

*1단계: VLA 특징 압축.* 인코더가 VLA 마지막 층의 임베딩 $$z_{1:M}$$을 벡터 하나 $$z_{\text{rl}}$$로 만든다. 이것이 RL token이다. 디코더는 이 토큰에서 원래 임베딩을 복원해야 하므로, 토큰에 임베딩의 정보가 남는다. 그 뒤 VLA를 고정한다.

*2단계: 온라인 RL.* 상태는 $$x = (z_{\text{rl}}, s^p)$$이며 $$s^p$$는 로봇 상태다. 작은 actor는 $$x$$와 VLA가 제안한 chunk $$\tilde a$$를 받아 실행할 chunk $$a$$를 출력한다. critic $$Q_\psi$$는 chunk 단위의 temporal-difference 학습으로 학습한다. actor는 다음을 최소화한다.

$$
\mathcal{L}_\pi(\theta) = \mathbb{E}\big[-Q_\psi(x, a) + \beta\,\lVert a - \tilde a \rVert_2^2\big]
$$

첫째 항은 행동을 개선하고, 둘째 항은 행동을 VLA의 제안 근처에 묶어 둔다. RL은 **결정적 구간(critical phase)**에만 적용한다. 정밀도가 가장 많이 필요한 5~20초다. 나머지는 VLA가 실행한다.

**결과.** 기반 모델은 $$\pi_{0.6}$$이고, 과제마다 로봇 데이터 15분~5시간을 쓴다. 나사 체결에서 결정적 구간의 성공률이 20%에서 65%로 오른다. 이더넷 케이블 삽입에서 에피소드 길이의 중앙값은 228스텝에서 66스텝으로 줄어든다. 사람의 원격 조종은 146스텝이다. 결정적 구간의 실행은 최대 3배 빨라진다.

**한계.** 학습 중에 사람이 성공 여부를 표시하고, 개입하고, RL 정책으로 언제 전환할지 정한다. 배포할 때 제어기가 두 개다.

**재현성.** [ARISE](https://arxiv.org/abs/2612.05720)(초록만 읽음)는 자체 실험에서 RLinf 구현이 전혀 학습되지 않는 경우가 있다고 보고하고, critic의 layer normalization 같은 수정을 제안한다. 이는 제3자 코드에 관한 것이며, 저자들의 시스템에 관한 것이 아니다.

## 5. EXPO-FT: 몇십 분 안에 VLA를 온라인으로 업데이트 {#expo-ft-updating-the-vla-online-in-minutes}

**출처:** Dong et al., *EXPO-FT: Sample-Efficient Reinforcement Learning Finetuning for Vision-Language-Action Models*, 2026. [논문](https://arxiv.org/abs/2605.25477) · [코드](https://github.com/pd-perry/expo-ft) · [프로젝트](https://pd-perry.github.io/expo-ft/)

**문제.** critic의 그래디언트를 flow matching 정책의 모든 디노이징 스텝으로 역전파하면 비용이 크고 불안정할 수 있다. VLA를 고정하면 이 문제는 없지만 VLA 자체는 나아지지 않는다.

**방법.** EXPO-FT는 개선과 모방을 분리한다.

- **VLA**($$\pi_{0.5}$$)는 원래의 지도 학습 손실을 그대로 쓴다. 리플레이 버퍼로 학습하며, 버퍼의 행동은 시간이 갈수록 좋아진다.
- 작은 **edit policy**는 VLA chunk $$a$$에 더할 보정값 $$\hat a \in [-\beta, \beta]$$를 출력하고 critic을 최대화한다. $$\alpha$$는 보정의 다양성을 유지하는 엔트로피 항의 가중치다.

$$
\mathcal{L}(\pi_{\text{edit}}) = -\,\mathbb{E}\big[Q_\phi(s, a + \hat a) - \alpha \log \pi_{\text{edit}}(\hat a \mid s, a)\big]
$$

- **가치에 따른 선택.** VLA가 chunk 8개를 제안하고, edit policy가 각각을 수정한다. 로봇은 이 16개 후보 중 $$Q_\phi$$가 가장 높은 것을 실행한다.

RL 전에 데모 10~40개로 SFT를 해서 성공률을 약 40% 이상으로 만든다. RL 중에는 사람이 로봇을 교정할 수 있고, 교정한 행동은 리플레이 버퍼에 들어간다.

<figure style="margin: 24px 0;" id="figure-5">
  <img src="{{ '/assets/images/research-notes/vlaft-expo.webp' | relative_url }}" alt="실제 과제 8개에서 SFT, HG-DAgger, EXPO-FT의 30회 중 성공 횟수와 과제별 온라인 데이터 시간">
  <figcaption><small><strong>그림 5.</strong> 실제 과제 8개에서의 EXPO-FT. (a) 30회 중 성공 횟수. 축은 10에서 시작한다. HG-DAgger는 롤아웃 중에 모은 사람의 교정으로 SFT하는 방법이다. (b) 과제별 온라인 로봇 데이터. 논문 Table 2의 데이터.</small></figcaption>
</figure>

**결과.** EXPO-FT는 과제 8개 모두에서 30회 중 30회 성공한다. 평균은 SFT가 20.5회, HG-DAgger가 22.1회다. 온라인 로봇 데이터는 평균 19.1분이다. 여기에 데모는 포함되지 않으며, 실험 전체에 걸린 시간도 아니다.

30회 중 30회 성공이면 실제 성공률의 95% 신뢰구간은 88%~100%다(내 계산, exact binomial). 강한 결과지만, 실패율이 0에 가깝다는 증거는 아니다.

**한계.** 일부 과제에서 사람이 장면을 되돌리고, 과제마다 성공 판별기가 필요하며, 학습에 H200 GPU 2개를 썼다. 논문은 DSRL, HIL-SERL과 비교했지만 RL Token, RECAP과는 비교하지 않았다.

**후속 연구.** [Jia et al., 2026](https://arxiv.org/abs/2611.37735)은 EXPO-FT에서 action expert의 18개 층 중 하나만 업데이트한다. 실제 과제 3개에서 전체 업데이트와 같은 결과(각각 30/30)를, LIBERO 과제 5개에서 비슷한 결과를 얻었다. VLA의 대부분은 학습할 필요가 없을 수도 있다.

## 후속 논문의 비교 {#later-papers}

RL Token과 EXPO-FT는 서로를 비교하지 않는다. 2026년 11월의 논문 두 편이 둘을 모두 실험했는데, **순위가 정반대다.**

<figure style="margin: 24px 0;" id="figure-6">
  <img src="{{ '/assets/images/research-notes/vlaft-rankings.webp' | relative_url }}" alt="후속 논문 두 편에서 같은 방법들의 성공률. 첫 논문은 EXPO-FT, 둘째 논문은 RL Token이 가장 높다">
  <figcaption><small><strong>그림 6.</strong> 후속 논문 두 편에서 같은 방법들의 결과. 기반 모델은 모두 π<sub>0.5</sub>다. Peg 1과 Peg 2는 각각 한 팔과 두 팔을 쓰는 페그 삽입이다. DSRL은 고정된 VLA에 넣을 노이즈를 고르는 작은 정책을 학습한다. 각 논문 Table 1의 데이터. 과제가 다르므로 같은 패널 안의 행끼리만 비교해야 한다.</small></figcaption>
</figure>

| | [Jia et al., 2026](https://arxiv.org/abs/2611.37735) | [Jiang et al., 2026 (REPAIR)](https://arxiv.org/abs/2611.02777) |
| --- | --- | --- |
| 과제 | 정밀 과제 3개 | 짧은 과제 2개, 긴 과제 4개 |
| EXPO-FT | 3개 모두 100% | 짧은 과제 80%, 93%. 긴 과제 33%, 0%, 0%, 0% |
| RL Token | 평균 82% | 6개 모두 100% |
| 온라인 데이터 | 과제당 최대 약 30분 (논문 Figure 8에서 읽음) | 과제당 궤적 50개 |
| 방법과의 관계 | 저자 3명이 EXPO-FT와 겹침 | RL Token으로 자체 교사 정책을 학습 |

차이의 일부는 다음 세 가지로 설명될 수 있다. 내 추론이며, 두 논문 모두 이를 검증하지는 않았다.

- **과제 길이.** 보상이 끝에만 있으면, 긴 과제에서는 앞쪽 행동의 기여를 판단하기 어렵다. RL Token은 결정적 구간만 학습하므로 길이가 짧다. 구간 표시라는 추가 정보도 받는다.
- **데이터 양.** 긴 과제에서 EXPO-FT에는 궤적 50개가 부족할 수 있다.
- **구현.** 연구진은 보통 자기 방법을 가장 잘 조정한다. 두 논문 모두 두 방법에서 완전히 독립적이지는 않다.

REPAIR는 성공률만으로는 부족하다는 것도 보여 준다. RL Token은 모든 과제에서 성공하지만 움직임이 떨린다. REPAIR는 작은 정책들을 하나의 VLA로 다시 증류(distillation)한다. 과제 6개에서 100% 성공을 유지하면서 평균 저크(jerk)를 29.8~67.5% 줄인다.

## 비교 {#comparison}

| | OpenVLA-OFT | $$\pi_{\text{RL}}$$ | RECAP | RL Token | EXPO-FT |
| --- | --- | --- | --- | --- | --- |
| 학습 신호 | 전문가 행동 | 보상, on-policy | 보상, 오프라인 | 보상, off-policy | 보상, off-policy |
| 정책이 나아지는 방식 | 데이터를 넘어서도록 설계되지 않음 | 디노이징 스텝에 PPO | advantage를 조건으로 입력 | 작은 actor에 critic 그래디언트 | 보정과 $$Q$$에 따른 선택 |
| 과제 데이터 | LIBERO 스위트당 데모 500개 | 데모 40개와 시뮬레이션 ($$\pi_{0.5}$$, LIBERO) | 데모와 반복마다 실제 에피소드 수백 개 | 데모 1~10시간, 온라인 15분~5시간 | 데모 10~40개, 온라인 14~35분 |
| RL 중 사람의 역할 | 없음 | 없음 | 표시, 교정, 장면 복원 | 표시, 교정, 전환 | 교정, 장면 복원 |
| 기반 모델 | OpenVLA | $$\pi_0$$, $$\pi_{0.5}$$ | $$\pi_{0.6}$$ | $$\pi_{0.6}$$ | $$\pi_{0.5}$$ |

“시간”과 “분”을 그대로 비교할 수는 없다. RL Token은 장면 복원과 기타 시간을 뺀 데이터만 세며, 과제와 제어 주기도 EXPO-FT와 다르다.

## 방법 고르기 {#choosing-a-method}

| 상황 | 출발점 |
| --- | --- |
| 좋은 데모가 있고, RL에 쓸 보상이나 로봇 시간이 없음 | SFT: OpenVLA-OFT 또는 기반 모델의 원래 손실 |
| 과제의 시뮬레이터가 있음 | $$\pi_{\text{RL}}$$ |
| 짧고 정밀한 한 구간이 실패하거나 느림 | RL Token |
| 짧은 과제의 신뢰성을 높여야 하고, VLA를 업데이트할 GPU가 있음 | EXPO-FT. 층 하나만 학습하는 것도 가능 |
| 로봇 여러 대가 긴 과제를 수행하며 데이터를 많이 만듦 | RECAP |

논문에 보고된 설정을 바탕으로 한 권장이며, 직접 실험한 결과가 아니다.

**결과를 읽거나 보고할 때**

1. SFT 베이스라인의 데모 수, 입력, 학습 스텝을 밝힌다.
2. 데모, 온라인 로봇 데이터, 전체 소요 시간을 구분한다.
3. 결정적 구간만 평가했는지 전체 과제를 평가했는지 밝힌다.
4. 성공률과 함께 속도와 부드러움을 보고한다.
5. 시행 횟수와 신뢰구간을 적는다. 30회 중 30회 성공해도 실제 성공률은 88%일 수 있다.

## 남은 문제 {#open-problems}

- **보상이 희소한 긴 과제.** REPAIR의 비교를 보면, 데이터가 적을 때 전체 과제에 대한 온라인 RL은 실패할 수 있다.
- **사람의 작업 줄이기.** 실제 로봇을 쓰는 RL 방법 3개 모두 적어도 일부 실험에서 사람의 교정을 쓴다. 사람이 결과를 표시하거나 장면을 되돌리기도 한다.
- **망각(forgetting).** 정책이 다른 과제에서 무엇을 잃는지를 중심으로 다룬 논문은 5편 중에 없다.
- **공통 실제 로봇 벤치마크.** 이것이 없으면 SOTA 주장은 각 논문 안에서만 성립한다.

## 참고 자료와 재현성 {#references-and-reproducibility}

- 논문 5편과 [Jia et al.](https://arxiv.org/abs/2611.37735), [REPAIR](https://arxiv.org/abs/2611.02777)는 전문에서 방법과 주요 결과를 읽었다. NF-VLA, RETAIN, ConSFT, ARISE는 초록이나 발췌문을 근거로 인용했으며 본문에 표시했다.
- 코드는 실행하지 않았다. 그림 3~6은 논문의 표를 다시 그린 것이고, 평균이 보고된 값과 맞는지 확인했다.
- 2026년 마지막 몇 주의 연구는 빠졌을 수 있다.
- 다루지 않은 관련 연구: [SimpleVLA-RL](https://arxiv.org/abs/2509.09674), [RIPT-VLA](https://arxiv.org/abs/2505.17016), [RLinf-VLA](https://arxiv.org/abs/2510.06710), [ConRFT](https://arxiv.org/abs/2502.05450), [DSRL](https://arxiv.org/abs/2506.15799), [HIL-SERL](https://arxiv.org/abs/2410.21845), [Real-Time EXPO-FT](https://arxiv.org/abs/2609.18207).
- 그래프 스타일과 색상: [figures4papers](https://github.com/ChenLiu-1996/figures4papers) (CC BY-NC 4.0). 그림 코드는 새로 작성했다.
