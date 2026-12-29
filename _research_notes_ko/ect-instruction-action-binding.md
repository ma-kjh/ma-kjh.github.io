---
layout: research-notes
title: "지시문이 외운 궤적을 불러올 때: 지시문-행동 결합과 ECT"
subtitle: "LIBERO-PRO 실패 진단, 반사실 데모 학습, PPO 이후의 결과"
note_authors:
  - name: "Jeonghyeon Kim"
    url: "https://ma-kjh.github.io/"
date: 2026-12-29
kind: "연구 노트"
topic: "VLA"
math: true
summary: "VLA가 LIBERO-PRO의 Swap과 Task에서 실패하는 이유를 진단하고, 같은 지시문에 다른 행동이 필요한 데모로 학습하는 ECT를 제안한 논문. PPO 이후의 LIBERO-PRO 결과까지 정리한다."
tags: ["VLA", "LIBERO-PRO", "ECT", "SFT", "PPO", "pi0.5"]
lang: ko
translation_of: /notes/ect-instruction-action-binding/
permalink: /notes/ko/ect-instruction-action-binding/
---
**출처:** Chen et al., *When Instructions Retrieve Trajectories: Diagnosing and Mitigating Generalization Failures in VLA Models*, 2026. [논문](https://arxiv.org/abs/2609.39971)

VLA(vision-language-action) 정책 $$\pi_\theta(a \mid s, \ell)$$은 관측 $$s$$(카메라 이미지와 로봇 상태)와 언어 지시문 $$\ell$$을 입력으로 받아 로봇 행동 $$a$$를 출력한다. 이 논문은 LIBERO로 파인튜닝한 VLA가 LIBERO-PRO에서 **어떻게** 실패하는지 분석하고, 학습 데이터와 배치 구성을 바꿔 이를 줄이는 **ECT**(Equivariant Counterfactual Training)를 제안한다.

이 노트의 숫자는 논문 원문(TeX)의 표에서 옮겼다. 직접 재현한 결과가 아니다. 저자의 주장이 아닌 내 해석은 "내 해석"이라고 적었다.

## 요약 {#summary}

| 질문 | 논문의 답 |
| --- | --- |
| 무엇이 실패하는가? | 필요한 행동이 바뀌는 Swap(위치 교환)과 Task(목표 변경). 공식 $$\pi_{0.5}$$는 네 스위트 모두에서 두 변형이 원래 과제보다 42점 이상 낮다 |
| 어떻게 실패하는가? | 무너지지 않는다. 381개 롤아웃 중 69%가 학습 때 본 행동을 실행하고, 4%만 일관된 궤적 없이 실패한다 |
| 왜 그런가? | 학습 데이터에서 지시문만으로 행동이 거의 정해진다. 그래서 장면을 보지 않는 해도 loss를 낮출 수 있다 |
| 해결책은? | 같은 지시문에 다른 행동이 필요한 데모를 더하고(ECT data), 짝을 같은 배치에서 학습한다(ECT loss) |
| 효과는? | LIBERO-PRO Swap 평균 36% → 59%, Task 평균 21% → 28% ($$\pi_{0.5}$$, Frozen LM) |
| PPO로 풀리는가? | LIBERO에서 PPO를 40회 해도 일반 SFT 모델의 Swap과 Task는 4점 이내로만 변했다 |

## 평가 설정 {#evaluation-setup}

### LIBERO-PRO의 네 변형 {#four-cells}

**출처:** Zhou et al., *LIBERO-PRO*, 2025. [논문](https://arxiv.org/abs/2510.03827) · [코드](https://github.com/Zxy-MLlab/LIBERO-PRO). 파일 구조는 [LIBERO 벤치마크 노트](/notes/ko/libero-benchmarks/)에 정리했다.

논문은 변형을 "성공에 필요한 행동이 바뀌는가"로 나눈다.

| 논문의 이름 | 바뀌는 것 | 필요한 행동 | 분류 |
| --- | --- | --- | --- |
| ID | 없음 (원래 LIBERO) | 그대로 | 기준 |
| Sem. (Semantic) | 지시문을 바꿔 말함 | 그대로 | nuisance |
| Obj. (Object) | 물체의 겉모습 | 거의 그대로 | nuisance |
| **Swap** (Position) | 물체나 목적지의 위치를 맞바꿈 | **바뀜** | counterfactual |
| **Task** | 지시문과 목표 | **바뀜** | counterfactual |

- **스위트 이름과 변형 이름은 다르다.** Object 스위트는 과제 묶음이고, Obj. 변형은 물체의 겉모습을 바꾸는 것이다. 이 노트에서 "Object-Swap"은 Object 스위트의 Swap 변형을 뜻한다.
- 다섯 번째 변형인 Environment는 공개판에 에셋이 없어서 논문에 숫자가 없다.
- 과제 10개 × 50회로 한 칸에 500 에피소드를 실행한다. 성공은 에피소드가 끝날 때의 시뮬레이터 조건으로 판정한다.

### 지시문 전달 문제 {#instruction-delivery}

LIBERO-PRO는 바뀐 지시문을 BDDL 파일의 `:language`에 적는다. 그런데 공개된 평가 코드는 지시문을 **파일 이름**에서 읽는다. 그러면 정책은 원래 지시문을 받는데, 채점은 바뀐 목표로 한다. 저자들은 공식 저장소의 [이슈](https://github.com/Zxy-MLlab/LIBERO-PRO/issues/14)에 나온 수정법대로 Sem.과 Task의 지시문을 `:language`에서 읽었다. 목표와 성공 조건은 바꾸지 않았다.

수정이 맞는지는 스크립트 오라클로 확인했다. 전달된 지시문에서 목표 물체를 읽고 실제 좌표로 집어 옮기는 프로그램이다. Object-Task에서 오라클은 90/100을 성공했고, 같은 칸에서 공식 $$\pi_{0.5}$$는 11.0%다. 과제는 실행할 수 있고 지시문도 제대로 전달된다는 뜻이다.

### 비교한 모델 {#models}

| 이름 | 학습되는 부분 | 학습 파라미터 | 역할 |
| --- | --- | ---: | --- |
| 공식 $$\pi_{0.5}$$ (`pi05_libero`) | 전부 (Full FT) | 3,353.4M | 진단 대상, 참고 기준 |
| **Standard** | 비전 인코더 + action expert (Frozen LM) | 844.9M | 통제된 비교의 기준. 원래 데모만 사용 |
| **ECT data** | Standard와 같음 | 844.9M | 반사실 데모를 더하고 독립적으로 샘플링 |
| **ECT data + ECT loss** | Standard와 같음 | 844.9M | 반사실 데모를 짝으로 학습 (전체 방법) |
| GR00T-N1.7 | projector + action head (ECT 모델) | – | 다른 구조에서도 같은지 확인 |

Frozen LM은 PaliGemma 언어 모델(2,508.5M)을 고정한다. 세 Frozen-LM 모델은 30k 스텝, 업데이트당 64개 예시로 조건을 맞췄고 seed 3개(0, 1, 42)의 평균이다. 공식 체크포인트는 학습 조건이 달라서 통제된 비교 대상이 아니다.

## 진단: 무엇이, 어떻게 실패하는가 {#diagnosis}

### 성공률 {#success-rates}

<figure style="margin: 24px 0;" id="figure-1">
  <img src="{{ '/assets/images/research-notes/ect-official.webp' | relative_url }}" alt="공식 pi0.5와 GR00T-N1.7의 스위트별, 변형별 LIBERO-PRO 성공률">
  <figcaption><small><strong>그림 1.</strong> 공식 체크포인트의 성공률(%). 행은 스위트, 열은 변형이다. 칸마다 500 에피소드. 논문 Table 7의 값으로 다시 그렸다.</small></figcaption>
</figure>

두 모델 모두, 어느 스위트에서나 nuisance 칸이 counterfactual 칸보다 높다. Swap과 Task는 ID보다 최소 42점 낮다. GR00T-N1.7은 Swap이 거의 0%다. 여러 변형을 한 점수로 평균 내면 이 차이가 가려진다.

### 실패한 로봇은 무엇을 하는가 {#what-the-robot-does}

성공률은 실패했다는 것만 알려 준다. 저자들은 지시문이나 장면을 규칙대로 바꾼 롤아웃 381개를 사람이 보고, 원래 행동, 요구된 행동, 다른 학습 과제의 행동과 비교해 분류했다.

| 분류 | 뜻 | 공식 $$\pi_{0.5}$$ |
| --- | --- | ---: |
| Source retrieval | 원래 과제의 행동을 그대로 실행 | 200 (52%) |
| Other-task retrieval | 학습 때 본 **다른** 과제를 실행 | 59 (15%) |
| Hybrid | 익숙한 궤적 조각을 이어 붙임 | 5 (1%) |
| Correct / near-correct | 바뀐 요구를 (거의) 따름 | 101 (27%) |
| Collapse | 일관된 궤적이 없음 | 16 (4%) |

앞의 세 분류를 합친 **retrieval-like**가 69.3%다. 두 번째 평가자가 117개를 따로 분류했고, retrieval-like 여부의 일치도는 Cohen's $$\kappa = 0.78$$이다. 익숙한 행동이 정답이 될 수 있는 두 규칙(10 cm 이동, 위치 표현 바꾸기)을 빼면 291개 중 87%로 올라간다.

규칙별로 보면 실패의 모습이 다르다.

| 스위트 | 규칙 | 결과 |
| --- | --- | --- |
| Goal | 동사를 바꿈 | 33개 중 27개가 원래 과제를 실행 |
| Goal | 여러 요소를 함께 바꿈 | 30개 중 21개가 **다른 학습 과제**를 실행 |
| Spatial | 놓을 곳을 바꿈 | 30개 모두 원래 놓던 곳으로 감 |
| Object | 목표 물체를 다른 물체와 맞바꿈 | 30개 중 25개가 원래 자리로 감 |
| Object | 목표 물체를 10 cm 옮김 | 30개 중 25개가 물체를 따라감 |
| Object | 맞바꾸고 10 cm 옮김 | 9개 모두 **원래 자리에 놓인 다른 물체**를 따라감 |

마지막 두 줄이 중요하다. 정책은 고정된 좌표를 재생하는 것이 아니다. 물체가 조금 움직이면 눈으로 보고 따라간다. 하지만 **무엇을** 따라갈지는 잘못 고른다.

### 지시문-행동 결합 {#instruction-action-binding}

저자들은 이 실패를 **instruction-action binding**(지시문-행동 결합)이라고 부른다.

- 지시문은 익숙한 궤적의 묶음을 고르는 열쇠처럼 쓰인다.
- 시각 정보는 고른 궤적을 실행할 때 세부를 맞추는 데 쓰인다.
- 지시문과 장면을 **함께** 써서 필요한 행동을 고르지는 못한다.

그래서 "언어를 무시한다"는 설명과 다르다. 언어를 무시한다면 지시문을 바꿔도 원래 행동을 해야 하는데, Goal에서는 다른 학습 과제로 바뀌는 경우가 많다.

<figure style="margin: 24px 0;" id="figure-2">
  <img src="{{ '/assets/images/research-notes/ect-binding.webp' | relative_url }}" alt="학습, Swap, Task에서 grounded 정책과 lookup 정책이 고르는 행동의 차이">
  <figcaption><small><strong>그림 2.</strong> 두 정책의 차이를 설명하는 예시(실제 과제가 아님). 학습 장면에서는 둘이 같은 행동을 하므로 데모만으로는 구분되지 않는다. Task에서 lookup은 원래 과제를 유지하거나 다른 학습 과제로 바뀔 수 있으며, 그림은 앞의 경우다.</small></figcaption>
</figure>

## 왜 생기는가: 조건부 행동의 범위 {#why-it-happens}

### 두 종류의 정책 {#two-policies}

과제를 $$T$$라고 하자. LIBERO 학습 데이터에서는 지시문을 보면 과제를 거의 알 수 있고, Goal을 빼면 장면만 봐도 거의 알 수 있다.

$$
H(T \mid \ell) \approx 0, \qquad H(T \mid s) \approx 0.
$$

$$H(T \mid x)$$는 단서 $$x$$를 본 뒤에도 남는 과제의 불확실성(조건부 엔트로피)이다. 논문은 두 극단을 비교한다.

$$
\pi_{\text{ground}}(a \mid s, \ell) = \pi\big(a \mid g(s, r(\ell))\big), \qquad
\pi_{\text{lookup}}(a \mid s, \ell) = \pi\big(a \mid k(\ell)\big),
$$

$$
k(\ell) = \arg\min_j\, d_\ell\big(f_\ell(\ell), f_\ell(\ell_j)\big).
$$

- $$r(\ell)$$: 지시문이 가리키는 대상. $$g(s, r(\ell))$$은 그 대상을 현재 장면에서 찾은 것
- $$f_\ell$$, $$d_\ell$$: 지시문의 표현과 표현 사이의 거리
- $$k(\ell)$$: 학습 지시문 중 가장 가까운 것의 번호. 장면 $$s$$가 들어가지 않는다

변형의 효과는 두 지표로 나뉜다. $$\Delta_k$$는 고른 열쇠가 바뀌었는지, $$\Delta_a$$는 필요한 행동이 바뀌었는지다.

$$
\Delta_k = \mathbf{1}\big[k(\ell') \neq k(\ell)\big], \qquad
\Delta_a = \mathbf{1}\big[a^*(s', \ell') \neq a^*(s, \ell)\big].
$$

| 변형 | $$\Delta_k$$ | $$\Delta_a$$ | lookup 정책의 결과 |
| --- | :---: | :---: | --- |
| Sem., Obj. | 0 | 0 | 익숙한 행동이 여전히 맞다 |
| Swap | 0 | 1 | 같은 열쇠로 예전 행동을 한다. 실패 |
| Task | 0 또는 1 | 1 | 원래 과제를 유지하거나 다른 과제로 바뀐다. 실패 |

### Flow matching loss가 구분하지 못하는 이유 {#flow-matching}

$$\pi_{0.5}$$와 GR00T-N1.7은 flow matching으로 학습한다. 노이즈 $$a_0$$와 전문가 행동 $$a$$를 섞은 $$a_t = (1-t)a_0 + ta$$에서 속도 $$a - a_0$$를 예측한다.

$$
\mathcal{L}_{\text{FM}}(\theta) = \mathbb{E}_{(s,\ell,a),\,t,\,a_0}\Big[\big\| v_\theta(a_t, t \mid s, \ell) - (a - a_0) \big\|_2^2\Big].
$$

제곱 오차를 최소로 하는 해는 조건부 기댓값이다. 열쇠 $$k(\ell)$$이 전문가 궤적을 거의 정한다면, 조건을 $$(s, \ell)$$에서 $$k(\ell)$$로 바꿔도 목표가 거의 변하지 않는다.

$$
v^*(a_t, t \mid s, \ell) = \mathbb{E}\big[a - a_0 \mid a_t, t, s, \ell\big] \approx \mathbb{E}\big[a - a_0 \mid a_t, t, k(\ell)\big].
$$

즉 장면에 따라 행동을 고르지 않는 정책도 낮은 loss를 얻는다. 데모 수를 늘려도 같은 종류라면 이 상황은 그대로다. 부족한 것은 표본 수가 아니라 **conditional action support**, 즉 같은 지시문 아래에서 장면에 따라 달라지는 행동의 종류다.

이 유도는 $$k(\ell)$$이 행동을 거의 정한다는 조건 아래에서만 성립한다. 장면을 무시하는 해가 **가능하다**는 뜻이지, 학습이 반드시 그 해로 간다는 증명은 아니다(내 해석).

## 내부 상태의 증거 {#internal-evidence}

잘못 고른 행동이 모델 안에 드러나는지 읽기와 개입으로 확인했다. 대상은 $$\pi_{0.5}$$의 action expert가 참조하는 **prefix KV**, 즉 이미지와 지시문 토큰의 key와 value다.

**읽기.** 다른 학습 과제를 실행한 Goal 롤아웃 45개를 썼다. 장면은 고정하고 지시문 후보 10개로 prefix KV를 만든 뒤, 바뀐 입력과의 코사인 거리로 순위를 매겼다. 실제로 실행한 과제가 1위인 경우가 34/45, 3위 안이 43/45였다. 지시문의 단어만 비교한 TF-IDF는 1위가 22/45였다.

**개입.** Object 스위트에서 목표 물체가 원래 장면에 있는 과제 쌍 50개를 모두 썼다. 장면과 지시문은 그대로 두고, 추론할 때마다 내부 상태를 다른 과제의 것으로 바꿨다.

| 모델 | 바꾼 상태 | 팔이 다른 과제의 물체에 더 가까움 | 바꾸지 않은 대조군 | 원래 과제 성공 |
| --- | --- | ---: | ---: | ---: |
| $$\pi_{0.5}$$ | prefix KV | 109/200 | 0/200 | 200/200 → 0/200 |
| GR00T-N1.7 | backbone feature | 121/200 | 0/200 | 200/200 → 0/200 |

내부 상태를 바꾸면 팔의 방향이 바뀐다. 다만 바꿔 넣은 과제를 끝까지 성공한 경우는 두 모델 모두 0/200이다. 넣은 상태가 첫 관측에 고정되어 있어 현재 장면을 반영하지 못하기 때문이다. 이 실험이 보여 주는 것은 과제 완수가 아니라 **방향의 전환**이다.

## 방법: ECT {#method}

<figure style="margin: 24px 0;" id="figure-3">
  <img src="{{ '/assets/images/research-notes/ect-method.webp' | relative_url }}" alt="ECT data는 같은 지시문의 뒤집힌 장면을 만들고, ECT loss는 두 데모를 같은 업데이트에서 학습한다">
  <figcaption><small><strong>그림 3.</strong> ECT의 두 부분. 왼쪽은 데이터를 만드는 단계, 오른쪽은 학습 단계다.</small></figcaption>
</figure>

### ECT data {#ect-data}

ECT의 기본 단위는 지시문 하나를 공유하는 두 데모다.

$$
e = (\ell, s, s', a, a').
$$

$$(s, \ell, a)$$와 $$(s', \ell, a')$$은 모두 그 장면에서 성공하는 유효한 데모다. 지시문은 같고 필요한 행동은 다르다.

LIBERO에서는 원래 데모를 변환해 두 번째 데모를 만든다.

$$
s' = M_s(s), \qquad a' = \text{Replay}_{s'}\big(M_a(a)\big).
$$

1. $$M_s$$가 장면을 좌우, 앞뒤 또는 양쪽으로 뒤집거나 물체를 옮긴다.
2. $$M_a$$가 엔드 이펙터 경로와 회전 명령을 같은 방식으로 변환한다. 그리퍼 명령은 그대로 둔다.
3. 추적 제어기가 새 장면에서 경로를 실행하고, **실제로 움직인 양**을 이동 행동으로 기록한다.
4. 과제에 성공한 것만 남긴다.

로봇 베이스는 뒤집지 않으므로 팔은 다른 관절 자세로 같은 지점에 간다. 그래서 $$a'$$은 $$a$$를 정확히 뒤집은 값이 아니다. 이름에 "Equivariant"가 있지만, 모델 구조나 행동에 등변성을 강제하는 방법은 아니다.

| 스위트 | 변환 |
| --- | --- |
| Spatial, Goal | 뒤집기 |
| Object | 좌우 뒤집기, 또는 뒤집기 + 이동 |
| Long | 이동을 섞은 변환 |

### 장면이 구분되어야 한다 {#visual-separability}

행동만 다르다고 좋은 짝이 되는 것은 아니다. Object에서 앞뒤로만 뒤집으면 필요한 행동은 바뀌는데 주요 물체가 이미지의 비슷한 곳에 남는다. 정책은 어느 행동이 맞는지 알 수 없다. 아래는 본 실험과 별개로 한 LoRA 진단 결과다(성공률 %).

| Object 데이터 구성 (짝 학습) | ID | Sem. | Obj. | Swap |
| --- | ---: | ---: | ---: | ---: |
| ECT 없음 | 94.2 | 94.8 | 84.4 | 0.0 |
| **앞뒤 뒤집기** | **23.8** | 22.6 | 25.4 | 3.0 |
| 좌우 뒤집기 | 93.2 | 96.4 | 85.0 | 1.0 |
| 모든 뒤집기 | 29.0 | 21.8 | 20.2 | 12.0 |
| 앞뒤 뒤집기 + 이동 | 97.4 | 99.2 | 95.8 | 1.6 |
| 양쪽 뒤집기 + 이동 | 95.6 | 98.6 | 91.4 | 7.6 |

좋은 짝의 조건은 두 가지다. $$a \neq a'$$이어야 하고, 관측을 보면 어느 쪽인지 알 수 있어야 한다. 이 진단에서는 장면을 구분할 수 있게 해도 Swap은 7.6% 이하였다. Object-Swap이 크게 오른 것은 네 스위트를 함께 학습한 본 실험이다.

### ECT loss {#ect-loss}

$$
\mathcal{L}_{\text{ECT}}(\theta) = \mathbb{E}_{e \sim \mathcal{E}}\Big[L_\theta(s, \ell, a) + L_\theta(s', \ell, a')\Big].
$$

$$L_\theta$$는 원래의 모방 학습 loss다. **새로운 loss 항은 없다.** 달라지는 것은 배치 구성으로, 짝을 이룬 두 데모가 항상 같은 업데이트에 들어간다. $$\pi_{0.5}$$ 구현에서는 두 데모가 flow matching의 노이즈 $$a_0$$와 시간 $$t$$도 공유한다. 이미지 증강은 따로 뽑는다. 배치 64개는 짝 32개다.

### 평가 배치와 겹치지 않는가 {#leakage}

ECT data는 LIBERO 학습 데모만 변환해 만든다. 저자들은 Swap 평가 장면 500개마다 가장 가까운 변환 장면까지의 평균 물체 거리를 쟀다. 가장 가까운 것도 6.4 cm(Long) 떨어져 있다. ID 장면이 원래 데모와 떨어진 거리의 90번째 백분위수는 0.3~1.7 cm다. 장면 전체를 비교한 값이므로, 개별 물체의 위치가 새롭다는 뜻은 아니다.

## LIBERO-PRO 결과 {#libero-pro-results}

### 데이터와 loss의 기여 {#decomposition}

<figure style="margin: 24px 0;" id="figure-4">
  <img src="{{ '/assets/images/research-notes/ect-decomp.webp' | relative_url }}" alt="Standard, ECT data, ECT data + ECT loss의 스위트별 Swap과 Task 성공률">
  <figcaption><small><strong>그림 4.</strong> Frozen-LM $\pi_{0.5}$의 Swap과 Task 성공률. 학습 seed 3개의 평균이며 seed마다 칸당 500 에피소드다. 오차 막대는 seed 표준편차로, 논문이 모든 칸의 값을 준 전체 방법에만 그렸다.</small></figcaption>
</figure>

| Swap (%) | Spatial | Object | Goal | Long |
| --- | ---: | ---: | ---: | ---: |
| Standard | 52.7 | 38.3 | 41.3 | 12.7 |
| ECT data | 72.1 | **71.1** | 51.8 | 29.5 |
| ECT data + ECT loss | **74.4** | 70.8 | **55.5** | **34.7** |
| 데이터의 기여 | +19.4 | +32.8 | +10.5 | +16.8 |
| loss의 기여 | +2.3 | −0.3 | +3.7 | +5.2 |

Task에서는 양상이 다르다.

| Task (%) | Spatial | Object | Goal | Long |
| --- | ---: | ---: | ---: | ---: |
| Standard | 22.3 | 23.0 | 20.6 | 19.5 |
| ECT data | 18.5 | **37.3** | **40.7** | 22.3 |
| ECT data + ECT loss | 22.1 | 31.3 | 35.7 | **22.5** |

- **Swap은 대부분 데이터 덕분에 오른다.** loss는 Spatial, Goal, Long에서 2~5점을 더한다.
- **Task는 직접 가르치지 않았는데도 Object와 Goal에서 오른다.** ECT data는 지시문을 바꾸지 않는다. 짝 학습의 효과는 일관되지 않고, Object와 Goal에서는 ECT data만 쓴 쪽이 더 높다.
- **ID는 유지된다.** 전체 방법의 ID는 Standard보다 Long에서 0.9점 낮고, 나머지에서는 더 높다. Object 스위트의 Obj. 변형은 83.5%에서 78.5%로 떨어졌다.
- **아직 해결된 것은 아니다.** ECT 후에도 모든 스위트에서 Swap과 Task가 ID보다 낮다.

### 공식 체크포인트와 다른 구조 {#other-models}

| 모델 | Spatial Swap / Task | Object Swap / Task | Goal Swap / Task | Long Swap / Task |
| --- | ---: | ---: | ---: | ---: |
| 공식 $$\pi_{0.5}$$ (Full FT) | 46.6 / 53.0 | 18.2 / 11.0 | 34.2 / 21.2 | 9.4 / 17.0 |
| ECT data + loss (Full FT) | 72.8 / 53.2 | 40.8 / 28.4 | 35.8 / 26.6 | 26.6 / 26.6 |
| 공식 GR00T-N1.7 | 1.2 / 51.4 | 0.0 / 9.0 | 2.2 / 10.0 | 0.2 / 10.2 |
| GR00T, ECT data (네 스위트) | 38.2 / 64.0 | 7.0 / 10.2 | 17.4 / 10.6 | 16.2 / 13.2 |

이 표는 통제된 비교가 아니다. 공식 모델과 ECT 모델은 학습 조건이 다르고, GR00T는 스위트별 학습에서 네 스위트 학습으로 범위도 바뀌었다.

**무엇을 학습시키는지도 중요하다.** Spatial-Task는 Full FT에서 약 53%, Frozen LM에서 약 22%다. 반대로 Standard의 Object-Swap(38.3%)은 공식 모델(18.2%)보다 높다.

### 원래 데모를 늘리면 해결되는가 {#data-sweep}

<figure style="margin: 24px 0;" id="figure-5">
  <img src="{{ '/assets/images/research-notes/ect-sweep.webp' | relative_url }}" alt="원래 데모의 25%, 50%, 100%로 학습했을 때 스위트별 ID, Swap, Task 성공률">
  <figcaption><small><strong>그림 5.</strong> 원래 데모의 양에 따른 Standard 모델의 성공률. 업데이트당 32개 예시, 30k 스텝, 학습 seed 1개, 칸마다 500 에피소드.</small></figcaption>
</figure>

아니다. 데모를 25%에서 100%로 늘려도 모든 Swap과 Task 칸이 ID보다 34.6점 이상 낮다. Object-Swap은 39.6%에서 23.8%로 오히려 떨어졌다. 스텝 수를 고정했으므로 데모가 많을수록 데모 하나를 보는 횟수는 줄어든다. 따라서 이 실험은 **SFT를 얼마나 오래 하는가**에 대한 답은 아니다(내 해석).

## PPO 이후에도 LIBERO-PRO가 나아지는가 {#after-ppo}

**출처:** 논문 부록 G.5와 Table 26. RL 방법은 Chen et al., *π_RL*, 2025. [논문](https://arxiv.org/abs/2510.25889) · [코드](https://github.com/RLinf/RLinf). PPO 자체는 [VLA 정책을 위한 PPO](/notes/ko/ppo-vla-pi0/)와 [RLinf 코드](/notes/ko/ppo-pi05-code/) 노트에 정리했다.

### 설정 {#ppo-setup}

| 항목 | 값 |
| --- | --- |
| 학습 환경 | **원래 LIBERO의 지시문과 장면.** LIBERO-PRO는 평가에만 사용 |
| 보상 | 과제 성공 |
| 구현 | RLinf의 $$\pi_{\text{RL}}$$ 기본 PPO 설정 |
| 데이터 | 환경 64개, 업데이트마다 240스텝 롤아웃 8번 |
| 배치, flow 스텝 | 2048, 확률적 샘플링 3스텝 |
| 길이 | PPO 40 epoch, 모델마다 seed 1개 |
| 시작 모델 | 네 스위트로 학습한 Frozen-LM 모델 3개 |

시작 모델은 Standard(데이터 양 실험의 100% 모델), ECT data, ECT data + ECT loss(seed 42)다. 학습 중 성공률은 세 모델 모두 약 80%에서 88%로 올랐다.

### 결과 {#ppo-results}

<figure style="margin: 24px 0;" id="figure-6">
  <img src="{{ '/assets/images/research-notes/ect-ppo.webp' | relative_url }}" alt="PPO 40 epoch 전후의 스위트별 Swap과 Task 성공률">
  <figcaption><small><strong>그림 6.</strong> PPO 전(빈 원)과 후(채운 원)의 성공률. 숫자는 변화량(점)이다. ECT data 모델은 논문에 PPO 전 값이 따로 없어 이후 값(사각형)만 그렸다. 칸마다 500 에피소드, 학습 seed 1개.</small></figcaption>
</figure>

논문의 표에는 PPO 이후 값만 있다. 아래의 "전" 값은 본문이 지정한 시작 모델의 값을 Table 25(데이터 양)와 Table 27(seed별 결과)에서 찾아 붙인 것이다.

| 스위트 | 변형 | Standard 전 → 후 | ECT data 후 | ECT data + loss 전 → 후 |
| --- | --- | ---: | ---: | ---: |
| Spatial | ID | 90.0 → 96.0 | 95.0 | 98.0 → 96.4 |
| | **Swap** | 55.4 → 55.4 | 69.4 | 72.8 → 75.0 |
| | **Task** | 21.2 → 20.2 | 28.2 | 15.6 → 15.2 |
| Object | ID | 97.8 → 98.0 | 99.2 | 98.8 → 99.4 |
| | **Swap** | 23.8 → 22.4 | 68.6 | 67.4 → 68.4 |
| | **Task** | 16.6 → 16.8 | 39.0 | 29.6 → 30.6 |
| Goal | ID | 93.6 → 93.0 | 91.8 | 95.8 → 95.0 |
| | **Swap** | 40.2 → 40.4 | 45.8 | 55.0 → 54.6 |
| | **Task** | 19.4 → 16.4 | 31.4 | 40.8 → 38.0 |
| Long | ID | 94.4 → 91.8 | 94.2 | 92.2 → 91.0 |
| | **Swap** | 15.2 → 16.0 | 27.0 | **31.6 → 23.6** |
| | **Task** | 15.0 → 18.8 | 22.8 | 26.6 → 27.8 |

1. **PPO는 일반 SFT 모델의 PRO 실패를 고치지 못했다.** Standard의 Swap과 Task는 8칸 모두 4점 이내로만 변했다.
2. **PPO 이후의 PRO는 시작 모델을 따라간다.** Object-Swap은 같은 PPO 뒤에 22.4%와 68.6%로 갈린다. 두 ECT 모델은 모든 스위트의 Swap에서 Standard보다 높다.
3. **PPO가 깎을 수도 있다.** Long-Swap은 전체 방법에서 31.6%가 23.6%로 떨어졌다. 논문은 ECT data 모델에서도 떨어졌다고 적었다.
4. **예외가 하나 있다.** Spatial-Task에서 ECT data + ECT loss(15.2%)는 Standard(20.2%)보다 낮다. 시작 모델인 seed 42가 이미 15.6%로 낮았다.

PPO는 원래 장면에서만 보상을 준다. 거기서는 익숙한 행동으로도 성공하므로, 보상이 lookup과 grounded를 구분하지 못한다. 위의 flow matching 분석과 같은 구조이고 결과와도 맞지만, 논문이 PPO에 대해 이를 증명한 것은 아니다(내 해석).

### 이 실험이 답하지 않는 것 {#ppo-limits}

- **40 epoch 중간의 값이 없다.** PRO가 도중에 올랐다가 떨어졌는지 알 수 없다.
- **더 긴 PPO는 하지 않았다.**
- **seed가 1개다.** Standard의 Object-Swap은 SFT seed만 바꿔도 표준편차가 7.3점이다. PPO 전후의 1~3점 변화는 의미 있는 차이로 보기 어렵다(내 해석).
- **SFT의 길이나 데모 양에 따라 PPO 결과가 달라지는지는 보지 않았다.** 데이터 양 실험의 모델 중 PPO를 한 것은 100% 모델뿐이다.
- **ECT data와 ECT data + ECT loss를 공정하게 비교할 수 없다.** 시작 모델의 SFT 배치가 다르다. 앞의 것은 업데이트당 32개, 뒤의 것은 64개 예시로 학습했다.
- **PRO 장면에서 직접 RL을 하지는 않았다.** 따라서 "RL은 PRO를 올릴 수 없다"가 아니라 "원래 LIBERO에서 한 이 RL은 PRO를 올리지 못했다"로 읽어야 한다.

## ECT 후에 행동이 바뀌었는가 {#behavior-after-ect}

<figure style="margin: 24px 0;" id="figure-7">
  <img src="{{ '/assets/images/research-notes/ect-probes.webp' | relative_url }}" alt="공식 pi0.5, GR00T-N1.7, ECT로 학습한 pi0.5의 행동 분류 비율">
  <figcaption><small><strong>그림 7.</strong> 같은 381개 조건에서 사람이 분류한 행동의 비율. ECT 모델은 Frozen LM, seed 42다. 공식 모델과는 학습 방식도 다르다.</small></figcaption>
</figure>

바뀐 요구를 따른 비율은 27%에서 48%로 올랐고, 익숙한 행동을 불러온 비율은 69%에서 47%로 줄었다. 그러나 효과는 데이터가 가르친 구분에 한정된다.

- **놓을 곳을 바꾼 Spatial 지시문:** 원래 놓던 곳에 놓은 경우가 29/30에서 3/30으로 줄었다. 네 스위트의 ECT data에는 같은 목적지가 여러 위치에 나온다.
- **물체 이름을 바꾼 Spatial 지시문:** 두 모델 모두 여전히 그릇을 집는다. Spatial의 모든 지시문이 같은 검은 그릇을 말하므로, 물체 단어를 읽을 이유가 데이터에 없다.

실용적인 결론은 **정책이 구분하기를 바라는 것(물체, 목적지, 관계)이 데이터에서 실제로 달라져야 한다**는 것이다.

## LIBERO 밖의 결과 {#beyond-libero}

<figure style="margin: 24px 0;" id="figure-8">
  <img src="{{ '/assets/images/research-notes/ect-beyond.webp' | relative_url }}" alt="UR5e 실제 로봇의 조건별 성공률과 CALVIN의 연속 과제 완료율">
  <figcaption><small><strong>그림 8.</strong> (a) UR5e 실제 로봇. 막대 위 숫자는 성공 횟수이고, 시도 횟수는 왼쪽부터 40, 20, 10, 40, 10, 20이다. 예외로 ECT data의 Swap은 14번이다. (b) CALVIN ABC→D의 연속 과제 완료율(%). 평가 시퀀스 1,000개, 학습 seed 1개. 세로축은 50%에서 시작한다.</small></figcaption>
</figure>

**UR5e.** 데모 수를 400개로 고정했다. Standard는 한 배치에서 물체마다 100개, ECT는 네 배치에서 25개씩 모았다. 처음 보는 위치에서 3/40이 35/40으로 올랐고, ID는 40/40에서 37/40이 됐다. Swap 칸의 ECT 모델은 평가 배치와 겹치는 학습 배치를 빼고 따로 학습한 것이다.

**CALVIN.** 원래 데이터에 이미 "같은 지시문, 다른 장면, 다른 행동"인 데모가 있다. 새 데모 없이 ECT loss로 짝만 지어도 5개 연속 완료율이 57.6%에서 75.6%로 올랐다. 만든 데이터를 더한 경우(70.6%)보다 높지만, 데이터 양과 epoch 수가 달라 직접 비교하기는 어렵다.

## 한계와 읽을 때 주의할 점 {#limitations}

**저자들이 밝힌 한계**

- ECT 후에도 모든 스위트에서 Swap과 Task가 ID보다 낮다.
- ECT loss의 효과에는 짝을 함께 보는 것, 원본과 변환본의 비율, 노이즈와 시간의 공유가 섞여 있다. 어떤 것이 작용하는지는 모른다.
- seed 3개는 Frozen-LM 비교에만 썼다. PPO, 데이터 양, CALVIN은 1개다.
- 공식 체크포인트는 조건을 맞춘 대조군이 아니다.
- 과제별 파인튜닝 이후만 다뤘다. 접촉이 많은 조작, 이동 로봇은 시험하지 않았다.

**추가로 주의할 점 (내 해석)**

- **"Standard"가 두 개다.** 본 비교의 Standard는 배치 64, seed 3개 평균이고, 데이터 양과 PPO 실험의 Standard는 배치 32, seed 1개다. Object-Swap이 각각 38.3%와 23.8%다. 표를 섞어 읽으면 안 된다.
- **ECT data는 시뮬레이터가 필요하다.** 장면을 뒤집고 재생해 성공을 확인해야 한다. 실제 로봇에서는 사람이 새 배치에서 데모를 다시 모았다.
- **원문에서 ECT의 코드나 데이터 링크는 찾지 못했다.**

## 용어 {#glossary}

| 용어 | 뜻 |
| --- | --- |
| Nuisance / counterfactual | 필요한 행동이 그대로인 변화 / 바뀌는 변화 |
| Retrieval-like | 원래 과제, 다른 학습 과제, 또는 그 조각을 실행한 롤아웃. 관찰된 행동의 이름이며 내부 원리에 대한 주장은 아니다 |
| Conditional action support | 데이터에서 한 지시문 아래에 나타나는 전문가 궤적의 범위 |
| Frozen LM / Full FT | 언어 모델을 고정한 학습 / 모든 파라미터를 학습 |
| Prefix KV | action expert가 참조하는 이미지와 지시문 토큰의 key와 value |

## 참고 문헌과 재현 정보 {#references-and-reproducibility}

- 논문: [arXiv 2609.39971](https://arxiv.org/abs/2609.39971). 본문과 부록의 TeX 원문을 읽었다. 표 번호는 arXiv PDF를 따른다.
- 벤치마크: [LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO). RL: [π_RL](https://arxiv.org/abs/2510.25889), [RLinf](https://github.com/RLinf/RLinf).
- 관련 노트: [LIBERO 벤치마크](/notes/ko/libero-benchmarks/), [π₀.₅의 LIBERO 파인튜닝](/notes/ko/pi05-libero-sft/), [RL의 초기 정책으로서의 SFT 정책](/notes/ko/sft-init-for-rl/).
- 모든 그림은 새로 그렸다. 그래프는 논문 표의 값을 쓴다. 그래프 스타일과 색은 [figures4papers](https://github.com/ChenLiu-1996/figures4papers) (CC BY-NC 4.0)를 따랐고, 그리기 코드는 새로 작성했다.
