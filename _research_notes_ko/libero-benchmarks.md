---
layout: research-notes
title: "LIBERO, LIBERO-PRO, LIBERO-Plus, LIBERO-Pro 2.0 이해하기"
subtitle: "학습 데이터, 평가 프로토콜, 파일 구조"
note_authors:
  - name: "Jeonghyeon Kim"
    url: "https://ma-kjh.github.io/"
date: 2026-12-27
kind: "연구 노트"
topic: "VLA"
math: true
summary: "LIBERO, LIBERO-PRO, LIBERO-Plus, LIBERO-Pro 2.0의 학습 데이터, 평가 프로토콜, 과제 정의, 메타데이터."
tags: ["VLA", "LIBERO", "LIBERO-PRO", "LIBERO-Plus", "LIBERO-Pro 2.0", "Benchmark"]
lang: ko
translation_of: /notes/libero-benchmarks/
permalink: /notes/ko/libero-benchmarks/
---
LIBERO, LIBERO-PRO, LIBERO-Plus, LIBERO-Pro 2.0은 로봇 조작 시뮬레이션 벤치마크이며, VLA(vision-language-action) 정책의 평가에 널리 쓰인다. VLA 정책 $$\pi_\theta$$는 카메라 이미지와 언어 지시문(instruction)을 입력으로 받아 로봇 행동(action)을 출력한다.

$$
a_{t:t+H-1} \sim \pi_\theta(\,\cdot \mid o_t, \ell\,), \qquad o_t = (I_t^{\text{main}},\, I_t^{\text{wrist}},\, q_t), \qquad a_t \in \mathbb{R}^7.
$$

- $$I_t^{\text{main}}, I_t^{\text{wrist}}$$: 고정 카메라와 손목 카메라의 RGB 이미지
- $$q_t$$: 로봇 상태. 엔드 이펙터 자세, 그리퍼 위치 등이며, 쓰지 않는 정책도 있다
- $$\ell$$: 언어 지시문
- $$a_t$$: 행동. 엔드 이펙터 이동 3, 회전 3, 그리퍼 명령 1
- $$H$$: 한 번에 예측하는 행동의 수 (action chunk의 길이)

이 노트는 학습 데이터, 평가 프로토콜, 과제 정의, 파일에 저장된 메타데이터를 다룬다. 예시로 LIBERO-10의 0번 과제를 쓴다. 필드 이름과 숫자는 공개된 파일에서 직접 읽었고, 장면은 시뮬레이터로 렌더링했다.

## 네 벤치마크 {#the-four-benchmarks}

### LIBERO {#libero}

**출처:** Liu et al., *LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning*, 2023. [논문](https://arxiv.org/abs/2306.03310) · [코드](https://github.com/Lifelong-Robot-Learning/LIBERO) · [데이터](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets)

사람이 원격 조종한 데모가 포함된 조작 과제 130개로 이루어진다. 원래는 과제를 차례로 배우는 평생 학습(lifelong learning)용 벤치마크다. VLA 연구에서는 보통 과제 10개짜리 스위트 4개를 골라 다중 과제 모방 학습 벤치마크로 쓴다.

| 스위트 | 과제 수 | 과제 간 차이 | 스텝 제한 |
| --- | ---: | --- | ---: |
| LIBERO-Spatial | 10 | 물체의 공간 배치 | 220 |
| LIBERO-Object | 10 | 조작할 물체 | 280 |
| LIBERO-Goal | 10 | 목표. 물체와 배치는 같음 | 300 |
| LIBERO-10 (Long) | 10 | 긴 과제. 하위 목표가 2개인 것이 많음 | 520 |
| LIBERO-90 | 90 | 다양한 짧은 과제 | 400 |

스텝 제한은 LIBERO 논문이 아니라 [OpenPI 평가 코드](https://github.com/Physical-Intelligence/openpi/blob/main/examples/libero/main.py)의 값이다.

### LIBERO-PRO {#libero-pro}

**출처:** Zhou et al., *LIBERO-PRO: Towards Robust and Fair Evaluation of Vision-Language-Action Models Beyond Memorization*, 2025. [논문](https://arxiv.org/abs/2510.03827) · [코드](https://github.com/Zxy-MLlab/LIBERO-PRO) · [데이터](https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro)

LIBERO는 학습한 과제로 평가한다. 그래서 성공률이 높아도 일반화인지 암기인지 구분할 수 없다. LIBERO-PRO는 같은 40개 과제에서 지시문, 목표, 물체 위치, 물체 에셋, 환경을 바꿔 평가한다.

### LIBERO-Plus {#libero-plus}

**출처:** Fei et al., *LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models*, 2025. [논문](https://arxiv.org/abs/2510.13626) · [코드](https://github.com/sylvestf/LIBERO-plus) · [에셋](https://huggingface.co/datasets/Sylvest/LIBERO-plus) · [학습 데이터](https://huggingface.co/datasets/Sylvest/libero_plus_lerobot)

7종류의 섭동(perturbation)에 대한 강건성을 측정한다. 카메라 시점, 로봇 초기 상태, 물체 배치, 조명, 배경 텍스처, 센서 노이즈, 언어다. 과제 변형은 10,030개이고, 거의 모두에 1~5단계 난이도가 붙어 있다.

### LIBERO-Pro 2.0 {#libero-pro-20}

**출처:** Zhou et al., *LIBERO-Pro2.0: A Benchmark for Evaluating the Robustness of Embodied Foundation Models*, 2026. [논문](https://arxiv.org/abs/2610.24587) · [코드](https://github.com/LIBERO-Pro-Team/LIBERO-Pro2.0) · [평가 파일](https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro2.0-Eval) · [학습 데이터](https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro2.0-Train)

LIBERO-PRO의 저자들이 만든 별개의 벤치마크다. 에피소드 **도중에** 일어나는 섭동을 추가했다. 같은 40개 과제에 섭동 42종을 적용한다. 22종은 에피소드 시작 때 정해지는 정적(static) 섭동이고, 20종은 그리퍼가 물체에 다가가는 것 같은 사건으로 시작되는 런타임(runtime) 섭동이다.

## 학습 데이터와 평가 프로토콜 {#training-data-and-evaluation-protocol}

<figure style="margin: 24px 0;" id="figure-1">
  <img src="{{ '/assets/images/research-notes/libero-traintest.webp' | relative_url }}" alt="LIBERO 데모로 학습하고 시뮬레이션에서 네 벤치마크로 평가">
  <figcaption><small><strong>그림 1.</strong> 일반적인 프로토콜. LIBERO 데모로 정책 하나를 학습하고, 각 벤치마크에서 시뮬레이션으로 평가한다.</small></figcaption>
</figure>

**학습은 오프라인으로 한다.** 학습 데이터는 데모, 즉 이미지, 로봇 상태, 전문가 행동을 기록한 궤적(trajectory)이며, 궤적마다 지시문이 있다. 정책은 전문가 행동을 예측하도록 모방 학습으로 학습한다. 이 단계에는 시뮬레이터도 보상도 필요 없다.

**평가는 폐루프(closed-loop)로 한다.** 정책이 시뮬레이터 안의 로봇을 제어하고, 행동마다 다음 관측이 달라진다. 테스트 "데이터셋"은 과제 파일과 초기 상태의 목록일 뿐이다. 이미지도 행동 레이블도 들어 있지 않다. 평가 지표는 성공률이다.

$$
\text{success rate} = \frac{\#\,\text{successful episodes}}{\#\,\text{episodes}}.
$$

| | 학습 데이터 | 평가 |
| --- | --- | --- |
| LIBERO | 과제당 데모 50개 | 학습한 과제를 저장된 초기 상태 50개에서 1에피소드씩 |
| LIBERO-PRO | 원래 공개판에는 없음. LIBERO로 학습한 정책을 평가 | 수정된 과제. 과제와 변형마다 50에피소드 |
| LIBERO-Plus | 선택 사항. 논문 기준 데모 2만 개 이상 | 변형 10,030개, 1에피소드씩 |
| LIBERO-Pro 2.0 | 선택 사항. 과제 32개에 저장된 데모 40,470개 | 나머지 과제 8개의 섭동 인스턴스 331개 |

LIBERO-Pro 2.0의 테스트 과제 8개는 자체 학습 데이터에서만 제외된 것이다. LIBERO의 40개 과제에 속하므로, LIBERO로 학습한 정책은 섭동이 없는 버전을 이미 봤다. 내가 읽은 논문과 저장소의 범위에는 공개된 점수가 인스턴스당 몇 에피소드로 계산됐는지 나와 있지 않다.

VLA에 쓰는 스위트 4개는 과제 40개, 데모 2,000개다. 많은 연구가 이를 걸러 낸 버전으로 학습한다. no-op 스텝(움직임이 없는 스텝)을 제거하고 이미지를 256 × 256으로 다시 렌더링한 것이다. 내가 받은 사본에는 데모가 1,693개 있다.

<figure style="margin: 24px 0;" id="figure-2">
  <img src="{{ '/assets/images/research-notes/libero-length.webp' | relative_url }}" alt="스위트별 데모 길이와 스텝 제한">
  <figcaption><small><strong>그림 2.</strong> 걸러 낸 데모 1,693개의 길이 분포. 상자는 중앙값과 사분위 범위(IQR), 수염은 최솟값과 최댓값, 점선은 스텝 제한이다. 모든 스위트에서 스텝 제한이 가장 긴 데모보다 길다.</small></figcaption>
</figure>

LIBERO-10의 0번 과제에서 데모 50개의 초기 상태와 평가용 초기 상태 50개를 비교했다. 일치하는 것은 없다. 가장 가까운 쌍에서도 물체의 x 또는 y 위치가 최대 1.7 cm 다르다.

## 평가 에피소드 하나의 과정 {#one-evaluation-episode}

<figure style="margin: 24px 0;" id="figure-3">
  <img src="{{ '/assets/images/research-notes/libero-episode.webp' | relative_url }}" alt="평가 에피소드의 순서: 초기화, 관측, 추론, 실행, 판정">
  <figcaption><small><strong>그림 3.</strong> OpenPI 코드의 설정을 따른 에피소드 하나. 카메라 이미지는 데모에서 가져온 예시다.</small></figcaption>
</figure>

1. **Initialize:** 과제 파일로 환경을 만들고, 저장된 초기 상태 하나를 불러온다. 물체가 멈추도록 no-op 10스텝을 실행한다.
2. **Observe:** 카메라 이미지 2장과 로봇 상태를 읽고, 지시문 $$\ell$$과 함께 정책에 넣는다.
3. **Infer:** 정책이 action chunk $$a_{t:t+H-1}$$을 출력한다.
4. **Execute:** 앞의 행동 5개를 한 스텝에 하나씩, 20 Hz로 실행한다. 제어기는 행동을 엔드 이펙터의 상대 이동으로 해석한다.
5. **Check:** 스텝마다 목표 조건이 만족됐는지 검사한다. 만족되면 성공, 그 전에 스텝 제한에 도달하면 실패다.

```python
env.reset()
obs = env.set_init_state(init_states[i])
for _ in range(10):                      # no-op 스텝
    obs, _, done, _ = env.step([0, 0, 0, 0, 0, 0, -1])
for t in range(520):                     # LIBERO-10의 스텝 제한
    if t % 5 == 0:                       # 5스텝마다 새 action chunk
        actions = policy(obs, instruction)
    obs, reward, done, info = env.step(actions[t % 5])
    if done:                             # 목표 조건 만족
        break
```

## 과제 정의: BDDL과 MuJoCo {#task-definition-bddl-and-mujoco}

BDDL과 MuJoCo는 서로 다른 것이다. **BDDL**(Behavior Domain Definition Language)은 과제를 **명세**하는 텍스트 형식이다. 어떤 물체가 있고, 어디서 시작하고, 어떤 조건이면 성공인지를 적는다. **MuJoCo**는 그 과제를 실제로 **시뮬레이션**하는 물리 엔진이다. BDDL에는 물리가 없고, MuJoCo는 지시문이나 목표를 모른다. 둘을 연결하는 것이 robosuite 라이브러리 위에 만들어진 LIBERO 코드다.

<figure style="margin: 24px 0;" id="figure-4">
  <img src="{{ '/assets/images/research-notes/libero-bddl.webp' | relative_url }}" alt="LIBERO와 robosuite가 BDDL 텍스트 파일을 MuJoCo 모델로 바꾸고, BDDL의 목표를 MuJoCo 상태로 검사한다">
  <figcaption><small><strong>그림 4.</strong> 텍스트에서 시뮬레이션까지. LIBERO가 BDDL 파일을 읽어 MuJoCo 모델을 만들고, 스텝마다 MuJoCo 상태로 <code>:goal</code> 조건을 계산한다.</small></figcaption>
</figure>

예시 과제의 BDDL 파일에서 주요 부분은 다음과 같다.

```
(:language put both the alphabet soup and the tomato sauce in the basket)
(:init (On alphabet_soup_1 living_room_table_alphabet_soup_init_region) ...)
(:goal (And (In alphabet_soup_1 basket_1_contain_region)
            (In tomato_sauce_1  basket_1_contain_region)))
```

- **`:language`**: 정책에 주는 지시문 $$\ell$$이다.
- **`:init`**: 물체마다 테이블 위의 직사각형 영역을 지정한다. 이 과제에서 영역은 5 cm × 5 cm이고, 바구니만 2 cm × 2 cm다.
- **`:goal`**: `In`, `On`, `Open`, `TurnOn` 같은 술어(predicate)로 쓴 논리식이다. LIBERO는 각 술어를 MuJoCo 상태로 계산한다. `In`은 접촉 검사와 포함 검사를 합친 것이다. 포함 검사는 물체의 원점만 본다. 원점이 바구니 안쪽을 나타내는 상자 안에 있어야 한다.

평가할 때 물체 위치를 영역에서 다시 뽑지는 않는다. LIBERO는 과제마다 초기 상태 50개를 `.pruned_init` 파일로 제공한다. 각각이 완전한 MuJoCo 상태이므로, 이 과제에서 배열의 형태는 (50, 123)이다.

<figure style="margin: 24px 0;" id="figure-5">
  <img src="{{ '/assets/images/research-notes/libero-layout.webp' | relative_url }}" alt="위에서 본 테이블. 물체별 BDDL 영역과 저장된 초기 위치">
  <figcaption><small><strong>그림 5.</strong> 위에서 본 테이블. 상자는 BDDL 영역이다. (a) 점은 저장된 초기 상태 50개의 물체 위치이며, 모두 영역 안에 있다. (b) LIBERO-PRO Position은 <code>:init</code>의 항목 4개를 바꿔 물체 두 쌍의 자리를 맞바꾼다.</small></figcaption>
</figure>

## 데모 파일 {#demonstration-files}

LIBERO는 과제마다 데모를 HDF5 파일 하나에 저장한다. 예시 파일에는 데모 50개, 총 14,700스텝이 있다. 길이는 230~388스텝이고 중앙값은 285.5다.

<figure style="margin: 24px 0;" id="figure-6">
  <img src="{{ '/assets/images/research-notes/libero-demo.webp' | relative_url }}" alt="데모 하나의 이미지, 엔드 이펙터 높이, 그리퍼 행동과 123차원 시뮬레이터 상태의 구성">
  <figcaption><small><strong>그림 6.</strong> <code>demo_0</code>의 내용. (a) 시간에 따른 이미지, 엔드 이펙터 높이, 그리퍼 행동. (b) 시뮬레이터 상태 벡터의 구성.</small></figcaption>
</figure>

| `data/demo_0/...` | 형태 | 내용 |
| --- | --- | --- |
| `actions` | (388, 7) | 이동(3), 회전(3), 그리퍼(1). 모두 [−1, 1]. 그리퍼는 −1이 열기, +1이 닫기 |
| `states` | (388, 123) | 전체 MuJoCo 상태: 시간, 관절 위치, 물체 자세, 속도 |
| `robot_states` | (388, 9) | 그리퍼(2), 엔드 이펙터 위치(3), 엔드 이펙터 쿼터니언(4) |
| `rewards`, `dones` | (388,) | `rewards`는 마지막 스텝에서만 1 |
| `obs/agentview_rgb`, `obs/eye_in_hand_rgb` | (388, 128, 128, 3) | 고정 카메라와 손목 카메라 이미지. **상하가 뒤집혀 있음** |
| `obs/ee_pos`, `obs/ee_ori`, `obs/ee_states` | (388, 3), (388, 3), (388, 6) | 엔드 이펙터 위치, 방향, 둘을 이은 것 |
| `obs/joint_states`, `obs/gripper_states` | (388, 7), (388, 2) | 팔 관절 각도, 그리퍼 손가락 위치 |

메타데이터는 HDF5 속성(attribute)으로 저장된다.

| 위치 | 속성 | 내용 |
| --- | --- | --- |
| `data` | `problem_info` | 지시문과 문제 이름 |
| `data` | `env_args` | 환경 설정: 로봇(Panda), 제어기(OSC_POSE), 제어기 게인 |
| `data` | `bddl_file_name`, `num_demos`, `total` | BDDL 경로, 데모 50개, 14,700스텝 |
| 각 데모 | `model_file` | 장면의 MuJoCo XML (`demo_0`에서 65,366자) |
| 각 데모 | `init_state`, `num_samples` | 초기 MuJoCo 상태, 스텝 수 |

### 변환된 형식 {#converted-formats}

VLA 학습 코드는 보통 HDF5 파일 대신 변환된 사본을 읽는다. 변환 과정에서 시뮬레이터 상태와 장면 모델이 빠진다.

| | 원본 HDF5 | OpenVLA용 RLDS 사본 | LIBERO-Plus 학습 데이터의 LeRobot 사본 |
| --- | --- | --- | --- |
| 데모 | 과제당 50개 | 스위트 4개에 1,693개 | 스위트 4개에 15,874개 |
| 이미지 | 128 × 128, 상하 뒤집힘 | 256 × 256, JPEG | 256 × 256, 비디오 |
| 로봇 상태 | 관절, 엔드 이펙터, 그리퍼 | 엔드 이펙터 자세(6), 그리퍼(2) | 값 8개 |
| 행동 | 값 7개 | 값 7개 | 값 7개 |
| MuJoCo 상태 | **있음** (`states`) | 없음 | 없음 |
| 장면 모델 | **있음** (`model_file`) | 없음 | 없음 |
| No-op 스텝 | 포함 | 제거됨 | 확인하지 않음 |

임의의 시점에서 장면을 정확히 복원할 수 있는 것은 원본 HDF5뿐이다. LIBERO-Plus 논문은 학습 데모가 2만 개 이상이라고 하지만, 내가 받은 LeRobot 파일에는 15,874개가 있다. 데모마다 어떤 섭동을 적용했는지는 메타데이터에 없다.

## 변형을 구현하는 방식 {#how-the-variants-are-implemented}

<figure style="margin: 24px 0;" id="figure-7">
  <img src="{{ '/assets/images/research-notes/libero-family.webp' | relative_url }}" alt="LIBERO 과제 하나와 LIBERO-PRO 변형 4개, LIBERO-Plus 변형 7개">
  <figcaption><small><strong>그림 7.</strong> 예시 과제의 변형. LIBERO에서는 원이 목표 물체와 바구니를 표시한다. 변형에서는 바뀐 것을 표시하며, Position의 큰 원은 자리를 바꾼 물체 두 개를 포함한다. Robot pose 이미지는 자세를 덮어쓰는 <code>set_init_state()</code> 없이 렌더링했다(아래 참고).</small></figcaption>
</figure>

### LIBERO-PRO: BDDL 파일을 수정 {#libero-pro-edited-bddl-files}

LIBERO-PRO는 파일 이름을 그대로 두고 BDDL의 내용을 고친다. 변형은 폴더 이름으로 구분한다. 예: `libero_10_swap`.

| 변형 | 수정한 필드 | 예시 과제 |
| --- | --- | --- |
| Language (`_lan`) | `:language` | "place alphabet soup and tomato sauce into basket" |
| Task (`_task`) | `:language`, `:goal`, `:obj_of_interest` | 목표 물체가 alphabet soup에서 cream cheese로 바뀜 |
| Position (`_swap`) | `:init` | Alphabet soup ↔ ketchup, tomato sauce ↔ orange juice |
| Object (`_object`) | `:objects`, `:regions`, `:init`, `:goal`의 물체 이름 | `bigger_alphabet_soup`, `yellow_tomato_sauce`, `red_basket` |

BDDL 파일 160개(변형 4 × 과제 40)를 모두 원본과 비교했다. 모든 파일에서 Language는 `:language`만, Position은 `:init`만 바꾼다.

공개판에는 다음도 들어 있다.

- **Environment:** 테이블이나 방 같은 장면을 바꾼다.
- **7가지 확장:** BDDL 파일 280개(7 × 40). 시각 노이즈와 눈부심, 카메라 시점, 에피소드 중 물체 이동, 물체 텍스처, 가림, 물체 모양, 물체 초기 자세를 다룬다.

### LIBERO-Plus: 파일 이름에 담긴 매개변수 {#libero-plus-parameters-in-the-file-name}

카메라, 로봇 자세, 노이즈 변형에는 별도의 BDDL 파일이 없다. 환경 코드가 파일 이름에서 매개변수를 읽는다. 예를 들어 `_view_15_15_100_0_0_initstate_0_noise_35`의 뜻은 다음과 같다.

| 부분 | 매개변수 |
| --- | --- |
| `view_15` | 메인 카메라의 수평 공전 각도(도) |
| `15` | 메인 카메라의 수직 공전 각도(도) |
| `100` | 카메라 거리 배율(%) |
| `0`, `0` | 메인 카메라의 제자리 회전(도): 수평, 수직 |
| `initstate_0` | 로봇 초기 자세의 번호. 0이 원본 |
| `noise_35` | 노이즈 종류와 세기. 여기서는 안개, 10단계 중 5 |

노이즈 번호에는 종류와 세기가 함께 들어 있다. 1–10 motion blur, 11–20 Gaussian blur, 21–30 zoom blur, 31–40 fog, 41–50 glass blur다. 노이즈는 메인 카메라 이미지에만 적용한다. **손목 이미지에는 섭동이 없다.**

Layout 변형은 장면 자체를 바꾼다. 예를 들어 `_add_10`은 물체 두 개를 추가하므로 상태 차원이 123에서 149로 늘어난다. 물체마다 자세 값 7개와 속도 값 6개가 더해진다.

<figure style="margin: 24px 0;" id="figure-8">
  <img src="{{ '/assets/images/research-notes/libero-plus.webp' | relative_url }}" alt="범주와 스위트별 LIBERO-Plus 변형의 수와 난이도 분포">
  <figcaption><small><strong>그림 8.</strong> <code>task_classification.json</code>에서 센 변형 10,030개 전체. (a) 범주와 스위트별 변형 수. (b) 난이도별 비율(반올림). Light 변형의 11%에는 난이도가 없다.</small></figcaption>
</figure>

`task_classification.json` 파일에 각 변형의 범주와 난이도가 저장되어 있다.

```json
{"id": 2061, "name": "..._add_10",
 "category": "Objects Layout", "difficulty_level": 3}
```

- 범주마다 크기가 다르다. 그래서 전체 변형의 성공률은 일곱 범주 성공률의 평균과 같지 않다.
- LIBERO-Goal의 Light 변형 121개에는 난이도가 없다(`null`).

### LIBERO-Pro 2.0: BDDL 파일 안의 설정 블록 {#libero-pro-20-a-configuration-block-in-the-bddl-file}

인스턴스 하나가 BDDL 파일 하나다. 예: `D08__<task>.bddl`. 섭동은 추가된 `:perturbation_config` 블록에 적혀 있고, LIBERO-Pro 2.0의 시뮬레이터가 이를 읽는다.

```
(:perturbation_config
  (:case_id D08) (:case_kind dynamic)
  (:perturbations
    (D08 (:operator observation_fault)
         (:targets agentview robot0_eye_in_hand)
         (:trigger task_phase)
         (:params (:event_duration_steps 50) ...))))
```

목표는 모든 변형에서 그대로 유지하도록 설계되었다. 섭동은 여섯 차원으로 나뉜다.

| <span style="white-space: nowrap;">차원</span> | 종류 (S: 정적, D: 런타임) |
| --- | --- |
| <span style="white-space: nowrap;">Condition</span> | S01–S05, S07–S09: 물체와 받침 자세, 받침 높이, 위치 교환, 제한된 경로, 형상, 크기, 열린 틈<br>D01–D06: 물체나 받침 이동, 받침 막힘, 가림, 경로 장애물, 방해 물체 이동 |
| <span style="white-space: nowrap;">Environment</span> | S06, S10–S14, S22: 다른 물체 인스턴스, 어수선한 물체, 방해 물체, 가림, 색, 장면 밝기, 테이블 텍스처<br>D07–D09: 카메라 이동, 카메라 끊김, 어두운 이미지 |
| <span style="white-space: nowrap;">Observation</span> | S15, S16, S19: 카메라 자세, 화각과 왜곡, 이미지 노이즈<br>D10–D13: 멈춘 프레임, 멈춘 관측, 지연된 관측, 팔과 그리퍼의 지연 |
| <span style="white-space: nowrap;">Execution</span> | S20: 고정된 지연<br>D14–D16: 반복된 명령, 오래된 action chunk, 행동 가로채기 |
| <span style="white-space: nowrap;">Robot</span> | S17, S18: 초기 관절, 보정 오차<br>D17–D19: 잡기 실패, 물체 떨어뜨림, 관절 변위 |
| <span style="white-space: nowrap;">Language</span> | S21: 바꿔 말하기<br>D20: 지시문 다시 말하기 |

<figure style="margin: 24px 0;" id="figure-9">
  <img src="{{ '/assets/images/research-notes/libero-pro2-types.webp' | relative_url }}" alt="LIBERO-Pro 2.0 시뮬레이터로 렌더링한 예시 과제의 정적 섭동 4개와 런타임 섭동 3개">
  <figcaption><small><strong>그림 9.</strong> 예시 과제의 정적 섭동과 런타임 섭동. 공개된 시뮬레이터로 렌더링했다. 원은 바뀐 곳이다.</small></figcaption>
</figure>

**인스턴스 수.** 커밋 `74826c4`의 파일에는 인스턴스가 1,688개 있다. 섭동 없음 40개, 정적 863개, 런타임 785개다. 모든 종류가 모든 과제에 적용되지는 않으므로, 섭동 인스턴스는 42 × 40 = 1,680개가 아니라 1,648개다.

**시작 조건과 지속 시간.** 예시 과제의 LIBERO 데모 10개를 42종 모두에서 재생하고 시뮬레이터의 이벤트 기록을 읽었다. 이 데모 10개는 섭동이 없으면 성공한다.

<figure style="margin: 24px 0;" id="figure-10">
  <img src="{{ '/assets/images/research-notes/libero-pro2-events.webp' | relative_url }}" alt="런타임 섭동 20종의 시작 스텝과 지속 시간, 재생 10번 중 성공한 횟수">
  <figcaption><small><strong>그림 10.</strong> 예시 과제를 10번 재생했을 때의 런타임 섭동. (a) 점은 이벤트가 시작된 스텝이다. 막대는 중앙값에서 시작한다. 진한 막대는 지속 시간이고, 옅은 막대는 에피소드 끝까지 남는 변화다. (b) 기록된 행동을 피드백 없이 반복했을 때 10번 중 목표에 도달한 횟수.</small></figcaption>
</figure>

- 시작 시점은 정해진 시간이 아니라 로봇의 행동에 달려 있다. 물체에 가까이 가지 않는 정책은 이벤트를 아예 일으키지 않을 수 있다.
- 가림이나 카메라 끊김처럼 9~10번 성공한 종류는 로봇의 경로를 막지 않는다. 정책이 틀린 입력을 보거나 입력을 받지 못하기 때문에만 어렵다.
- 성공이 적은 종류는 장면이나 실행되는 행동을 바꾼다. 성공하려면 정책이 반응해야 한다.
- 물체와 받침의 변화는 순간 이동이다. 그림 9의 재생 에피소드에서 D01은 캔을 8.3 cm, D02는 바구니를 15.0 cm 옮겼다.

**공개된 점수 읽기.** 논문은 정책 17개를 평가했고, 모두 두 종류의 섭동에서 섭동이 없을 때보다 점수가 낮다. 보고된 평균은 차원이 아니라 섭동 종류마다 같은 가중치를 준다. 범주별 점수로 계산해 보니 0.2점 이내로 재현됐다. 정적 섭동 22종 중 Condition이 8종이고 Language는 1종뿐이다. 평균과 함께 여섯 차원의 점수도 보고하는 것이 좋다.

## 구현에서 주의할 점 {#implementation-pitfalls}

**LIBERO-PRO: 지시문의 출처.** `task.language`는 파일 이름에서 만들어지는데, LIBERO-PRO는 파일 이름을 바꾸지 않는다. 그래서 Language와 Task 변형에서도 원래 지시문을 돌려준다. OpenPI 스크립트는 `task.language`를 쓴다. BDDL 파일에서 읽는 `env.language_instruction`을 써야 한다.

**LIBERO-Plus: 덮어써지는 로봇 자세.** `env.reset()`이 섭동된 로봇 자세를 적용한다. 바로 다음에 부르는 `set_init_state()`는 원래 과제의 MuJoCo 상태 전체를 불러오며, 여기에는 원래 관절 각도도 들어 있다.

<figure style="margin: 24px 0;" id="figure-11">
  <img src="{{ '/assets/images/research-notes/libero-pose.webp' | relative_url }}" alt="로봇 자세 변형 41개에서 세 시점의 엔드 이펙터와 원래 과제의 거리">
  <figcaption><small><strong>그림 11.</strong> 로봇 자세 변형 41개 각각과 원래 과제의 엔드 이펙터 거리. 첫 번째 저장된 초기 상태로 측정했다.</small></figcaption>
</figure>

변형 41개 모두에서 `set_init_state()` 직후 엔드 이펙터가 원래 위치에 있었다. no-op 10스텝 동안 섭동된 자세 쪽으로 일부 돌아갔다. 제어기가 여전히 그 자세를 목표로 삼기 때문으로 보인다. 거리의 중앙값은 `reset()` 직후 10.3 cm, 정책 롤아웃 시작 시 3.9 cm였다. 즉 정책은 의도한 것보다 작은 섭동을 받는다. 과제 하나로 확인했고, 성공률에 주는 영향은 측정하지 않았다.

**LIBERO-Pro 2.0: 로봇 자세는 다시 적용되지만 줄어든다.** 시뮬레이터가 `set_init_state()` 뒤에 정적 섭동을 다시 적용하므로 S17(초기 관절)은 덮어써지지 않는다. 그래도 no-op 10스텝 동안 팔이 원래 자세 쪽으로 돌아간다. 40개 과제에서 섭동이 없는 과제와의 엔드 이펙터 거리 중앙값은 이 스텝 전 11.6 cm, 정책 롤아웃 시작 시 8.5 cm였다.

**LIBERO-Pro 2.0: 에피소드 중의 지시문.** D20은 에피소드 도중에 `env.language_instruction`을 바꾼다. 여기서는 "Please continue: put both the alphabet soup …"가 된다. 지시문을 한 번만 읽는 스크립트는 D20을 시험하지 못한다.

**LIBERO-Pro 2.0: S20의 의미.** S20은 에피소드 내내 관측과 행동을 모두 7스텝 늦춘다. Execution 차원의 유일한 정적 섭동이다. 논문에서 정책 17개 중 15개가 5% 이하를 기록했다.

**LIBERO-Pro 2.0: 출처마다 숫자가 다르다.** 사용한 커밋을 밝힌다.

| 항목 | 논문 | 저장소와 데이터 |
| --- | --- | --- |
| 섭동 인스턴스 | 1,648 | 과제 파일에는 1,648, README에는 1,646 |
| 학습 / 테스트 인스턴스 | 1,313 / 335 | 1,317 / 331, 섭동 없는 32 / 8 별도 |
| 데모 | 39,390 | 저장된 것 40,470, 중복을 빼면 37,396 |
| 데모의 출처 | 모델과 사람 | 시뮬레이터 상태를 볼 수 있는 스크립트 오라클 |

**체크리스트**

1. 지시문은 `env.language_instruction`에서 읽는다. LIBERO-Pro 2.0에서는 추론할 때마다 읽는다.
2. 로봇 자세 변형에서는 no-op 스텝 뒤의 엔드 이펙터 위치를 확인하고, 초기 상태를 어떻게 불러왔는지 보고한다.
3. 학습과 평가에 같은 이미지 변환을 적용한다. OpenPI 스크립트는 시뮬레이터 이미지를 180° 돌린다.
4. LIBERO와 LIBERO-PRO는 과제당 50에피소드, LIBERO-Plus는 변형당 1에피소드를 실행한다. LIBERO-Pro 2.0은 에피소드 수와 커밋을 보고한다.
5. LIBERO-Plus나 LIBERO-Pro 2.0 데모를 썼는지를 포함해 학습 데이터를 보고한다.

## 벤치마크 고르기 {#choosing-a-benchmark}

| 질문 | 벤치마크 |
| --- | --- |
| 학습한 과제를 다른 초기 상태에서도 해내는가? | LIBERO |
| 바뀐 목표나 배치를 따르는가? | LIBERO-PRO Task, Position |
| 바꿔 말한 지시문에 강건한가? | LIBERO-PRO Language, LIBERO-Plus Language |
| 카메라, 조명, 텍스처, 이미지 노이즈에 강건한가? | LIBERO-Plus |
| 섭동의 세기에 따라 성공률이 어떻게 변하는가? | LIBERO-Plus, 난이도별 |
| 에피소드 도중의 변화에 반응하는가? | LIBERO-Pro 2.0, 런타임 섭동 |
| 지연과 실행 오류에 강건한가? | LIBERO-Pro 2.0, Execution과 D10–D13 |

## 참고 문헌과 재현 정보 {#references-and-reproducibility}

- 네 벤치마크의 논문, 코드, 데이터는 위 각 항목의 첫머리에 있다. LIBERO-Plus는 커밋 `4976dc3`을 썼고, README에 변형당 1에피소드로 나와 있다.
- LIBERO-Pro 2.0: 커밋 `74826c4`, LIBERO-10 0번 과제의 데모 10개(`demo_1`, `2`, `5`, `6`, `7`, `8`, `10`~`13`), 시드 142. 기록된 행동을 재생했으며 정책은 평가하지 않았다. 환경은 지정된 robosuite 1.4.0 대신 1.4.1을 썼다.
- 평가 루프와 스텝 제한: [OpenPI LIBERO 스크립트](https://github.com/Physical-Intelligence/openpi/blob/main/examples/libero/main.py).
- 그래프 스타일과 색: [figures4papers](https://github.com/ChenLiu-1996/figures4papers) (CC BY-NC 4.0). 그리기 코드는 새로 작성했다.
