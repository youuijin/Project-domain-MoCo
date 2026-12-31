# V-01 · Frozen projection-domain estimator 비교 검증

Vision 600 native fully 3D non-TOF 관측 48건을 사용했습니다. BrainWeb 04, 18, 20에서 네 trajectory와 두 Poisson seed를 각각 true-only 및 10% random + 20% scatter로 평가했습니다. 입력은 1초 단위, nominal true rate는 300k/s입니다. 동결 모델은 extended_range_184113과 첫 관측 1초 R0를 사용합니다.

Combined 24건의 acquisition별 P95 TRE 중앙값은 frozen 1.362 mm 및 OSEM+NCC 1.618 mm였습니다. 전체 처리 시간 중앙값은 0.668초 및 7.231초였습니다. Frozen 측정의 출처는 V-01 isolated GPU stages입니다.

| 방법 | P95 TRE (mm) | 전체 시간 (s) |
|---|---|---|
| Frozen | 1.362 | 0.668 |
| OSEM + NCC | 1.618 | 7.231 |
| Park fixed MI | 2.394 | 18.296 |
| DL-HMC fine-tuned | 7.894 | 1.426 |
| DL-HMC++ fine-tuned | 2.226 | 1.250 |

Fine-tuned 행은 acquisition별로 세 training seed의 중앙값을 계산한 뒤 24건의 중앙값을 취했습니다. 두 architecture의 일반 scratch는 motion response가 약했고, DL-HMC는 fine-tuning 후에도 큰 움직임의 validation 오차가 컸습니다. 비교는 이 장비와 simulation에서 학습한 checkpoint의 결과입니다.

## 평가 범위

Track A는 같은 acquisition의 첫 관측 1초를 기준으로 같은 59개 moving frame과 같은 GM/WM 좌표를 평가합니다. Track B는 MAC segmentation과 Summing Tree가 선택한 reference를 사용합니다. Observed bridge는 관측 영상으로 첫 프레임 좌표에 연결한 Track B 변형입니다. Exact sparse는 04 Complex 두 seed의 true-only와 combined를 사용합니다.

Exp. 15의 Local Fisher는 0.1초 Complex random+scatter에서 oracle 및 첫 1초 OSEM reference로 정렬 ROI RMSE 1.238 mm 및 4.009 mm를 기록했습니다. Reference별 pose proposal과 Jacobian을 사용한 기존 결과이며 아래 1초 P95 TRE 표의 비교 범위에는 포함하지 않았습니다. [Exp. 15 결과](../exp15_reference_dependency/report.md)

Combined arm의 acquisition별 통계 중앙값입니다. 아래 n은 각 checkpoint가 평가한 Poisson acquisition 수입니다.

| 방법 | Track | 범위 | n | Median TRE (mm) | P95 TRE (mm) | TRE ≤1 mm | 전체 시간 (s) |
|---|---|---|---|---|---|---|---|
| Frozen | A | matched | 24 | 0.782 | 1.362 | 68.6% | 0.668 |
| exact_sparse | A | selected subset | 2 | 5.476 | 8.314 | 13.6% | 19.737 |
| DL-HMC_finetune_184111_800 | A | limited capture range | 24 | 8.229 | 11.016 | 28.8% | 1.432 |
| DL-HMC_finetune_184111_best | A | validation selected | 24 | 6.965 | 8.100 | 22.0% | 1.429 |
| DL-HMC_finetune_184113_800 | A | limited capture range | 24 | 8.110 | 11.036 | 28.8% | 1.428 |
| DL-HMC_finetune_184113_best | A | validation selected | 24 | 6.406 | 7.985 | 22.9% | 1.427 |
| DL-HMC_finetune_184117_800 | A | limited capture range | 24 | 7.925 | 10.846 | 28.8% | 1.428 |
| DL-HMC_finetune_184117_best | A | validation selected | 24 | 5.735 | 7.703 | 27.1% | 1.421 |
| DL-HMC++_finetune_184111_800 | A | fixed steps | 24 | 3.359 | 4.573 | 28.0% | 1.249 |
| DL-HMC++_finetune_184111_best | A | budget-limited validation selected | 24 | 1.645 | 2.274 | 35.6% | 1.250 |
| DL-HMC++_finetune_184113_800 | A | fixed steps | 24 | 2.647 | 4.288 | 27.1% | 1.250 |
| DL-HMC++_finetune_184113_best | A | validation selected | 24 | 1.166 | 1.807 | 45.8% | 1.249 |
| DL-HMC++_finetune_184117_800 | A | fixed steps | 24 | 2.784 | 3.937 | 28.0% | 1.249 |
| DL-HMC++_finetune_184117_best | A | validation selected | 24 | 1.668 | 2.470 | 39.0% | 1.250 |
| DL-HMC++_scratch_184111_800 | A | weak motion response | 24 | 8.205 | 11.562 | 28.8% | 1.249 |
| DL-HMC++_scratch_184111_best | A | weak motion response | 24 | 8.199 | 11.573 | 28.0% | 1.249 |
| DL-HMC++_scratch_184113_800 | A | weak motion response | 24 | 8.158 | 11.564 | 28.8% | 1.249 |
| DL-HMC++_scratch_184113_best | A | weak motion response | 24 | 8.158 | 11.564 | 28.8% | 1.250 |
| DL-HMC++_scratch_184117_800 | A | weak motion response | 24 | 8.094 | 11.548 | 28.8% | 1.250 |
| DL-HMC++_scratch_184117_best | A | weak motion response | 24 | 8.066 | 11.610 | 28.8% | 1.250 |
| DL-HMC++_scratch_staged_184111_best | A | weak motion response | 24 | 8.180 | 11.542 | 28.8% | 1.249 |
| DL-HMC++_zero_shot_0_released | A | zero-shot control | 24 | 10.551 | 13.553 | 0.0% | 1.275 |
| DL-HMC_scratch_184111_800 | A | weak motion response | 24 | 8.185 | 11.514 | 28.8% | 1.432 |
| DL-HMC_scratch_184111_best | A | weak motion response | 24 | 8.185 | 11.514 | 28.8% | 1.432 |
| DL-HMC_scratch_184113_800 | A | weak motion response | 24 | 8.178 | 11.616 | 28.8% | 1.426 |
| DL-HMC_scratch_184113_best | A | weak motion response | 24 | 8.178 | 11.616 | 28.8% | 1.428 |
| DL-HMC_scratch_184117_800 | A | weak motion response | 24 | 8.150 | 11.587 | 28.8% | 1.432 |
| DL-HMC_scratch_184117_best | A | weak motion response | 24 | 8.136 | 11.658 | 28.8% | 1.424 |
| DL-HMC_scratch_f32_b32_184111_800 | A | limited capture range | 24 | 7.659 | 10.885 | 22.9% | 1.395 |
| DL-HMC_scratch_f32_b32_184111_best | A | limited capture range | 24 | 7.200 | 11.426 | 25.4% | 1.390 |
| DL-HMC_scratch_staged_184111_best | A | validation selected | 24 | 5.576 | 7.659 | 28.8% | 1.426 |
| DL-HMC_zero_shot_0_released | A | zero-shot control | 24 | 7.986 | 11.068 | 0.0% | 1.394 |
| OSEM + NCC | A | matched | 24 | 1.156 | 1.618 | 34.7% | 7.231 |
| MAC + Tree | B | adaptive pipeline | 24 | 1.728 | 2.819 | 38.1% | 3.391 |
| Observed bridge | B | adaptive pipeline | 24 | 1.822 | 2.875 | 33.1% | 3.495 |
| Park fixed MI | A | matched | 24 | 1.573 | 2.394 | 35.6% | 18.296 |

## DL-HMC 및 DL-HMC++

Native pose corpus는 3,070/3,070행 생성되었으며 공식 모델 조건 30개의 독립 관측 결과가 포함되어 있습니다. 공식 checkpoint zero-shot, fine-tuning, scratch, 고정 800-step 및 validation-selected checkpoint에 각각 ID를 부여했습니다. 학습 및 sanity CSV는 동일 관측, 독립 정지 관측, 작은 이동과 회전, 큰 움직임, 순서 반전, 고정 시간차에서의 반응과 소규모 overfit을 기록합니다.

| Architecture | 학습 | seed 수 | 실행 step 범위 | Best validation P95 범위 (mm) |
|---|---|---|---|---|
| DL-HMC | finetune | 3 | 3200–3200 | 15.211–16.298 |
| DL-HMC++ | finetune | 3 | 3200–4800 | 3.382–4.402 |
| DL-HMC++ | scratch | 3 | 1600–1800 | 17.787–17.862 |
| DL-HMC++ | scratch_staged | 1 | 3200–3200 | 17.968–17.968 |
| DL-HMC | scratch | 3 | 1600–1600 | 17.886–17.963 |
| DL-HMC | scratch_f32_b32 | 1 | 1600–1600 | 17.071–17.071 |
| DL-HMC | scratch_staged | 1 | 3200–3200 | 15.307–15.307 |

DL-HMC의 validation 정체를 확인하기 위해 동일 pose bank와 MSE를 사용한 FP32·batch 32 scratch 진단을 seed 한 개에서 실행했습니다. Batch 크기와 수치 정밀도를 함께 바꾼 비교입니다. [진단 학습 곡선](results/dl_diagnostic_curves.csv)

단계적 scratch 진단은 원래 2,048개 pose의 300k/s true-only 관측으로 1,600 step을 학습한 뒤, 확장 pose와 background를 포함한 전체 corpus로 1,600 step을 학습했습니다. 같은 공식 architecture와 MSE를 사용했습니다. 전체 corpus 단계의 validation에서 checkpoint를 선택했습니다. [단계적 학습 곡선](results/dl_staged_curves.csv)

| 학습 조건 | 상태 | training seed 수 | P95 TRE (mm) | 전체 시간 (s) |
|---|---|---|---|---|
| DL-HMC finetune | validation selected | 3 | 7.947 | 1.427 |
| DL-HMC staged scratch | validation selected | 1 | 7.659 | 1.426 |
| DL-HMC++ finetune | budget-limited validation selected | 1 | 2.274 | 1.250 |
| DL-HMC++ finetune | validation selected | 2 | 2.130 | 1.250 |

고정 시간차에서 출력 변화가 0.1 이하인 조건은 weak motion response로 표시했습니다. Large-motion validation에서 identity 대비 P95 TRE가 5% 이상 감소한 조건을 비교 요약에 포함했습니다. 마지막 600 step에서도 validation P95가 크게 줄어든 조건에는 budget-limited 표시를 유지했습니다.

- DL-HMC finetune의 전체 처리 시간은 frozen의 2.13배였으며 PCI backprojection 중앙값은 0.795초였습니다. P95 TRE 차이는 비교 모델에서 frozen을 뺐을 때 +6.585 mm였습니다.
- DL-HMC staged scratch의 전체 처리 시간은 frozen의 2.13배였으며 PCI backprojection 중앙값은 0.795초였습니다. P95 TRE 차이는 비교 모델에서 frozen을 뺐을 때 +6.297 mm였습니다.
- DL-HMC++ finetune의 전체 처리 시간은 frozen의 1.87배였으며 PCI backprojection 중앙값은 0.795초였습니다. P95 TRE 차이는 비교 모델에서 frozen을 뺐을 때 +0.912 mm였습니다.
- DL-HMC++ finetune의 전체 처리 시간은 frozen의 1.87배였으며 PCI backprojection 중앙값은 0.795초였습니다. P95 TRE 차이는 비교 모델에서 frozen을 뺐을 때 +0.768 mm였습니다.

## 시간과 메모리

전체 시간은 sparse native 관측 읽기, 관측 reference 구성, PCI 또는 재구성 및 pose 추정을 포함합니다. DL 기준법은 batch 8 전체 처리 시간과 batch 1 프레임 지연 시간을 각각 측정합니다. 중간 PCI cache 읽기는 별도로 기록합니다. PCI와 DL warm 단계는 acquisition별 세 번 반복했습니다. 기존 conventional 결과는 동일 GPU 0에서 수행한 acquisition별 1회 실행입니다. Torch allocator peak와 샘플링한 전체 GPU 사용량을 각각 기록합니다.

| 방법 | PCI 중앙값 (s) | Warm P95 중앙값 (s) | GPU 관측 peak (MiB) | Torch allocator peak (MiB) |
|---|---|---|---|---|
| Frozen | — | 0.695 | 1280 | 61 |
| exact_sparse | — | — | 3968 | — |
| DL-HMC_finetune_184111_best | 0.795 | 1.455 | 4186 | 142 |
| DL-HMC_finetune_184113_best | 0.795 | 1.437 | 4186 | 142 |
| DL-HMC_finetune_184117_best | 0.795 | 1.435 | 4186 | 142 |
| DL-HMC++_finetune_184113_best | 0.795 | 1.260 | 4186 | 156 |
| DL-HMC++_finetune_184117_best | 0.795 | 1.259 | 4186 | 156 |
| DL-HMC_scratch_staged_184111_best | 0.795 | 1.447 | 4186 | 142 |
| OSEM + NCC | — | — | 5082 | — |
| MAC + Tree | — | — | 5082 | — |
| Observed bridge | — | — | 5082 | — |
| Park fixed MI | — | — | 5082 | — |

## 실패 조건과 일반화

Combined에서 frozen의 sequence P95가 가장 높은 trajectory는 sudden였고 중앙값은 1.773 mm였습니다. Transition P95, 정지 jitter와 terminal error, 프레임 내 잔차, 5 mm 이상 움직임의 추정 크기 편향을 acquisition 단위로 기록했습니다.

| BrainWeb | Background | n | Frozen P95 TRE (mm) | TRE ≤1 mm |
|---|---|---|---|---|
| 04 | combined | 8 | 1.380 | 70.3% |
| 04 | true | 8 | 0.814 | 97.5% |
| 18 | combined | 8 | 1.195 | 80.5% |
| 18 | true | 8 | 1.032 | 94.1% |
| 20 | combined | 8 | 1.542 | 50.0% |
| 20 | true | 8 | 1.425 | 74.6% |

| Background | Trajectory | Frozen P95 (mm) | OSEM + NCC P95 (mm) | DL-HMC++ fine-tuned P95 (mm) |
|---|---|---|---|---|
| true | stationary | 0.540 | 1.348 | 0.541 |
| true | sudden | 1.218 | 1.325 | 2.600 |
| true | gradual | 1.300 | 1.147 | 2.942 |
| true | complex | 0.842 | 1.266 | 1.947 |
| combined | stationary | 0.776 | 1.521 | 0.606 |
| combined | sudden | 1.773 | 1.757 | 2.582 |
| combined | gradual | 1.712 | 1.933 | 2.784 |
| combined | complex | 1.300 | 1.464 | 2.108 |

Combined Stationary에서는 DL-HMC++ fine-tuning의 P95가 더 낮았고, Combined Sudden에서는 OSEM+NCC가 근소하게 앞섰습니다. Unseen BrainWeb 20은 BrainWeb 18보다 두 background 조건 모두에서 frozen 오차가 높았습니다.

Sudden recovery는 마지막 transition frame 이후 TRE ≤1 mm가 두 frame 연속 유지되는 첫 시점으로 정의했습니다. 관측 종료까지 회복되지 않은 경우의 비율을 따로 기록했습니다. 작은 회전은 GT 회전 0.15–1° 및 GT 이동 ≤0.3 mm인 frame에서 실제 회전 방향으로 0.15° 이상 추정한 비율입니다. 300k/s가 유일한 confirmation true rate이며 frame의 관측 prompt 수를 함께 기록했습니다.

Paired delta는 같은 acquisition별 frozen 값에서 comparator 값을 뺀 값입니다. 여러 training seed를 묶은 행은 acquisition 안에서 seed 중앙값을 계산한 후 쌍을 구성합니다. Subject 단위 bootstrap은 같은 subject의 trajectory와 Poisson seed를 함께 재표본화합니다. 독립 subject가 세 명이므로 구간은 기술 통계로 해석합니다.

## 기존 ablation

Direction separation, antisymmetric head, pose bank 크기, background replay, extended range 및 pooling 해상도는 각 pilot의 동일 관측 조건과 ROI로 비교했습니다.

| 구성 | 비교 조건 | 모델별 중앙값 (mm) |
|---|---|---|
| direction objective | Pilot 4 matched 300k/s held-out pairs | A0 4.966, A1 3.573 |
| antisymmetric pose head | Pilot 4 matched 300k/s held-out pairs | A3_fixed 2.956, A4_fixed 2.840 |
| training pose bank | Pilot 4 matched 300k/s held-out pairs | A4_fixed 2.840, A5_fixed 2.887, A6_fixed 2.776 |
| pooling resolution | Pilot 4 matched native draws | coarse 1.441, intermediate 1.635, fine 2.214 |
| background training with replay | Pilot 5 archived Complex combined | B0_tuned 2.442, B4_replay 1.180 |
| background training with replay | Pilot 5 archived Complex true | B0_tuned 0.772, B4_replay 0.893 |
| relative motion range | Pilot 6 development Sudden and Gradual gain | matched_steps -0.073, extended_range 0.660 |

각 matched 실험에서 direction separation과 background replay가 P95 TRE를 줄였고, range extension은 Sudden·Gradual의 오차를 줄였습니다. Antisymmetric head에 따른 P95 차이는 작았고, pose bank 확대의 개선은 단조롭지 않았습니다. 해상도 비교에서는 coarse pooling의 P95가 가장 낮았습니다.

## 다음 validation

독립 simulation에서 관측 reference를 사용한 결과는 frozen pose estimator를 motion-compensated reconstruction 평가에 연결할 근거를 제공합니다. 실제 보정 영상 개선, attenuation 및 CT 정합, 임상 데이터 일반화는 후속 검증 항목입니다.

동결 패키지 48건 재실행의 acquisition P95 TRE 최대 절대 차이는 0.000000 mm였습니다.

DL checkpoint 30개에서 batch 1과 batch 8의 최대 관측 차이는 0.0061 mm와 0.0086°였습니다. 허용 오차를 넘는 조건은 batch 1로 평가하도록 지정했습니다. [Batch equivalence](results/dl_batched_equivalence.csv)

## 결과 파일

[구현 감사](baseline_implementation_audit.md) · [획득별 결과](results/acquisition_level_results.csv) · [Paired 비교](results/paired_effect_sizes.csv) · [시간](results/runtime_breakdown.csv) · [메모리](results/memory_comparison.csv)

- [01_method_tre](results/figures/01_method_tre.png)
- [02_trajectory](results/figures/02_trajectory.png)
- [03_accuracy_runtime](results/figures/03_accuracy_runtime.png)
- [04_cost_breakdown](results/figures/04_cost_breakdown.png)
- [05_subject](results/figures/05_subject.png)
- [06_background](results/figures/06_background.png)
- [07_magnitude](results/figures/07_magnitude.png)
- [08_ablation](results/figures/08_ablation.png)
