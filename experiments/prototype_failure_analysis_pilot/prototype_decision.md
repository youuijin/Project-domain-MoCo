# Recommended prototype

**선정 extended_range_184113 + R0.** 독립 평가 관측을 열기 전에 checkpoint **extended_range_184113**, policy, 허용 저하와 개선 기준을 고정했습니다.

| Candidate | Policy | Sudden/Gradual gain | vs. step control | Complex loss | Stationary loss | Small rotation loss | Frame P95 (ms) | Pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B4_replay | R0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 3.262 | False |
| matched_steps_184113 | R0 | -0.073 | -0.073 | -0.002 | 0.005 | -0.008 | 4.752 | False |
| extended_range_184113 | R0 | 0.660 | 0.733 | -0.130 | 0.001 | -0.010 | 4.922 | True |
| B4_replay | R5 | 0.002 | 0.002 | 0.070 | 0.000 | 0.000 | 8.021 | False |

## 구현과 운용

13,824-cell physical sum pooling, shared 64-dimensional direction-aware encoder와 antisymmetric SE(3) exponential head를 사용합니다. 초기 checkpoint는 2,048-pose independent-Poisson 학습에서 시작한 Pilot 5 구성입니다. Range-adjusted arm은 새 training anchors·큰 상대 변환을 추가한 800 steps이며 기존 sampling matched-step control을 같은 예산으로 실행했습니다. 선택·보류 결과는 위 표와 [후보 기록](results/selected_mitigation.csv)에 있습니다.

배포 정책은 **R0**입니다. 저장된 1초 sparse prompt frame과 scanner lookup을 사용해 latent를 인코딩하고 관측 reference와 상대 pose를 계산합니다. 배포 입력은 관측 prompt이며 patient-specific fitting과 중간 영상 처리가 없는 경로입니다. [배포 entry point](deploy.py)와 [freeze package](results/checkpoints/final)를 재사용할 수 있습니다.

배포 입력 NPZ에는 정렬된 native LOR의 indices, 정수 counts, frame 경계를 가리키는 offsets가 들어갑니다. 출력 relative_transform의 각 행렬은 첫 관측 reference에서 해당 moving frame으로의 변환입니다. Brain 환경에서 deploy 모듈에 package, observation, output 경로를 넘기는 방식으로 독립 실행합니다.

Independent acquisition에서의 batch-1 latency 중앙값은 **3.414 ms**, acquisition별 P95의 중앙값은 **4.227 ms**였습니다. 10 ms 목표와 비교하는 값은 sparse frame 처리 시간입니다. 저장 관측의 공통 loading과 모델 cold start는 별도로 기록했습니다. Stationary의 인접 출력 jitter 중앙값은 원래 replay **0.401 mm**, 선택 후보 **0.409 mm**였습니다. Independent combined 오차는 Sudden **1.773 mm**, Gradual **1.712 mm**, Complex **1.300 mm**입니다. 원래 replay 대비 개선값은 각각 **0.241**, **1.295**, **0.140 mm**입니다.

검증 범위는 Vision 600 non-TOF, BrainWeb 04·18·20, 1초 frame, 300k true/s 부근과 제어된 10% random/20% scatter입니다. Clinical generalization, attenuation-aware correction 및 CT-referenced correction은 아직 검증하지 않았습니다.
