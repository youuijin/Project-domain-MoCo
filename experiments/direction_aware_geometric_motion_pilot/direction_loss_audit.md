# Direction separation implementation audit

Pilot 2의 [실제 구현](../motion_information_preservation_pilot/train.py)은 transformer나 direction classifier를 학습하지 않는다. 64차원 projection latent에서 **물리 축별로 부호 있는 local response**를 만들고, 정규화한 response 행렬의 Gram을 identity로 유도한다.

학습 anchor의 변환을 T라고 하자. 각 축 j에서 양·음 perturbation은 Δⱼ(±h)T이고 h는 0.5 mm-equivalent다. 이동은 ±0.5 mm다. 회전 각도는 반경 70 mm의 등방점 RMS 변위가 0.5 mm가 되는 ±2 asin(h/(2 × 57.155 mm))를 사용한다. Anchor는 기존 학습 split에서만 골랐다. 기본 bank는 기준 pose와 여섯 축의 ± pose 12개다. 기존 development-only 약한 조합의 별도 ± 변위는 supervised pose pair에도 들어간다.

기대 projection에서 pose당 네 independent Poisson observation을 draw한다. 이 local loss에는 nominal 300k, exposure 1초를 고정한다. 네 encoded latent 각각에 L2 normalization을 먼저 적용한 뒤 평균한다. j번째 반응 dⱼ는 양·음 평균의 차이다. 구현에서 반응은 2h로 나누지 않는다. 이 실험에서는 2h가 1 mm-equivalent라서 수치는 같은 scale을 갖는다.

```text
z̄₊ⱼ = mean₄(E(y₊ⱼ) / ||E(y₊ⱼ)||₂)
z̄₋ⱼ = mean₄(E(y₋ⱼ) / ||E(y₋ⱼ)||₂)
dⱼ = z̄₊ⱼ − z̄₋ⱼ
U = [dⱼ / ||dⱼ||₂]ⱼ₌₁…₆
L_dir = ||UᵀU − I₆||²_F / 30 − 0.15 meanⱼ ||dⱼ||²₂
L = SmoothL1_β=0.5(pose, target) + α L_dir
```

정규화된 반응이 0이 아니면 Gram의 대각항은 1이고, 첫 항은 30개 off-diagonal signed cosine의 제곱 평균이다. 따라서 다른 축의 평행·반평행 response가 둘 다 손실을 높인다. 같은 축의 양과 음은 중앙 차분의 두 끝점이며 독립 클래스로 분류하지 않는다. 두 번째 항은 response가 작아지는 상황을 완화한다. 먼저 latent를 단위 길이로 만들므로 raw feature norm 확대만으로 이 두 번째 항을 계속 줄일 수 없다. Canonical 축 간 orthogonality가 arbitrary combined motion의 signed pose accuracy를 보장하지는 않는다. 평가에서는 두 가지를 따로 측정한다.

Pilot 2 기본 계수는 α=0.15다. Pilot 3에서는 0.075/0.15/0.225를 비교하고 검증 moving P95 TRE의 seed 중앙값으로 계수를 고정한다. [학습 코드](learn.py)는 head의 pose 손실과 α를 곱한 방향 손실 각각에 대해 같은 encoder parameter의 gradient L2 norm을 기록한다. 실제 optimizer에서는 gradient를 합친 후 전체 norm을 5로 clip한다. 이 값은 inference 중에 계산되지 않는다. Matched objective 비교의 main pair resampling과 local objective resampling에는 별도 generator를 사용했다. 이를 통해 auxiliary draw 개수에 따른 main Poisson stream의 차이를 제거했다.

Noise-aware 대조 A4는 동일한 중앙 response를 사용한다. 각 pose의 네 latent에 대해 pose 내 residual variance를 구하고, 13개 pose를 합친 diagonal variance를 70% 유지하면서 30%를 전체 channel 평균으로 수축한다. 10⁻⁵를 더한 뒤 response를 channel별로 whiten한다. 손실은 −log det(I + 0.1 JᵀJ)/6이다. 이 empirical local response는 exact Poisson Fisher와 다른 추정량이다.

A2에는 motion-balanced supervision을 그대로 두고 이전 contrastive term을 추가한다. 동일 pose의 independent positive view를 한 번 더 생성하고 온도 0.13에서 양방향 cross-entropy를 평균한 뒤 0.25를 곱한다. 같은 pose의 다른 batch occurrence는 negative에서 제외한다. A0와 A1의 차이에는 이전의 unbalanced sampler를 균형 sampler와 development weak pair로 바꾼 효과가 포함된다. A1, A2, A3, A4의 pose sampler와 학습 step은 같다.

세 seed의 검증 moving P95 TRE는 계수 0.075/0.15/0.225에서 1.101/0.889/0.906 mm로 0.15를 선택했다. 각 seed 6개 학습 시점에서 가중된 방향/pose gradient norm 비율의 중앙값은 각각 0.305/0.573/0.659였다. 동일 R1 encoder의 A4에서 noise-aware term 비율은 2.585였다. 이 비율은 gradient가 pose loss와 얼마나 정렬됐는지 나타내지 않는다. 최약 경험 정보는 A4가 더 높았고, 300k BrainWeb의 회전 방향 cosine과 moving P95 TRE는 A3가 더 좋았다.

[Seed별 gradient 결과](results/gradient_contributions.csv) · [계수 선택](results/objective_selection.json) · [방향 결과](results/direction_confusion.csv)
