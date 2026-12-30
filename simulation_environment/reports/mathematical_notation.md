# PET 시뮬레이션 공통 표기

| 기호 | 정의 |
|---|---|
| \(N_x,N_y,N_z\) | 영상 배열 shape. 실제 \((160,160,160)\) |
| \(\Delta=(\Delta x,\Delta y,\Delta z)\) | Voxel 간격. 실제 \((2,2,2)\) mm |
| \(L=N\odot\Delta\) | Voxel edge-to-edge FOV. \((320,320,320)\) mm |
| \(o\) | 첫 voxel의 중심. 실제 \((-159,-159,-159)\) mm |
| \(c_{\mathrm{grid}},c_{\mathrm{rot}}\) | 영상 격자 중심, rigid rotation pivot. 둘 다 \((0,0,0)\) mm |
| \(x_{\mathrm{ref}},x_\phi\) | 기준 activity image, rigid motion 적용 후 activity image |
| \(\mu_{\mathrm{ref}}\) | 기준 attenuation coefficient image (mm⁻¹). 보존하되 기준 projection에 적용하지 않음 |
| \(P,P^\top\) | PET forward projector와 adjoint. 기하학적 sensitivity는 \(P^\top 1_{\mathrm{valid}}\) |
| \(\phi=(t_x,t_y,t_z,\theta_x,\theta_y,\theta_z)\) | Rigid motion. mm, degree |
| \(T_\phi,W_\phi\) | Reference-to-scanner 동차행렬과 해당 행렬로 영상을 재표본화하는 연산 |
| \(p_{\mathrm{ref}},p_\phi\) | Noise-free line integrals, 각각 \(Px_{\mathrm{ref}}\), \(PW_\phi x_{\mathrm{ref}}\) |
| \(\lambda_\phi,y_\phi\) | 기대 coincidence sinogram, 실현된 Poisson counts |
| \(\alpha\) | Phantom과 frame duration에 대한 count scale |
| \(R_{\mathrm{true}},\Delta t\) | 기준 true coincidence rate 가정 (counts/s), 노출 시간 (s) |
| \(N_{\mathrm{target}},N_{\mathrm{obs}}\) | 기대 기준 합계와 관측 합계. \(N_{\mathrm{target}}=R_{\mathrm{true}}\Delta t\), \(N_{\mathrm{obs}}=\sum_i y_i\) |
| \(C\) | Projection-domain compression operator |
| \(M_\phi\) | 향후 평가할 projection-domain motion operator |
| \(J_p\) | 향후 평가할 projection-domain motion Jacobian |

## 영상과 움직임

배열 접근은 `x[ix, iy, iz]`이며 물리 좌표는 \(r=o+\Delta\odot(i_x,i_y,i_z)\)다. NIfTI는 RAS+ mm를 쓰고 scanner에 같은 수치 좌표를 적용한다. 축의 양의 방향은 X=Right, Y=Anterior, Z=Superior이다. BrainWeb 원본 export의 RPS 저장 순서는 NIfTI affine을 이용해 voxel 배열을 RAS로 재정렬했다.

활성 rotation은 오른손 규약이다. SciPy `Rotation.from_euler("xyz", ..., degrees=True)`의 소문자 `xyz`는 고정된 X, Y, Z축에 순서대로 적용하는 extrinsic rotation이며, 열벡터 기준 \(R=R_zR_yR_x\)다. 라이브러리 내부 각도 계산이 radian이어도 공개 pose 값은 degree다.

\[
T_\phi(r)=c_{\mathrm{rot}}+R(r-c_{\mathrm{rot}})+t, \qquad
T_\phi^{-1}(r)=c_{\mathrm{rot}}+R^\top(r-c_{\mathrm{rot}}-t).
\]

\(W_\phi\)는 scanner 격자에서 \(T_\phi^{-1}\) 위치의 reference intensity를 선형 보간하며 범위 밖은 0이다. 앞으로 scanner에서 reference로 LOR를 보정할 때도 endpoint에 \(T_\phi^{-1}\)를 적용한다. Activity centroid는 용적의 물리적 중심이나 rotation pivot과 별도다. [공통 motion 구현](../../motion.py#L11)

## Measurement 및 VRP

\[
x_\phi=W_\phi x_{\mathrm{ref}},\qquad
p_\phi=P x_\phi,\qquad
\alpha=\frac{N_{\mathrm{target}}}{\sum_i p_{\mathrm{ref},i}},\qquad
\lambda_{\phi,i}=\alpha p_{\phi,i},\qquad
y_{\phi,i}\sim\operatorname{Poisson}(\lambda_{\phi,i}).
\]

Poisson 추출은 bin별 독립이다. \(\alpha\)는 phantom과 노출 시간별 reference에서 정하며 다른 pose에도 유지한다. \(Y\in\mathbb R^{N_{\mathrm{view}}\times N_{\mathrm{radial}}\times N_{\mathrm{plane}}}\)이며 현재 shape은 \((399,520,6400)\)이다. 관측 배열은 정수, 저장한 noise-free 배열은 float32다. Vision 600의 399 views는 링당 798개 indexing slot에서 정의한다. 슬롯 중 760개에 물리 결정이 있고, 가상 슬롯을 포함한 LOR의 기대 count는 0이다. Non-TOF에는 \(N_{\mathrm{TOF}}\) 축이 없다.

- View는 angular sampling index이며 중앙 LOR 법선 방위각을 별도 저장한다. Radial은 유향 tangential bin index이며 bin마다 endpoint로 계산한 signed perpendicular distance를 별도 저장한다.
- Plane은 span-1 ring pair다. Signed ring difference는 `end_ring − start_ring`, axial midpoint는 양 endpoint ring의 z 평균이다. 이 수치와 plane index는 서로 다른 변수다.
- \(N_{\mathrm{bin}}=N_{\mathrm{view}}N_{\mathrm{radial}}N_{\mathrm{plane}}\), \(N_{\mathrm{valid}}\)는 기하학적으로 유효한 LOR bins, \(N_{\mathrm{direct}}\)는 same-ring planes, \(N_{\mathrm{oblique}}\)는 cross-ring planes다. [Ring-pair 표](../vision600/reports/ring_pair_planes.csv), [endpoint 좌표 배열](../vision600/reports/detector_and_vrp_coordinates.npz)
