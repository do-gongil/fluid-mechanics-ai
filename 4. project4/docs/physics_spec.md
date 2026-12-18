# Physics Specification — 2D Steady Incompressible Navier-Stokes

> White, *Fluid Mechanics*, 9th Edition, **Chapter 4** 기준.
> 본 문서는 PINN 구현이 참조하는 단일 진실 소스(single source of truth)이다.
> 모든 수식은 교재의 절(§) 번호와 직접 대응시킨다.

---

## 1. 지배방정식 (Governing Equations)

### 1.1 연속방정식 (Continuity, White §4.2)

2D 비압축성 정상유동에서

$$
\nabla \cdot \mathbf{V} = \frac{\partial u}{\partial x} + \frac{\partial v}{\partial y} = 0
\tag{C}
$$

### 1.2 Navier-Stokes 방정식 (White §4.3)

비압축성·뉴턴 유체·정상유동·일정 점성 가정에서 Cauchy 운동량식이 N-S로 환원된다.

x-방향:
$$
\rho\!\left(u\frac{\partial u}{\partial x} + v\frac{\partial u}{\partial y}\right)
= -\frac{\partial p}{\partial x} + \mu\!\left(\frac{\partial^2 u}{\partial x^2}+\frac{\partial^2 u}{\partial y^2}\right)
\tag{M1}
$$

y-방향:
$$
\rho\!\left(u\frac{\partial v}{\partial x} + v\frac{\partial v}{\partial y}\right)
= -\frac{\partial p}{\partial y} + \mu\!\left(\frac{\partial^2 v}{\partial x^2}+\frac{\partial^2 v}{\partial y^2}\right)
\tag{M2}
$$

체적력(중력)은 압력에 흡수(피에조메트릭 압력)하여 무시한다.

---

## 2. 무차원화 (Non-dimensionalization)

특성 길이 $h$ (절반 채널 폭), 특성 속도 $U_c$, 압력 $\rho U_c^2$로 무차원화:

$$
x^* = \frac{x}{h},\quad y^* = \frac{y}{h},\quad u^* = \frac{u}{U_c},\quad v^* = \frac{v}{U_c},\quad p^* = \frac{p}{\rho U_c^2},\quad
\text{Re} = \frac{\rho U_c h}{\mu}
$$

→ 무차원 N-S (※ 이하 별표 생략):

$$
u u_x + v u_y = -p_x + \tfrac{1}{\text{Re}}(u_{xx}+u_{yy})
$$
$$
u v_x + v v_y = -p_y + \tfrac{1}{\text{Re}}(v_{xx}+v_{yy})
$$
$$
u_x + v_y = 0
$$

**선정 사례에서의 Re**: Poiseuille Re = 100, Couette Re = 100 (저-Re 정상 가정 검증 용이).

---

## 3. 케이스 정의 및 해석해 (White §4.10)

### 3.1 Case A — Plane Poiseuille Flow (1차 선택)

**문제**: 무한히 긴 평행 평판 사이, 일정한 음의 압력구배 $\partial p/\partial x = -G < 0$로 구동되는 정상 점성 유동.

**도메인**: $x \in [0, L]$, $y \in [-h, h]$ (또는 $[0, 2h]$).

**경계조건 (no-slip, White §4.6)**:
- $u(x, \pm h) = 0$
- $v(x, \pm h) = 0$
- 입출구는 fully-developed: $v(x, y) = 0$ for all $x$

**해석해**:
$$
u(y) = \frac{G h^2}{2\mu}\!\left[1 - \left(\frac{y}{h}\right)^2\right],\quad v(y)=0,\quad p(x)=p_0 - G x
$$

- 최대속도 $U_{\max} = \dfrac{Gh^2}{2\mu}$, 평균속도 $\bar U = \tfrac{2}{3}U_{\max}$.
- 무차원: $U_c \equiv U_{\max}$로 두면 $u^*(y^*) = 1 - y^{*2}$, $p^*_x = -\frac{2}{\text{Re}}$.

### 3.2 Case B — Couette Flow (2차 선택, 비교군)

**문제**: 하부 평판 정지, 상부 평판이 $U_w$로 등속 운동하는 평행 평판 사이의 정상 점성 유동, 압력구배 0.

**도메인**: $x \in [0, L]$, $y \in [0, h]$.

**경계조건**:
- $u(x, 0) = 0$, $u(x, h) = U_w$
- $v(x, 0) = v(x, h) = 0$
- 입출구 fully-developed

**해석해**:
$$
u(y) = U_w\,\frac{y}{h},\quad v(y) = 0,\quad p = \text{const}
$$

- 무차원: $U_c \equiv U_w$로 두면 $u^*(y^*) = y^*$.

### 3.3 해석해 활용
- `src/analytic.py` 모듈에 `poiseuille_exact(x, y, Re)`, `couette_exact(x, y)` 구현.
- 검증용 grid는 $N_x \times N_y = 50 \times 50$, $x \in [0, 1]$, $y \in [-1, 1]$.

---

## 4. PINN 손실함수 설계

### 4.1 신경망 표현
$$
\hat{u}(x, y),\ \hat{v}(x, y),\ \hat{p}(x, y) = \mathcal{N}_\theta(x, y)
$$

3-output 또는 separate-head FCN. 활성함수 tanh (smooth 2차 미분 보장).

### 4.2 잔차 정의

**PDE 잔차**:
$$
r_c = u_x + v_y \quad\text{(continuity)}
$$
$$
r_{m1} = u u_x + v u_y + p_x - \tfrac{1}{\text{Re}}(u_{xx}+u_{yy})
$$
$$
r_{m2} = u v_x + v v_y + p_y - \tfrac{1}{\text{Re}}(v_{xx}+v_{yy})
$$

모든 편미분은 `torch.autograd.grad`로 계산 (자동미분).

**경계 잔차** (Case A 예시):
$$
r_{bc,u} = \hat u(x,\pm h),\quad r_{bc,v} = \hat v(x,\pm h)
$$

입출구 압력 기준점(pressure anchor) 1개 — 압력의 상수 자유도 제거:
$$
r_{p_{anchor}} = \hat p(x_0, y_0) - p_{\text{exact}}(x_0, y_0)
$$

### 4.3 총 손실
$$
\mathcal{L} = \lambda_c\,\overline{r_c^2} + \lambda_m(\overline{r_{m1}^2}+\overline{r_{m2}^2}) + \lambda_{bc}\,\overline{r_{bc}^2} + \lambda_p\,r_{p_{anchor}}^2
$$

초기 가중치: $\lambda_c = \lambda_m = 1$, $\lambda_{bc} = 10$, $\lambda_p = 1$.
**Rubric A 분석용 ablation**: $\lambda_c$를 {0.1, 1, 10}로 바꿔 divergence 위반도 변화 측정.

### 4.4 Collocation 샘플링
- 내부 PDE 잔차: $N_f = 10{,}000$ (Latin Hypercube Sampling).
- 경계 점: $N_b = 400$ (각 벽 100점 × 4벽).
- 압력 앵커: 1개 점 ($x = L/2, y = 0$).
- 재샘플링: 5,000 epoch마다 1회 (resampling helps convergence).

---

## 5. 검증 메트릭 (Rubric A 핵심)

### 5.1 정확도 검증 (목표 < 5%, 본 프로젝트 목표 < 1%)
검증 grid $(x_i, y_j)$에서

$$
\text{L2}_u = \frac{\sqrt{\sum (u_{\text{pred}} - u_{\text{exact}})^2}}{\sqrt{\sum u_{\text{exact}}^2}}\times 100\,(\%)
$$

u, v, p 각각 별도 보고. v의 분모가 0인 케이스(Poiseuille)는 절대 L2로 변경.

### 5.2 물리 법칙 준수 (Rubric A "물리적 분석")
- $\|\nabla \cdot \mathbf{V}\|_2$를 검증 grid에서 epoch마다 계산.
- 100 epoch 단위로 log → 학습 진행에 따른 감소 곡선 plot.
- $\lambda_c$ 변화에 따른 수렴도 비교 (ablation).

### 5.3 수렴 판정
- 총 loss < $10^{-4}$ 또는 50,000 epoch 도달 시 종료.
- early stopping patience 5,000 epoch.

---

## 6. 참고 — 교재 절 매핑

| 본 문서 절 | White 9판 절 | 주제 |
|---|---|---|
| §1.1 | §4.2 | 연속방정식의 미분형 |
| §1.2 | §4.3 | 선형운동량 방정식의 미분형 (N-S) |
| §3 | §4.6 | 경계조건 (no-slip) |
| §3.1, §3.2 | §4.10 | Couette/Poiseuille 해석해 |
| §2 | §5장 | 무차원화 (선행 챕터 활용) |
