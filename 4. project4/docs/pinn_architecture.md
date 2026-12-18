# PINN Architecture & Training Specification

> 본 문서는 평가 항목 **PINN 구현 (30%)** 및 **물리적 분석 (20%)** 에서 Rubric A를 확보하기 위한 모델·학습 설계 명세.

---

## 1. 네트워크 아키텍처

| 항목 | 값 | 근거 |
|---|---|---|
| 입력 차원 | 2 (x, y) | 2D 정상 유동 |
| 출력 차원 | 3 (u, v, p) | 속도장 + 압력장 동시 회귀 |
| 은닉층 | 5 layers × 64 neurons | Raissi(2019) baseline. 과적합 여유 + autograd 2차 미분 안정. |
| 활성함수 | tanh | 2차 미분이 연속·smooth하여 PDE 잔차 계산에 적합 (ReLU 부적합) |
| 가중치 초기화 | Xavier (`torch.nn.init.xavier_normal_`) | tanh 표준 초기화 |
| Bias | True | 채널 경계에서 비대칭 회복 |
| Skip connection | 없음 (1차 시도), 필요 시 residual block 추가 |

선택 사항(성능 부족 시): **Fourier feature embedding**으로 입력을 $[\sin(2\pi B x), \cos(2\pi B x)]$로 변환 → high-frequency 학습 가속.

---

## 2. 손실함수 (총 4개 항 합산)

```
L_total = λ_c * MSE(r_continuity)
        + λ_m * (MSE(r_momentum_x) + MSE(r_momentum_y))
        + λ_bc * MSE(r_boundary)
        + λ_p * MSE(r_pressure_anchor)
```

### 2.1 가중치 스케줄

| Phase | epoch | λ_c | λ_m | λ_bc | λ_p | 비고 |
|---|---|---|---|---|---|---|
| Warm-up | 0–2,000 | 1 | 1 | 100 | 10 | 경계 우선 학습 |
| Main   | 2,000–30,000 | 1 | 1 | 10 | 1 | 균형 학습 |
| Refine | 30,000–50,000 | 1 | 1 | 10 | 1 | L-BFGS finetune |

### 2.2 Ablation (Rubric A "물리적 분석" 핵심)
- $\lambda_c \in \{0.1, 1.0, 10\}$ 세 가지 실험 → divergence 위반도 vs epoch 그래프 비교.
- $\lambda_{bc} \in \{1, 10, 100\}$ → BC 수렴 vs PDE 수렴 trade-off.

---

## 3. 옵티마이저

| Phase | Optimizer | Learning rate | Iterations |
|---|---|---|---|
| 1 | Adam | 1e-3 → 1e-4 (ReduceLROnPlateau, patience=2000) | 30,000 |
| 2 | L-BFGS | line search Wolfe | 20,000 (또는 ftol 도달 시 종료) |

L-BFGS는 PINN 마지막 정밀 수렴에 표준 (Raissi 2019, Wang 2021).

---

## 4. 샘플링 전략

### 4.1 Collocation 점 (PDE 잔차 평가용)
- 방법: **Latin Hypercube Sampling** (`scipy.stats.qmc.LatinHypercube`)
- 개수: $N_f = 10{,}000$ (Poiseuille / Couette 공통)
- 도메인: $x \in [0, 1]$, $y \in [-1, 1]$ (Poiseuille) / $[0, 1]$ (Couette)
- 재샘플링 주기: 5,000 epoch마다 (∵ overfitting on fixed cloud 방지)

### 4.2 경계 점
| 벽 | 개수 | 조건 |
|---|---|---|
| 상벽 y=+h | 100 | u=0, v=0 (Poiseuille) / u=U_w, v=0 (Couette) |
| 하벽 y=-h or 0 | 100 | u=0, v=0 |
| 입구 x=0 | 100 | v=0 (fully developed) |
| 출구 x=L | 100 | v=0 |

### 4.3 압력 앵커
- 1점: (x=0.5, y=0) → p_exact 값 부여 → 압력의 상수 자유도 제거.

---

## 5. 하이퍼파라미터 표

| 항목 | 값 |
|---|---|
| 배치 (full-batch) | $N_f + N_b + 1$ |
| Random seed | 42 |
| Device | CUDA (Colab T4) / CPU fallback |
| Dtype | float32 (float64 옵션) |
| Logging 주기 | 100 epoch (loss, L2, div) |
| Checkpoint 주기 | 5,000 epoch |
| Total epoch budget | 50,000 |
| 학습 시간 (예상) | Adam 30k ≈ 15 min, L-BFGS ≈ 10 min on T4 |

---

## 6. 모니터링 메트릭 (학습 중 실시간)

1. **Total loss** (log scale)
2. **Component losses**: L_c, L_m, L_bc, L_p
3. **Validation L2**: u, v, p 각각 (해석해 비교)
4. **Mean |∇·V|** (검증 grid에서 평균 발산)
5. **Wall-clock time**

모든 메트릭은 `results/{case}/training_log.csv`로 저장.

---

## 7. 재현성 보증

- `torch.manual_seed(42)`, `np.random.seed(42)`, `torch.cuda.manual_seed_all(42)`
- `torch.use_deterministic_algorithms(True)` (CuDNN benchmark off)
- 모든 학습 run은 `results/{case}/config.yaml`에 하이퍼파라미터 스냅샷 저장.
- 그림은 `make_figures.py` 한 번 실행으로 보고서 figure 전부 재생성.

---

## 8. 코드 구조 (모듈 단위)

```python
# src/pinn_model.py
class PINN(nn.Module):
    def __init__(self, layers=[2, 64, 64, 64, 64, 64, 3]):
        ...
    def forward(self, x, y):
        return u, v, p

# src/losses.py
def pde_residuals(model, x, y, Re):
    # uses torch.autograd.grad
    return r_c, r_m1, r_m2

def bc_residuals(model, bc_points, case):
    return r_bc

# src/sampling.py
def lhs_collocation(n, bounds): ...
def boundary_points(n_per_wall, case): ...

# src/train.py
def train(model, cfg):
    # Adam phase → L-BFGS phase
    # logs to CSV, saves checkpoints

# src/metrics.py
def l2_relative(pred, exact): ...
def mean_divergence(model, grid): ...

# src/visualize.py
def plot_loss_curves(...)
def plot_field_comparison(...)
def plot_divergence_trend(...)
```
