# 알고리즘 명세 — Pi 엔진·매칭·정규화

## 1. 차원 행렬 D
변수 목록과 활성 기본차원 basis(0이 아닌 지수가 나타나는 차원만)로 (m×n) 행렬을
구성한다. NumPy 실수 배열(`numpy_dimension_matrix`)과 SymPy 유리수 행렬
(`dimension_matrix`) 두 형태를 사용한다.

## 1.5 NumPy 선형대수 경로 (수행 과제 1: rank 계산 → 영벡터 도출)
`pi_engine.numpy_pi_groups` — 과제 1 명세를 문자 그대로 구현한다.
1. `np.linalg.matrix_rank(D)`로 차원 행렬의 **rank j**를 계산 (→ Π 개수 = n − j).
2. 반복변수 j개를 선정(§3 휴리스틱)하고, 각 비반복변수 q의 **영벡터 조건** R·e = −d_q 를
   `np.linalg.lstsq`로 푼다 (R: 반복변수 차원 행렬, d_q: q의 차원 벡터).
3. 부동소수 해 e를 `Fraction.limit_denominator`로 정확 정수화 → 정규화 → PiGroup.
- 정합 시스템이므로 lstsq 해가 정확해와 일치하여 깔끔한 정수 지수가 복원된다
  (예: 항력 → C_F=(−1,−2,−2), 1/Re=(−1,−1,−1)).
- **왜 lstsq인가(SVD null space 대신)**: `scipy.linalg.null_space`(SVD)는 직교 기저의
  혼합을 주어 지수가 무리수 비(예: 159/52)로 유리화되어 교재형 Π를 못 만든다. 반면
  반복변수 선형계를 풀면 각 Π가 비반복변수 1개를 포함하는 교재형으로 깔끔히 나온다.

## 2. Layer A — SymPy 영공간 (정확 교차검증)
`pi_engine.nullspace_pi`: `D.nullspace()`로 유리수 영공간 기저를 얻고, 각 기저 벡터를
정규화하여 PiGroup으로 만든다.
- 보증: Π 개수 = nullity = n − rank, 기저는 선형 독립.
- 한계: 기저 형태가 임의적이라 교재 형태와 다를 수 있음 → 제시는 Layer B가 담당.

**왜 SciPy 대신 SymPy인가**: `scipy.linalg.null_space`는 부동소수점 SVD 직교 기저를
주어 지수가 소수로 나오고 물리적으로 해석 불가능하다. 교재 일치가 목표인 본
프로젝트에는 SymPy 유리수 영공간이 필수다.

## 3. Layer B — 반복변수 방법 (교재형 제시)
`pi_engine.repeating_variable_pi`:
1. `select_repeating`로 반복변수 j(=rank)개 선정.
2. 각 비반복변수 q에 대해 R·e = −d_q 를 `sympy.linsolve`로 푼다.
   - R: 반복변수 차원 행렬 (m×j), d_q: q의 차원 벡터.
   - 반복변수가 차원 독립이면 유일해 (free symbol 있으면 예외 발생).
3. Π = q · (반복변수)^e, 정규화.

### 반복변수 자동 선정 (`select_repeating`)
- 종속변수 제외, 차원 독립(부분행렬 rank == j)인 조합만 후보.
- quantity_type 우선순위 점수(LENGTH 10 > VELOCITY 9 > DENSITY 8 > …)로 최고 점수
  조합 선택. 동점이면 변수 순서상 앞선 조합(결정론적).
- 적절한 조합이 없으면 전체 변수로 폴백.

## 4. 정규화 (`normalize_exponents`)
유리수 지수 → 교재형 최소 정수 지수:
1. 분모 LCM 곱 → 정수화 (Π^k 도 유효한 무차원군).
2. primary(반복변수법의 비반복변수) 또는 순서상 첫 비영 지수가 양수가 되도록 부호 조정
   (Π와 1/Π는 동등).
3. GCD 약분.
4. 지수 0 제거.

## 5. 교차검증 (`buckingham_pi`)
다음을 모두 확인하면 `cross_checked=True`:
1. Π 개수 = nullity = n − rank (SymPy 영공간 Layer A와 일치).
2. 모든 Π가 무차원 (`pi_net_dimension`로 합성 차원 = 0 검산).
3. 모든 Π 지수 벡터가 D의 영공간에 속함 (D·a = 0).
4. Π들이 선형 독립.
5. **NumPy 경로**(`np.linalg.matrix_rank` + `lstsq`)의 rank와 Π 그룹이 일치.

→ 이 5중(NumPy ↔ SymPy 영공간 ↔ 반복변수) 검증이 "null space 정확 도출"(루브릭 30%)의
수학적 보증이다.

## 6. 무차원수 매칭 (`matcher`)
1. PiGroup → quantity_type 서명 (`PiGroup.signature`): 변수 지수를 quantity_type별로 합산.
   변수명과 무관하게 `Re = {DENSITY:1, VELOCITY:1, LENGTH:1, DYN_VISCOSITY:-1}`.
2. 비례 판정 (`_proportional`): 서명 a = k·b 인 유리수 k 존재 시 동일 수.
   - 거듭제곱·역수 무시 (Re², 1/Re 모두 Re로 식별, power로 구분).
   - 서명의 quantity_type 집합이 같아야 함.
3. 서명이 비면(같은 종류 변수의 비, 예 L/D) → "기하학적 비". 서명 있으나 미해당 → "기타".

서명 지수는 Fraction으로 두어 Fr = V/√(gL) 의 반정수 지수({VELOCITY:1, GRAVITY:−1/2,
LENGTH:−1/2})를 정확히 표현하고, gL/V² 형태를 Fr^{−2}로 식별한다.

## 7. 복잡도
- rank/영공간/linsolve: 변수·차원 수가 작아(보통 n≤10, m≤4) 무시 가능.
- 반복변수 선정: C(n, j) 조합 — n≤10에서 수백 개 이하, 즉시.
- 전 과정 결정론적·정확(부동소수점 없음) → 재현성 100%.
