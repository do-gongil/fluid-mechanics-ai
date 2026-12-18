"""Buckingham Pi 정리 엔진 — 무차원군 Π 자동 도출 (루브릭 30%).

Reference: White, *Fluid Mechanics*, 9th Ed., §5.3 (The Pi Theorem)
    n개 변수가 j개의 기본 차원을 포함하면, 변수들의 관계는 (n − j)개의 독립
    무차원군 Π로 표현된다. 여기서 j는 **차원 행렬의 rank**다 (단순히 등장하는
    기본 차원의 개수가 아님 — White가 강조하는 부분).

본 엔진은 두 레이어를 결합한다:
    Layer A (정확 핵)  : 차원 행렬의 유리수 영공간(null space)으로 Π 개수·독립성을
                         수학적으로 보증한다 (nullspace_pi).
    Layer B (교재형 제시): §5.3 반복변수(repeating variables) 방법을 자동화하여
                         교재와 같은 형태의 Π(예: Re = ρVL/μ)를 생성한다
                         (repeating_variable_pi).
공개 API buckingham_pi()는 Layer B 결과를 제시하되 Layer A로 교차검증한다.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import combinations

import numpy as np
import sympy as sp

from dimensions import (
    Dimension,
    QuantityType,
    Variable,
    active_basis,
    dimension_matrix,
)

# 반복변수 선정 우선순위 (White §5.3 휴리스틱: 기하 L · 운동 V · 유체물성 ρ를 선호).
# 점수가 높을수록 반복변수로 선택되기 쉽다 → 압력·힘·점성 등은 비반복변수로 남아
# Π의 분자/분모에 흥미로운 항으로 등장한다.
_REPEATING_SCORE: dict[QuantityType, int] = {
    QuantityType.LENGTH: 10,
    QuantityType.VELOCITY: 9,
    QuantityType.DENSITY: 8,
    QuantityType.ANGULAR_VELOCITY: 7,
    QuantityType.FLOW_RATE: 6,
    QuantityType.GRAVITY: 2,
    QuantityType.SOUND_SPEED: 2,
}
_DEFAULT_SCORE = 1


# ---------------------------------------------------------------------------
# 표시 헬퍼
# ---------------------------------------------------------------------------

_LATEX_SYMBOL: dict[str, str] = {
    "rho": r"\rho", "mu": r"\mu", "nu": r"\nu", "sigma": r"\sigma",
    "eps": r"\epsilon", "epsilon": r"\epsilon", "omega": r"\omega",
    "tau": r"\tau", "theta": r"\theta", "phi": r"\phi", "lambda": r"\lambda",
    "Dp": r"\Delta p", "dp": r"\Delta p", "dP": r"\Delta p", "delp": r"\Delta p",
    "gH": "gH",
}


def latex_symbol(sym: str) -> str:
    """변수 기호를 LaTeX로 (그리스 문자·Δ 처리). 미등록 기호는 그대로 둔다."""
    if sym in _LATEX_SYMBOL:
        return _LATEX_SYMBOL[sym]
    return (
        sym.replace("Δ", r"\Delta ")
        .replace("ρ", r"\rho ").replace("μ", r"\mu ").replace("ν", r"\nu ")
        .replace("σ", r"\sigma ").replace("ε", r"\epsilon ").replace("ω", r"\omega ")
        .strip()
    )


def _sympy_to_fraction(val: sp.Expr) -> Fraction:
    r = sp.Rational(val)
    return Fraction(int(r.p), int(r.q))


# ---------------------------------------------------------------------------
# 지수 정규화
# ---------------------------------------------------------------------------

def normalize_exponents(
    exps: dict[str, Fraction],
    order: Sequence[str],
    primary: str | None = None,
) -> dict[str, int]:
    """유리수 지수를 교재형 최소 정수 지수로 정규화한다.

    1) 분모 LCM을 곱해 정수화 (Π^k 도 유효한 무차원군)
    2) primary(있으면) 또는 order상 첫 비영 지수가 양수가 되도록 전체 부호 조정
       (Π 와 1/Π 는 동등) → 교재 형태(예: Re=ρVL/μ, μ 지수 -1) 유지
    3) GCD로 약분 → 최소 정수 형태
    4) 지수 0인 변수는 제거
    """
    nonzero = {k: v for k, v in exps.items() if v != 0}
    if not nonzero:
        return {}
    lcm = math.lcm(*(v.denominator for v in nonzero.values()))
    ints = {k: int(v * lcm) for k, v in nonzero.items()}

    flip = False
    if primary is not None and ints.get(primary, 0) != 0:
        flip = ints[primary] < 0
    else:
        for k in order:
            if ints.get(k, 0) != 0:
                flip = ints[k] < 0
                break
    if flip:
        ints = {k: -v for k, v in ints.items()}

    g = math.gcd(*(abs(v) for v in ints.values()))
    if g > 1:
        ints = {k: v // g for k, v in ints.items()}
    return ints


# ---------------------------------------------------------------------------
# Π 그룹 / 결과 자료구조
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PiGroup:
    """무차원군 하나. exponents는 (기호, 정수지수) 정렬 튜플 — 해시·비교 가능."""

    exponents: tuple[tuple[str, int], ...]

    @classmethod
    def from_dict(cls, d: dict[str, int]) -> PiGroup:
        return cls(tuple(sorted((k, v) for k, v in d.items() if v != 0)))

    def as_dict(self) -> dict[str, int]:
        return dict(self.exponents)

    def canonical(self) -> tuple[tuple[str, int], ...]:
        """순서 무관 비교용 표준형 (이미 정렬된 튜플)."""
        return self.exponents

    def signature(self, var_by_symbol: dict[str, Variable]) -> tuple[tuple[QuantityType, int], ...]:
        """물리량 종류(quantity_type)별 지수 합 — 무차원수 매칭용 (matcher.py).

        변수명과 무관하게 'DENSITY^1 VELOCITY^1 LENGTH^1 DYN_VISCOSITY^-1' 형태로
        Re를 표현 → 변수명이 달라도 동일 무차원수를 식별할 수 있다.
        """
        acc: dict[QuantityType, int] = {}
        for sym, e in self.exponents:
            qt = var_by_symbol[sym].quantity_type
            acc[qt] = acc.get(qt, 0) + e
        return tuple(sorted(((qt, e) for qt, e in acc.items() if e != 0), key=lambda x: x[0].value))

    def as_latex(self, order: Sequence[str] | None = None) -> str:
        d = self.as_dict()
        syms = list(order) if order else sorted(d)
        num, den = [], []
        for s in syms:
            e = d.get(s, 0)
            if e == 0:
                continue
            term = latex_symbol(s)
            if abs(e) != 1:
                term += f"^{{{abs(e)}}}"
            (num if e > 0 else den).append(term)
        num_s = " ".join(num) if num else "1"
        return rf"\frac{{{num_s}}}{{{' '.join(den)}}}" if den else num_s

    def as_ascii(self, order: Sequence[str] | None = None) -> str:
        d = self.as_dict()
        syms = list(order) if order else sorted(d)
        num, den = [], []
        for s in syms:
            e = d.get(s, 0)
            if e == 0:
                continue
            term = s if abs(e) == 1 else f"{s}^{abs(e)}"
            (num if e > 0 else den).append(term)
        num_s = "*".join(num) if num else "1"
        return f"{num_s} / {'*'.join(den)}" if den else num_s


@dataclass(frozen=True)
class PiResult:
    """Buckingham Pi 도출 결과."""

    variables: tuple[Variable, ...]
    n_vars: int
    rank: int
    n_pi: int
    pi_groups: tuple[PiGroup, ...]
    repeating: tuple[str, ...]
    steps: tuple[str, ...] = ()
    cross_checked: bool = False

    def var_by_symbol(self) -> dict[str, Variable]:
        return {v.symbol: v for v in self.variables}

    def order(self) -> list[str]:
        return [v.symbol for v in self.variables]

    def canonical_set(self) -> frozenset[tuple[tuple[str, int], ...]]:
        """순서 무관 Π 집합 — 검증 비교에 사용."""
        return frozenset(p.canonical() for p in self.pi_groups)


# ---------------------------------------------------------------------------
# 기본 계산
# ---------------------------------------------------------------------------

def rank_and_nullity(variables: Sequence[Variable]) -> tuple[int, int]:
    """차원 행렬의 rank j 와 nullity(=Π 개수 = n − j) 반환 (SymPy 정확)."""
    D = dimension_matrix(variables)
    rank = D.rank()
    return rank, len(variables) - rank


# ---------------------------------------------------------------------------
# NumPy 선형대수 경로 (수행 과제 1: 차원행렬 rank 계산 → 영벡터 도출)
# ---------------------------------------------------------------------------

def numpy_dimension_matrix(variables: Sequence[Variable], basis: Sequence[str] | None = None) -> np.ndarray:
    """차원 행렬을 NumPy 실수 배열로 구성 (행=기본차원, 열=변수)."""
    if basis is None:
        basis = active_basis(variables)
    return np.array(
        [[float(v.dimension.as_dict()[b]) for v in variables] for b in basis],
        dtype=float,
    )


def numpy_rank_nullity(variables: Sequence[Variable]) -> tuple[int, int]:
    """np.linalg.matrix_rank로 rank 계산 → nullity(=Π 개수) 반환."""
    D = numpy_dimension_matrix(variables)
    rank = int(np.linalg.matrix_rank(D))
    return rank, len(variables) - rank


def numpy_pi_groups(
    variables: Sequence[Variable],
    repeating: Sequence[Variable] | None = None,
) -> list[PiGroup]:
    """NumPy 선형대수로 Π 그룹 도출 (수행 과제 1).

    절차: np.linalg.matrix_rank로 rank를 구하고, 반복변수를 선정한 뒤 각 비반복변수에
    대해 영벡터 조건 R·e = −d_q 를 **np.linalg.lstsq**로 풀어 지수를 도출한다. 부동소수
    해는 Fraction.limit_denominator로 정확 정수화한다(정합 시스템이므로 깔끔히 복원됨).
    """
    variables = list(variables)
    basis = active_basis(variables)
    D = numpy_dimension_matrix(variables, basis)
    rank = int(np.linalg.matrix_rank(D))
    if repeating is None:
        repeating = select_repeating(variables, rank, basis)
    repeating = list(repeating)
    rep_syms = {v.symbol for v in repeating}
    non_repeating = [v for v in variables if v.symbol not in rep_syms]
    order = [v.symbol for v in variables]

    R = numpy_dimension_matrix(repeating, basis)  # m × j
    pis: list[PiGroup] = []
    for q in non_repeating:
        d_q = np.array([float(q.dimension.as_dict()[b]) for b in basis])
        e, *_ = np.linalg.lstsq(R, -d_q, rcond=None)  # R·e = −d_q
        exps = {repeating[i].symbol: Fraction(float(e[i])).limit_denominator(1000) for i in range(len(repeating))}
        exps[q.symbol] = exps.get(q.symbol, Fraction(0)) + Fraction(1)
        pis.append(PiGroup.from_dict(normalize_exponents(exps, order, primary=q.symbol)))
    return pis


def nullspace_pi(variables: Sequence[Variable]) -> list[PiGroup]:
    """Layer A: 차원 행렬의 유리수 영공간 기저에서 Π 그룹 도출 (정확)."""
    basis = active_basis(variables)
    D = dimension_matrix(variables, basis)
    order = [v.symbol for v in variables]
    pis: list[PiGroup] = []
    for vec in D.nullspace():
        exps = {order[i]: _sympy_to_fraction(vec[i]) for i in range(len(order))}
        pis.append(PiGroup.from_dict(normalize_exponents(exps, order)))
    return pis


def _repeating_score(v: Variable) -> int:
    return _REPEATING_SCORE.get(v.quantity_type, _DEFAULT_SCORE)


def select_repeating(
    variables: Sequence[Variable],
    rank: int,
    basis: Sequence[str],
) -> list[Variable]:
    """반복변수 rank개 자동 선정 (White §5.3 휴리스틱).

    규칙: 종속변수 제외 · 차원 독립(부분행렬 rank == rank) · quantity_type 우선순위
    점수 최대 조합 선택. 동점이면 변수 순서상 앞선 조합. 적절한 조합이 없으면
    전체 변수로 폴백.
    """
    def best_full_rank(pool: Sequence[Variable]) -> list[Variable] | None:
        best: tuple[Variable, ...] | None = None
        best_score = -1
        for combo in combinations(pool, rank):
            if dimension_matrix(combo, basis).rank() == rank:
                score = sum(_repeating_score(v) for v in combo)
                if score > best_score:  # 첫 최대값 유지 → 동점 시 앞선 조합
                    best, best_score = combo, score
        return list(best) if best is not None else None

    candidates = [v for v in variables if not v.is_dependent]
    if len(candidates) >= rank:
        chosen = best_full_rank(candidates)
        if chosen is not None:
            return chosen
    chosen = best_full_rank(list(variables))
    if chosen is None:
        raise ValueError("차원 독립인 반복변수 조합을 찾을 수 없습니다.")
    return chosen


def _solve_pi_exponents(
    repeating: Sequence[Variable],
    q: Variable,
    basis: Sequence[str],
) -> dict[str, Fraction]:
    """비반복변수 q에 대해 Π = q · ∏(반복변수)^e 가 무차원이 되는 지수 e 해.

    R·e = −d_q 를 sympy.linsolve로 정확히 푼다. 반복변수가 차원 독립이면 유일해.
    """
    R = dimension_matrix(repeating, basis)  # m × j
    d_q = sp.Matrix(
        [sp.Rational(q.dimension.as_dict()[b].numerator, q.dimension.as_dict()[b].denominator) for b in basis]
    )
    syms = sp.symbols(f"e0:{len(repeating)}")
    sol = sp.linsolve((R, -d_q), *syms)
    if not sol:
        raise ValueError(f"Π 지수 해 없음: 반복변수가 {q.symbol!r}의 차원을 span하지 못함")
    sol_tuple = next(iter(sol))
    exps: dict[str, Fraction] = {}
    for r, val in zip(repeating, sol_tuple):
        if getattr(val, "free_symbols", set()):
            raise ValueError("반복변수가 차원 독립이 아님 (Π 지수가 유일하지 않음)")
        exps[r.symbol] = _sympy_to_fraction(val)
    return exps


def repeating_variable_pi(
    variables: Sequence[Variable],
    repeating: Sequence[Variable] | None = None,
) -> PiResult:
    """Layer B: 반복변수 방법으로 교재형 Π 그룹 도출."""
    variables = list(variables)
    basis = active_basis(variables)
    D = dimension_matrix(variables, basis)
    rank = D.rank()
    n = len(variables)
    n_pi = n - rank
    order = [v.symbol for v in variables]

    if repeating is None:
        repeating = select_repeating(variables, rank, basis)
    repeating = list(repeating)
    rep_symbols = {v.symbol for v in repeating}
    non_repeating = [v for v in variables if v.symbol not in rep_symbols]
    # 종속변수를 포함한 Π를 Π1로 (관례)
    non_repeating.sort(key=lambda v: (not v.is_dependent, order.index(v.symbol)))

    pis: list[PiGroup] = []
    steps: list[str] = []
    rep_str = ", ".join(v.symbol for v in repeating)
    for k, q in enumerate(non_repeating, start=1):
        exps = _solve_pi_exponents(repeating, q, basis)
        exps[q.symbol] = exps.get(q.symbol, Fraction(0)) + Fraction(1)
        pi = PiGroup.from_dict(normalize_exponents(exps, order, primary=q.symbol))
        pis.append(pi)
        steps.append(f"Π{k} = {q.symbol} · ({rep_str})^e  →  {pi.as_ascii(order)}")

    return PiResult(
        variables=tuple(variables),
        n_vars=n,
        rank=rank,
        n_pi=n_pi,
        pi_groups=tuple(pis),
        repeating=tuple(v.symbol for v in repeating),
        steps=tuple(steps),
    )


# ---------------------------------------------------------------------------
# 교차검증
# ---------------------------------------------------------------------------

def pi_net_dimension(pi: PiGroup, variables: Sequence[Variable]) -> Dimension:
    """Π 그룹의 합성 차원 (검산용). 무차원이면 Dimension() 이어야 한다."""
    var_by = {v.symbol: v for v in variables}
    net = Dimension()
    for sym, e in pi.exponents:
        net = net * (var_by[sym].dimension ** e)
    return net


def _pi_in_nullspace(pi: PiGroup, D: sp.Matrix, order: Sequence[str]) -> bool:
    vec = sp.Matrix([pi.as_dict().get(sym, 0) for sym in order])
    return bool((D * vec).is_zero_matrix)


def _pi_groups_independent(pis: Sequence[PiGroup], order: Sequence[str]) -> bool:
    if not pis:
        return True
    M = sp.Matrix([[p.as_dict().get(sym, 0) for sym in order] for p in pis])
    return M.rank() == len(pis)


def buckingham_pi(
    variables: Sequence[Variable],
    repeating: Sequence[Variable] | None = None,
) -> PiResult:
    """공개 API: 교재형 Π를 도출하고 영공간 기준으로 교차검증한다.

    cross_checked=True 는 다음을 모두 만족함을 의미한다:
      (1) Π 개수 = nullity = n − rank  (SymPy 영공간 Layer A와 일치)
      (2) 모든 Π가 무차원 (합성 차원 = 0)
      (3) 모든 Π 지수 벡터가 차원 행렬의 영공간에 속함
      (4) Π들이 선형 독립
      (5) NumPy 경로(np.linalg.matrix_rank + lstsq)와 rank·Π 그룹이 일치
    """
    variables = list(variables)
    basis = active_basis(variables)
    D = dimension_matrix(variables, basis)
    order = [v.symbol for v in variables]

    result = repeating_variable_pi(variables, repeating)
    null = nullspace_pi(variables)

    ok_count = len(null) == result.n_pi == (D.shape[1] - D.rank())
    ok_dimless = all(pi_net_dimension(p, variables).is_dimensionless() for p in result.pi_groups)
    ok_null = all(_pi_in_nullspace(p, D, order) for p in result.pi_groups)
    ok_indep = _pi_groups_independent(result.pi_groups, order)

    # NumPy 선형대수 교차검증 (수행 과제 1): rank 및 Π 그룹 일치
    np_rank, _ = numpy_rank_nullity(variables)
    np_pis = numpy_pi_groups(variables, repeating)
    ok_numpy = (np_rank == result.rank) and (
        frozenset(p.canonical() for p in np_pis) == result.canonical_set()
    )

    return replace(result, cross_checked=ok_count and ok_dimless and ok_null and ok_indep and ok_numpy)
