"""pi_engine.py 단위 테스트 — Buckingham Pi 정리 (루브릭 30%).

핵심 검증:
  - 잠긴 물체 항력(5변수) → C_F, Re 형태 2개 Π
  - 파이프 압력강하(7변수, 5변수 초과) → 4개 Π 정확 도출
  - nullity == n − rank, Layer A/B 일관성, 교차검증 통과, 모든 Π 무차원
"""

from __future__ import annotations

from fractions import Fraction

import pytest

from dimensions import QuantityType, Variable
from pi_engine import (
    PiGroup,
    buckingham_pi,
    normalize_exponents,
    nullspace_pi,
    numpy_pi_groups,
    numpy_rank_nullity,
    pi_net_dimension,
    rank_and_nullity,
    repeating_variable_pi,
    select_repeating,
)


# ---------------------------------------------------------------------------
# 변수 세트 헬퍼
# ---------------------------------------------------------------------------

def drag_vars() -> list[Variable]:
    """잠긴 물체 항력: F = f(L, V, ρ, μ). White §5.3 표준 예제."""
    return [
        Variable.make("F", "M L T^-2", QuantityType.FORCE, is_dependent=True),
        Variable.make("L", "L", QuantityType.LENGTH),
        Variable.make("V", "L T^-1", QuantityType.VELOCITY),
        Variable.make("rho", "M L^-3", QuantityType.DENSITY),
        Variable.make("mu", "M L^-1 T^-1", QuantityType.DYNAMIC_VISCOSITY),
    ]


def pipe_vars() -> list[Variable]:
    """파이프 압력강하(7변수): Δp = f(D, L, ε, V, ρ, μ)."""
    return [
        Variable.make("dp", "M L^-1 T^-2", QuantityType.PRESSURE, is_dependent=True),
        Variable.make("D", "L", QuantityType.LENGTH),
        Variable.make("Lp", "L", QuantityType.LENGTH),
        Variable.make("eps", "L", QuantityType.ROUGHNESS),
        Variable.make("V", "L T^-1", QuantityType.VELOCITY),
        Variable.make("rho", "M L^-3", QuantityType.DENSITY),
        Variable.make("mu", "M L^-1 T^-1", QuantityType.DYNAMIC_VISCOSITY),
    ]


# ---------------------------------------------------------------------------
# normalize_exponents
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_normalize_integerizes_fractions() -> None:
    exps = {"a": Fraction(1, 2), "b": Fraction(-1, 2)}
    out = normalize_exponents(exps, ["a", "b"], primary="a")
    assert out == {"a": 1, "b": -1}


@pytest.mark.unit
def test_normalize_gcd_reduction() -> None:
    exps = {"a": Fraction(2), "b": Fraction(-4)}
    out = normalize_exponents(exps, ["a", "b"], primary="a")
    assert out == {"a": 1, "b": -2}


@pytest.mark.unit
def test_normalize_sign_by_primary() -> None:
    # primary 'mu'가 음수면 전체 부호 반전되어 mu가 양수가 된다
    exps = {"mu": Fraction(-1), "rho": Fraction(1), "V": Fraction(1), "L": Fraction(1)}
    out = normalize_exponents(exps, ["rho", "V", "L", "mu"], primary="mu")
    assert out == {"mu": 1, "rho": -1, "V": -1, "L": -1}


@pytest.mark.unit
def test_normalize_drops_zero_exponents() -> None:
    out = normalize_exponents({"a": Fraction(1), "b": Fraction(0)}, ["a", "b"])
    assert out == {"a": 1}


# ---------------------------------------------------------------------------
# rank / nullity
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_rank_and_nullity_drag() -> None:
    rank, nullity = rank_and_nullity(drag_vars())
    assert rank == 3
    assert nullity == 2


@pytest.mark.unit
def test_rank_and_nullity_pipe() -> None:
    rank, nullity = rank_and_nullity(pipe_vars())
    assert rank == 3
    assert nullity == 4  # 7 − 3


# ---------------------------------------------------------------------------
# 항력 예제 (5변수)
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_drag_produces_two_pi_groups() -> None:
    result = buckingham_pi(drag_vars())
    assert result.n_pi == 2
    assert result.rank == 3
    assert result.cross_checked


@pytest.mark.unit
def test_drag_expected_groups() -> None:
    result = buckingham_pi(drag_vars())
    expected = {
        PiGroup.from_dict({"F": 1, "rho": -1, "V": -2, "L": -2}).canonical(),  # C_F
        PiGroup.from_dict({"mu": 1, "rho": -1, "V": -1, "L": -1}).canonical(),  # 1/Re
    }
    assert result.canonical_set() == expected


@pytest.mark.unit
def test_drag_all_pi_dimensionless() -> None:
    result = buckingham_pi(drag_vars())
    for pi in result.pi_groups:
        assert pi_net_dimension(pi, result.variables).is_dimensionless()


@pytest.mark.unit
def test_drag_repeating_variables_are_rho_v_l() -> None:
    result = buckingham_pi(drag_vars())
    assert set(result.repeating) == {"rho", "V", "L"}


# ---------------------------------------------------------------------------
# 파이프 압력강하 (7변수 — 5변수 초과, 루브릭 A 기준)
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_pipe_produces_four_pi_groups() -> None:
    result = buckingham_pi(pipe_vars())
    assert result.n_vars == 7
    assert result.rank == 3
    assert result.n_pi == 4
    assert result.cross_checked


@pytest.mark.unit
def test_pipe_expected_groups() -> None:
    result = buckingham_pi(pipe_vars())
    expected = {
        PiGroup.from_dict({"dp": 1, "rho": -1, "V": -2}).canonical(),        # Eu = Δp/ρV²
        PiGroup.from_dict({"Lp": 1, "D": -1}).canonical(),                   # L/D
        PiGroup.from_dict({"eps": 1, "D": -1}).canonical(),                  # ε/D
        PiGroup.from_dict({"mu": 1, "rho": -1, "V": -1, "D": -1}).canonical(),  # 1/Re
    }
    assert result.canonical_set() == expected


# ---------------------------------------------------------------------------
# Layer A / Layer B 일관성
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_nullspace_count_matches_repeating_method() -> None:
    for vars_ in (drag_vars(), pipe_vars()):
        ns = nullspace_pi(vars_)
        rv = repeating_variable_pi(vars_)
        assert len(ns) == rv.n_pi


@pytest.mark.unit
def test_nullspace_groups_all_dimensionless() -> None:
    vars_ = pipe_vars()
    for pi in nullspace_pi(vars_):
        assert pi_net_dimension(pi, vars_).is_dimensionless()


# ---------------------------------------------------------------------------
# 반복변수 수동 지정 / 경계 케이스
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_explicit_repeating_override() -> None:
    vars_ = drag_vars()
    by = {v.symbol: v for v in vars_}
    result = repeating_variable_pi(vars_, repeating=[by["rho"], by["V"], by["L"]])
    assert set(result.repeating) == {"rho", "V", "L"}
    assert result.n_pi == 2


@pytest.mark.unit
def test_select_repeating_excludes_dependent() -> None:
    vars_ = drag_vars()
    from dimensions import active_basis, dimension_matrix

    basis = active_basis(vars_)
    rank = dimension_matrix(vars_, basis).rank()
    rep = select_repeating(vars_, rank, basis)
    assert all(not v.is_dependent for v in rep)


# ---------------------------------------------------------------------------
# NumPy 선형대수 경로 (수행 과제 1)
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_numpy_rank_nullity_matches_sympy() -> None:
    for vars_ in (drag_vars(), pipe_vars()):
        np_rank, np_nullity = numpy_rank_nullity(vars_)
        sp_rank, sp_nullity = rank_and_nullity(vars_)
        assert np_rank == sp_rank
        assert np_nullity == sp_nullity


@pytest.mark.unit
def test_numpy_pi_groups_match_drag() -> None:
    np_pis = numpy_pi_groups(drag_vars())
    canon = {p.canonical() for p in np_pis}
    expected = {
        PiGroup.from_dict({"F": 1, "rho": -1, "V": -2, "L": -2}).canonical(),
        PiGroup.from_dict({"mu": 1, "rho": -1, "V": -1, "L": -1}).canonical(),
    }
    assert canon == expected


@pytest.mark.unit
def test_numpy_pi_groups_match_pipe() -> None:
    np_pis = numpy_pi_groups(pipe_vars())
    canon = {p.canonical() for p in np_pis}
    expected = {
        PiGroup.from_dict({"dp": 1, "rho": -1, "V": -2}).canonical(),
        PiGroup.from_dict({"Lp": 1, "D": -1}).canonical(),
        PiGroup.from_dict({"eps": 1, "D": -1}).canonical(),
        PiGroup.from_dict({"mu": 1, "rho": -1, "V": -1, "D": -1}).canonical(),
    }
    assert canon == expected


@pytest.mark.unit
def test_numpy_pi_groups_all_dimensionless() -> None:
    vars_ = pipe_vars()
    for pi in numpy_pi_groups(vars_):
        assert pi_net_dimension(pi, vars_).is_dimensionless()


@pytest.mark.unit
def test_numpy_matches_sympy_across_examples() -> None:
    """NumPy(lstsq)와 SymPy(linsolve)가 같은 Π 그룹을 생성 (교차검증)."""
    from examples import EXAMPLES

    for ex in EXAMPLES.values():
        sp_result = repeating_variable_pi(ex.variables)
        np_pis = numpy_pi_groups(ex.variables)
        assert {p.canonical() for p in np_pis} == sp_result.canonical_set(), ex.key


@pytest.mark.unit
def test_dimensionless_variable_forms_own_pi() -> None:
    # 이미 무차원인 변수(예: 받음각 alpha)는 자기 자신이 하나의 Π가 된다
    vars_ = [
        Variable.make("F", "M L T^-2", QuantityType.FORCE, is_dependent=True),
        Variable.make("L", "L", QuantityType.LENGTH),
        Variable.make("V", "L T^-1", QuantityType.VELOCITY),
        Variable.make("rho", "M L^-3", QuantityType.DENSITY),
        Variable.make("alpha", "1", QuantityType.OTHER),  # 무차원 받음각
    ]
    result = buckingham_pi(vars_)
    assert result.cross_checked
    assert PiGroup.from_dict({"alpha": 1}).canonical() in result.canonical_set()
