"""dimensions.py 단위 테스트 — 차원 파싱·대수·행렬 구성·종류 추론."""

from __future__ import annotations

from fractions import Fraction

import pytest
import sympy as sp

from dimensions import (
    BASE_DIMENSIONS,
    Dimension,
    QuantityType,
    Variable,
    active_basis,
    dimension_matrix,
    infer_quantity_type,
)


# ---------------------------------------------------------------------------
# Dimension.parse
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_parse_pressure() -> None:
    d = Dimension.parse("M L^-1 T^-2")
    assert (d.M, d.L, d.T, d.Theta) == (1, -1, -2, 0)


@pytest.mark.unit
def test_parse_velocity_and_force() -> None:
    assert Dimension.parse("L T^-1").as_dict() == {
        "M": 0, "L": 1, "T": -1, "Theta": 0,
    }
    assert Dimension.parse("M L T^-2").as_dict() == {
        "M": 1, "L": 1, "T": -2, "Theta": 0,
    }


@pytest.mark.unit
@pytest.mark.parametrize("token", ["", "1", "-", "dimensionless", "무차원"])
def test_parse_dimensionless(token: str) -> None:
    assert Dimension.parse(token).is_dimensionless()


@pytest.mark.unit
def test_parse_fraction_and_parens() -> None:
    d = Dimension.parse("M^1/2 T^(-3/2)")
    assert d.M == Fraction(1, 2)
    assert d.T == Fraction(-3, 2)


@pytest.mark.unit
def test_parse_explicit_exponent_one() -> None:
    assert Dimension.parse("M^1 L^1 T^-2") == Dimension.parse("M L T^-2")


@pytest.mark.unit
def test_parse_temperature_aliases() -> None:
    assert Dimension.parse("Theta") == Dimension.parse("Θ")
    assert Dimension.parse("Theta").Theta == 1


@pytest.mark.unit
def test_parse_invalid_token_raises() -> None:
    with pytest.raises(ValueError):
        Dimension.parse("X^2")  # 알 수 없는 기본 차원


# ---------------------------------------------------------------------------
# Dimension 대수
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_dimension_mul_is_exponent_addition() -> None:
    force = Dimension.parse("M L T^-2")
    length = Dimension.parse("L")
    # 힘 × 길이 = 일 (M L^2 T^-2)
    assert force * length == Dimension.parse("M L^2 T^-2")


@pytest.mark.unit
def test_dimension_pow() -> None:
    velocity = Dimension.parse("L T^-1")
    assert velocity ** 2 == Dimension.parse("L^2 T^-2")


@pytest.mark.unit
def test_reynolds_combination_is_dimensionless() -> None:
    # Re = rho V L / mu  →  무차원
    rho = Dimension.parse("M L^-3")
    V = Dimension.parse("L T^-1")
    L = Dimension.parse("L")
    mu = Dimension.parse("M L^-1 T^-1")
    re_dim = rho * V * L * (mu ** -1)
    assert re_dim.is_dimensionless()


@pytest.mark.unit
def test_as_vector_respects_basis_order() -> None:
    d = Dimension.parse("M L^-1 T^-2")
    assert d.as_vector(("M", "L", "T")) == [Fraction(1), Fraction(-1), Fraction(-2)]
    assert d.as_vector(("T", "L", "M")) == [Fraction(-2), Fraction(-1), Fraction(1)]


# ---------------------------------------------------------------------------
# quantity_type 추론
# ---------------------------------------------------------------------------

@pytest.mark.unit
@pytest.mark.parametrize(
    "dim_str, expected",
    [
        ("L", QuantityType.LENGTH),
        ("L T^-1", QuantityType.VELOCITY),
        ("M L^-3", QuantityType.DENSITY),
        ("M L^-1 T^-1", QuantityType.DYNAMIC_VISCOSITY),
        ("M L^-1 T^-2", QuantityType.PRESSURE),
        ("M L T^-2", QuantityType.FORCE),
        ("L T^-2", QuantityType.GRAVITY),
        ("M T^-2", QuantityType.SURFACE_TENSION),
        ("T^-1", QuantityType.FREQUENCY),
    ],
)
def test_infer_quantity_type_known(dim_str: str, expected: QuantityType) -> None:
    assert infer_quantity_type(Dimension.parse(dim_str)) == expected


@pytest.mark.unit
def test_infer_quantity_type_unknown() -> None:
    # M^2 같은 흔치 않은 차원은 UNKNOWN
    assert infer_quantity_type(Dimension.parse("M^2")) == QuantityType.UNKNOWN


# ---------------------------------------------------------------------------
# Variable
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_variable_auto_infers_quantity_type() -> None:
    v = Variable.make("rho", "M L^-3")
    assert v.quantity_type == QuantityType.DENSITY


@pytest.mark.unit
def test_variable_explicit_quantity_type_kept() -> None:
    # 음속은 속도와 차원이 같지만 SOUND_SPEED로 명시 가능
    a = Variable.make("a", "L T^-1", QuantityType.SOUND_SPEED)
    assert a.quantity_type == QuantityType.SOUND_SPEED


@pytest.mark.unit
def test_variable_is_frozen() -> None:
    v = Variable.make("L", "L")
    with pytest.raises(Exception):
        v.symbol = "x"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# active_basis & dimension_matrix
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_active_basis_excludes_unused_theta() -> None:
    vars_ = [
        Variable.make("F", "M L T^-2"),
        Variable.make("L", "L"),
        Variable.make("V", "L T^-1"),
        Variable.make("rho", "M L^-3"),
        Variable.make("mu", "M L^-1 T^-1"),
    ]
    assert active_basis(vars_) == ("M", "L", "T")


@pytest.mark.unit
def test_dimension_matrix_shape_and_values() -> None:
    vars_ = [
        Variable.make("F", "M L T^-2"),
        Variable.make("L", "L"),
        Variable.make("V", "L T^-1"),
        Variable.make("rho", "M L^-3"),
        Variable.make("mu", "M L^-1 T^-1"),
    ]
    D = dimension_matrix(vars_)
    assert D.shape == (3, 5)  # (M,L,T) × 5 변수
    # 첫 열 F = (M,L,T) = (1,1,-2)
    assert list(D[:, 0]) == [sp.Integer(1), sp.Integer(1), sp.Integer(-2)]
    # 항력 문제의 차원 행렬 rank는 3
    assert D.rank() == 3
