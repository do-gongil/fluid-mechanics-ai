"""matcher.py 단위 테스트 — 무차원수 식별 (루브릭 15%).

Re·Fr·Ma·We·Eu·St 를 정·역·거듭제곱 형태로, 변수명과 무관하게 식별하는지 검증.
"""

from __future__ import annotations

from fractions import Fraction

import pytest

from dimensions import QuantityType, Variable
from matcher import classify, identify, match_signature
from pi_engine import PiGroup


def _vars(*specs: tuple[str, str, QuantityType]) -> list[Variable]:
    return [Variable.make(sym, dim, qt) for sym, dim, qt in specs]


# 표준 변수 세트 (Re/Fr/Ma/We/Eu/St 구성용)
RE_VARS = _vars(
    ("rho", "M L^-3", QuantityType.DENSITY),
    ("V", "L T^-1", QuantityType.VELOCITY),
    ("L", "L", QuantityType.LENGTH),
    ("mu", "M L^-1 T^-1", QuantityType.DYNAMIC_VISCOSITY),
)


# ---------------------------------------------------------------------------
# Reynolds — 정·역·거듭제곱
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_identify_reynolds_direct() -> None:
    pi = PiGroup.from_dict({"rho": 1, "V": 1, "L": 1, "mu": -1})
    m = identify(pi, RE_VARS)
    assert m is not None and m.number.symbol == "Re"
    assert m.power == 1 and not m.inverted


@pytest.mark.unit
def test_identify_reynolds_inverse() -> None:
    pi = PiGroup.from_dict({"mu": 1, "rho": -1, "V": -1, "L": -1})
    m = identify(pi, RE_VARS)
    assert m is not None and m.number.symbol == "Re"
    assert m.power == -1 and m.inverted


@pytest.mark.unit
def test_identify_reynolds_squared() -> None:
    pi = PiGroup.from_dict({"rho": 2, "V": 2, "L": 2, "mu": -2})
    m = identify(pi, RE_VARS)
    assert m is not None and m.number.symbol == "Re"
    assert m.power == 2
    assert m.confidence < 1.0  # 거듭제곱은 표준형보다 확신 낮음


# ---------------------------------------------------------------------------
# 변수명 독립성
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_identify_reynolds_arbitrary_symbols() -> None:
    # 변수명이 제각각이어도 quantity_type만 맞으면 Re로 식별
    vars_ = _vars(
        ("dens", "M L^-3", QuantityType.DENSITY),
        ("speed", "L T^-1", QuantityType.VELOCITY),
        ("diam", "L", QuantityType.LENGTH),
        ("visc", "M L^-1 T^-1", QuantityType.DYNAMIC_VISCOSITY),
    )
    pi = PiGroup.from_dict({"dens": 1, "speed": 1, "diam": 1, "visc": -1})
    m = identify(pi, vars_)
    assert m is not None and m.number.symbol == "Re"


# ---------------------------------------------------------------------------
# Fr / Ma / We / Eu / St
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_identify_froude() -> None:
    vars_ = _vars(
        ("g", "L T^-2", QuantityType.GRAVITY),
        ("V", "L T^-1", QuantityType.VELOCITY),
        ("L", "L", QuantityType.LENGTH),
    )
    # Π = gL/V² = Fr^-2 (Pi 정리가 자연히 내는 형태)
    pi = PiGroup.from_dict({"g": 1, "L": 1, "V": -2})
    m = identify(pi, vars_)
    assert m is not None and m.number.symbol == "Fr"
    assert m.power == -2


@pytest.mark.unit
def test_identify_mach() -> None:
    vars_ = _vars(
        ("V", "L T^-1", QuantityType.VELOCITY),
        ("a", "L T^-1", QuantityType.SOUND_SPEED),  # 음속은 명시 태깅
    )
    pi = PiGroup.from_dict({"V": 1, "a": -1})
    m = identify(pi, vars_)
    assert m is not None and m.number.symbol == "Ma"
    assert m.power == 1


@pytest.mark.unit
def test_identify_weber() -> None:
    vars_ = _vars(
        ("rho", "M L^-3", QuantityType.DENSITY),
        ("V", "L T^-1", QuantityType.VELOCITY),
        ("L", "L", QuantityType.LENGTH),
        ("sigma", "M T^-2", QuantityType.SURFACE_TENSION),
    )
    pi = PiGroup.from_dict({"rho": 1, "V": 2, "L": 1, "sigma": -1})
    m = identify(pi, vars_)
    assert m is not None and m.number.symbol == "We"


@pytest.mark.unit
def test_identify_euler() -> None:
    vars_ = _vars(
        ("dp", "M L^-1 T^-2", QuantityType.PRESSURE),
        ("rho", "M L^-3", QuantityType.DENSITY),
        ("V", "L T^-1", QuantityType.VELOCITY),
    )
    pi = PiGroup.from_dict({"dp": 1, "rho": -1, "V": -2})
    m = identify(pi, vars_)
    assert m is not None and m.number.symbol == "Eu"


@pytest.mark.unit
def test_identify_strouhal() -> None:
    vars_ = _vars(
        ("f", "T^-1", QuantityType.FREQUENCY),
        ("L", "L", QuantityType.LENGTH),
        ("V", "L T^-1", QuantityType.VELOCITY),
    )
    pi = PiGroup.from_dict({"f": 1, "L": 1, "V": -1})
    m = identify(pi, vars_)
    assert m is not None and m.number.symbol == "St"


@pytest.mark.unit
def test_all_five_required_numbers_present() -> None:
    """루브릭 A: Re·Fr·Ma·We·Eu 5수가 DB에 모두 식별 가능해야 한다."""
    from dimensionless_db import KNOWN_NUMBERS

    symbols = {n.symbol for n in KNOWN_NUMBERS}
    assert {"Re", "Fr", "Ma", "We", "Eu"}.issubset(symbols)


# ---------------------------------------------------------------------------
# 비식별 케이스 — 기하 비 / 기타
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_geometric_ratio_not_named() -> None:
    # L/D: 둘 다 LENGTH → 서명이 비어 기하학적 비로 분류
    vars_ = _vars(
        ("L", "L", QuantityType.LENGTH),
        ("D", "L", QuantityType.LENGTH),
    )
    pi = PiGroup.from_dict({"L": 1, "D": -1})
    assert identify(pi, vars_) is None
    assert classify(pi, vars_).category == "geometric"


@pytest.mark.unit
def test_roughness_ratio_is_geometric() -> None:
    # ε/D(상대조도): ROUGHNESS / LENGTH → 둘 다 길이 차원 → 기하학적 비
    vars_ = _vars(
        ("eps", "L", QuantityType.ROUGHNESS),
        ("D", "L", QuantityType.LENGTH),
    )
    pi = PiGroup.from_dict({"eps": 1, "D": -1})
    assert identify(pi, vars_) is None
    assert classify(pi, vars_).category == "geometric"


@pytest.mark.unit
def test_genuinely_other_pi_is_other() -> None:
    # 길이 차원이 아니고 미식별인 무차원군은 'other'
    vars_ = _vars(
        ("x", "M T^-1", QuantityType.OTHER),
        ("y", "M T^-1", QuantityType.UNKNOWN),
    )
    pi = PiGroup.from_dict({"x": 1, "y": -1})
    result = classify(pi, vars_)
    assert result.match is None
    assert result.category == "other"


@pytest.mark.unit
def test_match_signature_empty_returns_none() -> None:
    assert match_signature({}) is None
    assert match_signature({QuantityType.LENGTH: Fraction(0)}) is None
