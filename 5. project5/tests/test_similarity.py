"""test_similarity.py — 상사법칙 도출 (루브릭 15%)."""

from __future__ import annotations

from fractions import Fraction

import pytest

from examples import EXAMPLES
from matcher import identify_all
from pi_engine import buckingham_pi
from similarity import (
    analyze_similarity,
    detect_conflicts,
    scaling_laws,
)


@pytest.mark.unit
def test_ship_governed_by_froude() -> None:
    result = buckingham_pi(EXAMPLES["ship_wave_resistance"].variables)
    report = analyze_similarity(result)
    assert report.governing == "Fr"
    # Fr 상사: 속도비 = λ^(1/2)
    vel = next(s for s in report.scaling_laws if s.quantity.startswith("속도비"))
    assert vel.exponent == Fraction(1, 2)


@pytest.mark.unit
def test_drag_governed_by_reynolds() -> None:
    result = buckingham_pi(EXAMPLES["drag_immersed_body"].variables)
    report = analyze_similarity(result)
    assert report.governing == "Re"
    vel = next(s for s in report.scaling_laws if s.quantity.startswith("속도비"))
    assert vel.exponent == Fraction(-1)  # Re 상사: V ∝ 1/λ


@pytest.mark.unit
def test_reynolds_force_scaling() -> None:
    # Re 상사: 힘비 = λ^(2·(-1)+2) = λ^0 = 1
    laws = scaling_laws("Re")
    force = next(s for s in laws if s.quantity.startswith("힘비"))
    assert force.exponent == 0


@pytest.mark.unit
def test_froude_force_scaling() -> None:
    # Fr 상사: 힘비 = λ^(2·(1/2)+2) = λ^3
    laws = scaling_laws("Fr")
    force = next(s for s in laws if s.quantity.startswith("힘비"))
    assert force.exponent == 3


@pytest.mark.unit
def test_conditions_count_matches_pi_groups() -> None:
    result = buckingham_pi(EXAMPLES["pipe_pressure_drop"].variables)
    report = analyze_similarity(result)
    assert len(report.conditions) == result.n_pi


@pytest.mark.unit
def test_detect_reynolds_froude_conflict() -> None:
    msgs = detect_conflicts(["Re", "Fr", "C_F"])
    assert any("Re-Fr" in m for m in msgs)


@pytest.mark.unit
def test_no_conflict_when_single_governing() -> None:
    assert detect_conflicts(["Re", "C_F"]) == []


@pytest.mark.unit
def test_compressible_conflict_and_governing() -> None:
    # 압축성 항력: Re + Ma + C_F → Ma 지배(우선순위), Re-Ma 상충 안내
    result = buckingham_pi(EXAMPLES["compressible_drag"].variables)
    ids = identify_all(result)
    report = analyze_similarity(result, ids)
    assert report.governing == "Ma"
    assert any("Re-Ma" in m for m in report.conflicts)
