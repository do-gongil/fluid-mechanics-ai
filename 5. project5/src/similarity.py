"""상사법칙 도출 — 모형-실물 상사 조건과 스케일링 법칙 (루브릭 15%).

Reference: White, *Fluid Mechanics*, 9th Ed., §5.5 (Modeling and Similarity).

핵심:
  - 완전 상사: 모든 **독립** Π를 모형=실물로 일치시키면 **종속** Π(예측 대상)도
    자동 일치한다 (similarity_conditions).
  - 지배 무차원수가 정해지면 길이비 λ = L_m/L_p 로부터 속도·시간·힘 등의 스케일링
    법칙이 따라온다 (scaling_laws).
  - 같은 유체에서 Re와 Fr 를 동시에 맞출 수 없는 상충을 감지·안내한다
    (detect_conflicts).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

from matcher import IdentifiedPi, identify_all
from pi_engine import PiResult

# 지배 무차원수별 속도비 지수 (V_m/V_p = λ^e, λ=L_m/L_p, 같은 유체/매질 가정).
#   Re 상사: ρVL/μ 동일 → (같은 ν) V ∝ 1/λ
#   Fr 상사: V/√(gL) 동일 → V ∝ √λ
#   Ma 상사: V/a 동일 → (같은 음속) V 동일
_VELOCITY_EXP: dict[str, Fraction] = {
    "Re": Fraction(-1),
    "Fr": Fraction(1, 2),
    "Ma": Fraction(0),
}

# 지배 무차원수 우선순위 (자유표면→Fr, 압축성→Ma, 그 외 점성→Re).
_GOVERNING_PRIORITY: tuple[str, ...] = ("Fr", "Ma", "Re")


@dataclass(frozen=True)
class ScalingLaw:
    """물리량의 모형/실물 비 = λ^exponent (λ = 길이비)."""

    quantity: str
    exponent: Fraction
    driven_by: str
    note: str = ""

    def as_text(self) -> str:
        return f"{self.quantity} = {_fmt_pow(self.exponent)}"


@dataclass(frozen=True)
class SimilarityReport:
    conditions: tuple[str, ...]
    governing: str | None
    scaling_laws: tuple[ScalingLaw, ...]
    conflicts: tuple[str, ...]


def _fmt_pow(p: Fraction) -> str:
    if p == 0:
        return "1 (동일)"
    if p == 1:
        return "λ"
    exp = str(p.numerator) if p.denominator == 1 else f"({p.numerator}/{p.denominator})"
    return f"λ^{exp}"


def _pi_role(pi, var_by) -> str:
    has_dep = any(var_by[s].is_dependent for s, _ in pi.exponents)
    return "종속(예측 대상)" if has_dep else "독립(모형=실물 강제)"


def similarity_conditions(result: PiResult) -> list[str]:
    """각 Π에 대한 모형=실물 상사 조건 문자열 목록."""
    var_by = result.var_by_symbol()
    order = result.order()
    conds = []
    for i, pi in enumerate(result.pi_groups, start=1):
        role = _pi_role(pi, var_by)
        conds.append(f"Π{i} = {pi.as_ascii(order)}  [{role}]  ⇒  Π{i},model = Π{i},proto")
    return conds


def detect_conflicts(identified_symbols: Sequence[str]) -> list[str]:
    """무차원수 동시 상사 상충 감지 (White §5.5)."""
    syms = set(identified_symbols)
    msgs: list[str] = []
    if {"Re", "Fr"}.issubset(syms):
        msgs.append(
            "Re-Fr 동시 상사 불가: 같은 유체에서 Re는 V∝1/λ, Fr는 V∝√λ를 요구하여 상충한다. "
            "자유표면 유동이면 Fr 우선(조파저항), 잠긴 점성 유동이면 Re 우선."
        )
    if {"Re", "Ma"}.issubset(syms):
        msgs.append(
            "Re-Ma 동시 만족은 일반적으로 어렵다: 압축성이 지배적이면 Ma를 우선 일치시킨다."
        )
    return msgs


def _governing_number(identified_symbols: Sequence[str]) -> str | None:
    syms = set(identified_symbols)
    for sym in _GOVERNING_PRIORITY:
        if sym in syms:
            return sym
    return None


def scaling_laws(governing: str | None) -> list[ScalingLaw]:
    """지배 무차원수로부터 길이비 λ 기준 스케일링 법칙 도출 (같은 유체/매질 가정)."""
    if governing is None or governing not in _VELOCITY_EXP:
        return []
    e_v = _VELOCITY_EXP[governing]
    note = "같은 유체/매질 가정 (ρ, μ 또는 a 동일)"
    return [
        ScalingLaw("길이비 L_m/L_p", Fraction(1), governing, "기준 척도"),
        ScalingLaw("속도비 V_m/V_p", e_v, governing, note),
        ScalingLaw("시간비 t_m/t_p", Fraction(1) - e_v, governing, "t ~ L/V"),
        ScalingLaw("유량비 Q_m/Q_p", e_v + 2, governing, "Q ~ V·L²"),
        ScalingLaw("힘비 F_m/F_p", 2 * e_v + 2, governing, "F ~ ρ·V²·L²"),
    ]


def analyze_similarity(
    result: PiResult,
    identified: Sequence[IdentifiedPi] | None = None,
) -> SimilarityReport:
    """상사 조건 + 지배수 + 스케일링 + 상충을 한 번에 산출."""
    if identified is None:
        identified = identify_all(result)
    symbols = [idp.match.number.symbol for idp in identified if idp.match is not None]
    governing = _governing_number(symbols)
    return SimilarityReport(
        conditions=tuple(similarity_conditions(result)),
        governing=governing,
        scaling_laws=tuple(scaling_laws(governing)),
        conflicts=tuple(detect_conflicts(symbols)),
    )
