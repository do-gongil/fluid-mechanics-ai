"""무차원수 패턴 매칭 — 도출된 Π를 알려진 무차원수로 식별 (루브릭 15%).

Reference: White, *Fluid Mechanics*, 9th Ed., §5.4.

전략: Π를 quantity_type 서명으로 변환한 뒤, 알려진 무차원수의 서명과
'비례(proportional)' 관계인지 검사한다. 서명 a 가 b 의 유리수 배(a = k·b)이면
Π = (그 무차원수)^k 이므로, 거듭제곱·역수 차이를 무시하고 동일 수로 식별한다.
예) μ/(ρVL) 의 서명은 Re 서명의 −1 배 → "Re (역수, Π=Re⁻¹)" 로 식별.

서명이 빈(empty) Π는 같은 종류 변수들의 비(예: L/D)이므로 '기하학적 비'로 분류한다.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

from dimensionless_db import KNOWN_NUMBERS, DimensionlessNumber
from dimensions import QuantityType, Variable
from pi_engine import PiGroup, PiResult


@dataclass(frozen=True)
class Match:
    """Π = number^power (상수배 무시). power<0 이면 역수 형태."""

    number: DimensionlessNumber
    power: Fraction
    confidence: float  # 1.0=quantity_type 완전, 낮으면 UNKNOWN 포함 폴백

    @property
    def inverted(self) -> bool:
        return self.power < 0

    def describe(self) -> str:
        # ASCII로 유지 (Windows cp949 콘솔 호환). UI는 number.formula로 수식 표시.
        if self.power == 1:
            rel = ""
        elif self.power == -1:
            rel = f" (inverse, Pi = {self.number.symbol}^-1)"
        else:
            rel = f" (Pi = {self.number.symbol}^{self.power})"
        return f"{self.number.symbol} ({self.number.name}){rel}"


@dataclass(frozen=True)
class IdentifiedPi:
    """Π 하나의 식별 결과."""

    pi: PiGroup
    match: Match | None
    category: str  # "named" | "geometric" | "other"

    def label(self) -> str:
        if self.match is not None:
            return self.match.describe()
        if self.category == "geometric":
            return "기하학적 비 (길이들의 비, 예: L/D · 상대조도 eps/D)"
        return "기타 무차원군 (알려진 표준수에 미해당)"


def _proportional(
    a: Mapping[QuantityType, Fraction],
    b: Mapping[QuantityType, Fraction],
) -> Fraction | None:
    """a == k·b 인 0이 아닌 유리수 k를 찾는다. 없으면 None.

    두 서명의 quantity_type 집합이 같아야 하고, 모든 성분에서 비율 k가 일정해야 한다.
    """
    if set(a) != set(b):
        return None
    if not a:
        return None
    ratios = set()
    for qt in a:
        bv = b[qt]
        if bv == 0:
            if a[qt] != 0:
                return None
            continue
        ratios.add(Fraction(a[qt]) / Fraction(bv))
    if len(ratios) != 1:
        return None
    k = ratios.pop()
    return k if k != 0 else None


def _prefer(a: Match, b: Match) -> bool:
    """a가 b보다 더 나은 매칭이면 True (|power|이 1에 가깝고, 양의 거듭제곱 선호)."""

    def key(m: Match) -> tuple[Fraction, Fraction, int]:
        closeness = min(abs(m.power - 1), abs(m.power + 1))
        return (closeness, abs(m.power), 1 if m.power < 0 else 0)

    return key(a) < key(b)


def match_signature(signature: Mapping[QuantityType, object]) -> Match | None:
    """quantity_type 서명을 알려진 무차원수와 대조해 최적 매칭 반환."""
    sig = {qt: Fraction(e) for qt, e in signature.items() if Fraction(e) != 0}
    if not sig:
        return None
    best: Match | None = None
    for num in KNOWN_NUMBERS:
        k = _proportional(sig, dict(num.signature))
        if k is None:
            continue
        # |power|==1 이면 표준형 그대로(확신 1.0), 거듭제곱이면 관련 형태(0.85).
        conf = 1.0 if abs(k) == 1 else 0.85
        cand = Match(number=num, power=k, confidence=conf)
        if best is None or _prefer(cand, best):
            best = cand
    return best


def identify(pi: PiGroup, variables: Sequence[Variable]) -> Match | None:
    """Π 그룹을 변수들의 quantity_type을 이용해 무차원수로 식별."""
    var_by = {v.symbol: v for v in variables}
    sig = {qt: e for qt, e in pi.signature(var_by)}
    return match_signature(sig)


def _is_length_only(var: Variable) -> bool:
    """변수의 차원이 길이(L)만으로 구성되는가 (M=T=Θ=0, L≠0)."""
    d = var.dimension
    return d.M == 0 and d.T == 0 and d.Theta == 0 and d.L != 0


def classify(pi: PiGroup, variables: Sequence[Variable]) -> IdentifiedPi:
    """Π 하나를 식별·분류한다 (named / geometric / other).

    geometric: 길이 차원만으로 구성된 비(L/D, ε/D 등) — 같은 종류 변수의 비로 서명이
    비거나, 모든 참여 변수가 길이 차원인 경우.
    """
    var_by = {v.symbol: v for v in variables}
    sig = {qt: e for qt, e in pi.signature(var_by)}
    match = match_signature(sig)
    if match is not None:
        category = "named"
    elif not sig or all(_is_length_only(var_by[s]) for s, _ in pi.exponents):
        category = "geometric"
    else:
        category = "other"
    return IdentifiedPi(pi=pi, match=match, category=category)


def identify_all(result: PiResult) -> list[IdentifiedPi]:
    """PiResult의 모든 Π를 식별·분류."""
    return [classify(pi, result.variables) for pi in result.pi_groups]


def identified_symbols(result: PiResult) -> set[str]:
    """식별된 무차원수 기호 집합 (검증·테스트용)."""
    return {idp.match.number.symbol for idp in identify_all(result) if idp.match is not None}
