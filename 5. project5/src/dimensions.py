"""차원 표현·파싱 및 차원 행렬 구성 — Buckingham Pi 정리의 기반.

Reference: White, *Fluid Mechanics*, 9th Ed., §5.1-5.2
    - §5.1: 기본 차원계. 본 모듈은 MLTΘ (질량 M, 길이 L, 시간 T, 온도 Θ)를 사용한다.
    - §5.2 동차성 원리 (Principle of Dimensional Homogeneity, PDH):
      물리적으로 의미 있는 방정식의 모든 항은 동일한 차원을 가져야 한다.
      → 무차원군 Π는 차원 동차(net dimension = 0)인 변수의 거듭제곱 곱이다.

차원 표기 규약 (Dimension.parse 입력):
    "M L^-1 T^-2"  → 압력/응력            "L T^-1"   → 속도
    "M L T^-2"     → 힘                   "M L^-3"   → 밀도
    "1" / "" / "-" → 무차원

quantity_type (물리량 종류)는 변수명과 무관하게 무차원수를 식별하기 위한 태그다
(matcher.py 참조). 차원만으로는 속도와 음속(둘 다 L T^-1)을 구분할 수 없으므로,
가능하면 명시적으로 지정한다 — infer_quantity_type은 폴백일 뿐이다.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction

import sympy as sp

# MLTΘ 기본 차원 기저 (White §5.1). 표시·벡터화 시 이 순서를 유지한다.
BASE_DIMENSIONS: tuple[str, ...] = ("M", "L", "T", "Theta")


class QuantityType(Enum):
    """물리량 종류 — 무차원수 패턴 매칭용 태그 (변수명·차원과 독립).

    같은 차원이라도 역할이 다르면 다른 종류로 둔다:
    길이(LENGTH) vs 거칠기(ROUGHNESS), 속도(VELOCITY) vs 음속(SOUND_SPEED),
    주파수(FREQUENCY) vs 각속도(ANGULAR_VELOCITY).
    """

    LENGTH = "length"
    VELOCITY = "velocity"
    DENSITY = "density"
    DYNAMIC_VISCOSITY = "dynamic_viscosity"
    KINEMATIC_VISCOSITY = "kinematic_viscosity"
    PRESSURE = "pressure"  # 압력 · 압력강하 · 응력
    FORCE = "force"
    GRAVITY = "gravity"  # 중력가속도 g (또는 일반 가속도)
    SURFACE_TENSION = "surface_tension"
    SOUND_SPEED = "sound_speed"
    FREQUENCY = "frequency"
    ANGULAR_VELOCITY = "angular_velocity"  # 회전 각속도 n, ω
    ROUGHNESS = "roughness"  # 표면 거칠기 ε (차원은 길이지만 역할이 다름)
    FLOW_RATE = "flow_rate"  # 체적유량 Q
    HEAD = "head"  # gH (수두), 차원 L^2 T^-2
    OTHER = "other"
    UNKNOWN = "unknown"


_TOKEN_RE = re.compile(r"([A-Za-zΘθ]+)(?:\^\(?(-?\d+(?:/\d+)?)\)?)?")

# 입력 기호 → 표준 기저명. 온도는 Theta/Θ/θ 모두 허용.
_BASE_ALIASES: dict[str, str] = {
    "M": "M",
    "L": "L",
    "T": "T",
    "THETA": "Theta",
    "Θ": "Theta",
    "θ": "Theta",
}

_DIMENSIONLESS_TOKENS = {"", "1", "-", "dimensionless", "무차원", "none"}


def _fmt_frac(p: Fraction) -> str:
    """지수를 표시용 문자열로 (정수면 정수, 아니면 a/b)."""
    return str(p.numerator) if p.denominator == 1 else f"{p.numerator}/{p.denominator}"


def _to_fraction(value: object) -> Fraction:
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    return Fraction(str(value))


@dataclass(frozen=True)
class Dimension:
    """기본 차원 MLTΘ 위의 지수 벡터. 불변·해시 가능.

    예) 힘 F = M L T^-2  →  Dimension(M=1, L=1, T=-2).
    """

    M: Fraction = Fraction(0)
    L: Fraction = Fraction(0)
    T: Fraction = Fraction(0)
    Theta: Fraction = Fraction(0)

    # ---- 생성자 ----------------------------------------------------------
    @classmethod
    def parse(cls, text: str) -> Dimension:
        """'M L^-1 T^-2' 같은 차원 문자열을 파싱한다.

        지수는 정수 또는 유리수(a/b)와 음수, 선택적 괄호(T^(-2))를 허용한다.
        무차원은 '', '1', '-' 로 표기한다.
        """
        text = text.strip()
        if text.lower() in _DIMENSIONLESS_TOKENS:
            return cls()
        powers: dict[str, Fraction] = {b: Fraction(0) for b in BASE_DIMENSIONS}
        for tok in text.split():
            m = _TOKEN_RE.fullmatch(tok)
            if m is None:
                raise ValueError(f"차원 토큰을 해석할 수 없습니다: {tok!r} (전체 {text!r})")
            base_raw, exp_raw = m.group(1), m.group(2)
            base = _BASE_ALIASES.get(base_raw) or _BASE_ALIASES.get(base_raw.upper())
            if base is None:
                raise ValueError(
                    f"알 수 없는 기본 차원 {base_raw!r} — M, L, T, Theta(Θ)만 허용 (전체 {text!r})"
                )
            powers[base] += Fraction(exp_raw) if exp_raw is not None else Fraction(1)
        return cls(M=powers["M"], L=powers["L"], T=powers["T"], Theta=powers["Theta"])

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, object]) -> Dimension:
        """{'M':1,'L':-1,'T':-2} 형태의 매핑에서 생성."""
        norm = {(_BASE_ALIASES.get(k) or _BASE_ALIASES.get(k.upper(), k)): v for k, v in mapping.items()}
        return cls(
            M=_to_fraction(norm.get("M", 0)),
            L=_to_fraction(norm.get("L", 0)),
            T=_to_fraction(norm.get("T", 0)),
            Theta=_to_fraction(norm.get("Theta", 0)),
        )

    @classmethod
    def dimensionless(cls) -> Dimension:
        return cls()

    # ---- 조회 ------------------------------------------------------------
    def as_dict(self) -> dict[str, Fraction]:
        return {"M": self.M, "L": self.L, "T": self.T, "Theta": self.Theta}

    def as_vector(self, basis: Sequence[str] = BASE_DIMENSIONS) -> list[Fraction]:
        d = self.as_dict()
        return [d[b] for b in basis]

    def is_dimensionless(self) -> bool:
        return self.M == 0 and self.L == 0 and self.T == 0 and self.Theta == 0

    # ---- 대수 (Π 그룹 검산용) -------------------------------------------
    def __mul__(self, other: Dimension) -> Dimension:
        return Dimension(self.M + other.M, self.L + other.L, self.T + other.T, self.Theta + other.Theta)

    def __pow__(self, k: object) -> Dimension:
        f = _to_fraction(k)
        return Dimension(self.M * f, self.L * f, self.T * f, self.Theta * f)

    # ---- 표시 ------------------------------------------------------------
    def __str__(self) -> str:
        if self.is_dimensionless():
            return "1"
        parts = []
        for sym, p in (("M", self.M), ("L", self.L), ("T", self.T), ("Θ", self.Theta)):
            if p == 0:
                continue
            parts.append(sym if p == 1 else f"{sym}^{_fmt_frac(p)}")
        return " ".join(parts)


# 차원 → 대표 quantity_type 폴백 테이블. 같은 차원이 여럿이면 가장 일반적인 것을 택한다
# (속도·음속은 둘 다 L T^-1 → VELOCITY; 음속은 호출부에서 명시 지정 필요).
_DIM_TO_QTYPE: dict[Dimension, QuantityType] = {
    Dimension.parse("L"): QuantityType.LENGTH,
    Dimension.parse("L T^-1"): QuantityType.VELOCITY,
    Dimension.parse("M L^-3"): QuantityType.DENSITY,
    Dimension.parse("M L^-1 T^-1"): QuantityType.DYNAMIC_VISCOSITY,
    Dimension.parse("L^2 T^-1"): QuantityType.KINEMATIC_VISCOSITY,
    Dimension.parse("M L^-1 T^-2"): QuantityType.PRESSURE,
    Dimension.parse("M L T^-2"): QuantityType.FORCE,
    Dimension.parse("L T^-2"): QuantityType.GRAVITY,
    Dimension.parse("M T^-2"): QuantityType.SURFACE_TENSION,
    Dimension.parse("T^-1"): QuantityType.FREQUENCY,
    Dimension.parse("L^3 T^-1"): QuantityType.FLOW_RATE,
    Dimension.parse("L^2 T^-2"): QuantityType.HEAD,
}


def infer_quantity_type(dim: Dimension) -> QuantityType:
    """차원만으로 대표 물리량 종류를 추론한다. 모호하거나 미등록이면 UNKNOWN.

    주의: 폴백 전용. 음속/거칠기/각속도처럼 차원이 다른 종류와 겹치는 경우,
    정확한 식별을 위해서는 호출부에서 quantity_type을 명시해야 한다.
    """
    return _DIM_TO_QTYPE.get(dim, QuantityType.UNKNOWN)


@dataclass(frozen=True)
class Variable:
    """차원해석에 참여하는 물리 변수 하나. 불변.

    symbol       : 표시용 기호 (예: 'rho', 'V', 'Δp', 'mu')
    dimension    : 기본 차원
    quantity_type: 무차원수 매칭용 종류 (미지정 시 차원에서 추론)
    is_dependent : 종속변수 여부 (보통 1개; Π 도출 시 반복변수에서 제외)
    name         : 사람이 읽는 이름 (선택)
    """

    symbol: str
    dimension: Dimension
    quantity_type: QuantityType = QuantityType.UNKNOWN
    is_dependent: bool = False
    name: str = ""

    def __post_init__(self) -> None:
        if self.quantity_type is QuantityType.UNKNOWN:
            object.__setattr__(self, "quantity_type", infer_quantity_type(self.dimension))

    @classmethod
    def make(
        cls,
        symbol: str,
        dimension: str | Dimension,
        quantity_type: QuantityType | str = QuantityType.UNKNOWN,
        *,
        is_dependent: bool = False,
        name: str = "",
    ) -> Variable:
        """편의 팩토리: 차원·종류를 문자열로도 받는다."""
        dim = dimension if isinstance(dimension, Dimension) else Dimension.parse(dimension)
        if isinstance(quantity_type, str):
            quantity_type = QuantityType(quantity_type)
        return cls(symbol=symbol, dimension=dim, quantity_type=quantity_type, is_dependent=is_dependent, name=name)


def active_basis(variables: Sequence[Variable]) -> tuple[str, ...]:
    """변수들에서 실제로 0이 아닌 지수가 나타나는 기본 차원만 (MLTΘ 순서 유지).

    예) 6개 검증 예제는 Θ를 쓰지 않으므로 (M, L, T)를 반환한다.
    참고: 기본 차원 개수가 아니라 차원 행렬의 rank가 Buckingham의 j값이다
    (rank는 pi_engine에서 계산). active_basis는 행렬을 깔끔히 만들기 위함이다.
    """
    active = [b for b in BASE_DIMENSIONS if any(v.dimension.as_dict()[b] != 0 for v in variables)]
    return tuple(active) if active else ("M", "L", "T")


def dimension_matrix(variables: Sequence[Variable], basis: Sequence[str] | None = None) -> sp.Matrix:
    """차원 행렬 D 구성: (기본차원 수 × 변수 수). 각 열 = 한 변수의 차원 벡터.

    sympy.Rational로 채워 정확한 유리수 연산(rank, null space)을 보장한다.
    basis 미지정 시 active_basis 사용.
    """
    if basis is None:
        basis = active_basis(variables)
    rows: list[list[sp.Rational]] = []
    for b in basis:
        row = []
        for v in variables:
            frac = v.dimension.as_dict()[b]
            row.append(sp.Rational(frac.numerator, frac.denominator))
        rows.append(row)
    return sp.Matrix(rows)
