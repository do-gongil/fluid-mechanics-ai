"""
geometry.py — 부유체 2D 단면 형상 정의
=============================================
사각형(Rectangle), 삼각형(Triangle), 반원형(Semicircle) 단면을 정의한다.

좌표 규약:
  - G (중력중심)를 원점 (0, 0)에 배치
  - y축: 상방 양(+), x축: 우현 양(+)
  - 모든 형상은 Shapely Polygon으로 반환

교재 참조: White 유체역학 9판, 2.8절 (부력과 안정성)
"""

import numpy as np
from shapely.geometry import Polygon


class CrossSection:
    """부유체 단면 기본 클래스."""

    def __init__(self, name: str):
        self.name = name

    # ---------- 하위 클래스에서 구현 ----------
    def body_height(self) -> float:
        """단면의 총 높이 (keel → top)."""
        raise NotImplementedError

    def keel_coords_polygon(self) -> Polygon:
        """keel 기준 좌표(keel at y=0)의 Shapely Polygon."""
        raise NotImplementedError

    def default_KG(self) -> float:
        """균일 밀도일 때 keel로부터 G까지의 높이."""
        raise NotImplementedError

    def analytical_GM(self, s: float, kg_offset: float = 0.0) -> float:
        """해석적 소경사각 GM (가능한 경우에만 구현)."""
        raise NotImplementedError

    # ---------- 공통 메서드 ----------
    def get_polygon(self, kg_offset: float = 0.0) -> Polygon:
        """
        G를 원점에 놓은 좌표계의 Polygon 반환.

        Parameters
        ----------
        kg_offset : float
            KG 보정 비율. KG_actual = KG_default × (1 + kg_offset).
        """
        KG = self.default_KG() * (1 + kg_offset)
        poly = self.keel_coords_polygon()
        # keel 좌표 → G 중심 좌표: y → y - KG
        coords = [(x, y - KG) for x, y in poly.exterior.coords]
        return Polygon(coords)

    def get_KG(self, kg_offset: float = 0.0) -> float:
        return self.default_KG() * (1 + kg_offset)

    def total_area(self) -> float:
        return self.keel_coords_polygon().area


class RectSection(CrossSection):
    """
    사각형 단면.

    Parameters
    ----------
    b : float  — 폭 (m)
    h : float  — 높이 (m)

    Keel 좌표: 꼭짓점 (-b/2, 0), (b/2, 0), (b/2, h), (-b/2, h)
    KG = h/2 (균일 밀도)
    """

    def __init__(self, b: float, h: float):
        super().__init__("rectangle")
        self.b = b
        self.h = h

    def body_height(self):
        return self.h

    def keel_coords_polygon(self):
        b, h = self.b, self.h
        return Polygon([(-b/2, 0), (b/2, 0), (b/2, h), (-b/2, h)])

    def default_KG(self):
        return self.h / 2

    def analytical_GM(self, s, kg_offset=0.0):
        """
        교재 예제 2.12 공식:
          d = s·h,  KB = d/2,  BM = b²/(12d),  KG = (h/2)(1+offset)
          GM = KB + BM − KG
        """
        b, h = self.b, self.h
        d = s * h
        KB = d / 2
        BM = b**2 / (12 * d)
        KG = self.get_KG(kg_offset)
        return KB + BM - KG


class TriSection(CrossSection):
    """
    이등변 삼각형 단면 (꼭짓점이 아래, V자 선체).

    Parameters
    ----------
    alpha : float  — 반각 (radians)
    h     : float  — 높이 (m)

    Keel 좌표: 꼭짓점 (0, 0), 상단 (±h·tan(α), h)
    KG = 2h/3 (균일 밀도)
    """

    def __init__(self, alpha: float, h: float):
        super().__init__("triangle")
        self.alpha = alpha
        self.h = h

    def body_height(self):
        return self.h

    def keel_coords_polygon(self):
        alpha, h = self.alpha, self.h
        w = h * np.tan(alpha)
        return Polygon([(0, 0), (w, h), (-w, h)])

    def default_KG(self):
        return 2 * self.h / 3

    def analytical_GM(self, s, kg_offset=0.0):
        """
        삼각형 단면의 해석적 GM.

        흘수선 깊이: d = h·√s  (면적 ∝ z² 이므로)
        흘수선 폭: w_d = 2d·tan(α)
        I_O = w_d³ / 12
        V_sub = d²·tan(α)  (단위 길이)
        KB = 2d/3  (삼각형 도심)
        """
        alpha, h = self.alpha, self.h
        d = h * np.sqrt(s)
        w_d = 2 * d * np.tan(alpha)
        I_O = w_d**3 / 12
        V_sub = d**2 * np.tan(alpha)
        KB = 2 * d / 3  # 삼각형 도심은 꼭짓점에서 2/3 높이
        BM = I_O / V_sub
        KG = self.get_KG(kg_offset)
        return KB + BM - KG


class SemiCircSection(CrossSection):
    """
    반원형 단면 (곡면이 아래, 평면이 위).

    Parameters
    ----------
    R : float  — 반지름 (m)

    원 중심을 (0, R)에 놓으면:
      - 최하단(keel): y = 0
      - 평면(top):   y = R (지름 위치)
    KG = R − 4R/(3π) ≈ 0.576R (균일 밀도)
    """

    def __init__(self, R: float):
        super().__init__("semicircle")
        self.R = R

    def body_height(self):
        return self.R

    def keel_coords_polygon(self, n=64):
        R = self.R
        # 원 중심 (0, R), 하반원 θ: π → 2π
        angles = np.linspace(np.pi, 2 * np.pi, n + 1)
        x = R * np.cos(angles)
        y = R + R * np.sin(angles)
        coords = list(zip(x, y))
        return Polygon(coords)

    def default_KG(self):
        R = self.R
        return R - 4 * R / (3 * np.pi)

    def analytical_GM(self, s, kg_offset=0.0):
        """
        반원의 해석적 GM (수치적 근사).
        I_O, V_sub, KB를 수치 적분으로 계산.
        """
        from .hydrostatics import compute_gm_numerical
        return compute_gm_numerical(self, s, kg_offset)
