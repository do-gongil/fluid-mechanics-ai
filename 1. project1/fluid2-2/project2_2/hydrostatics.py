"""
hydrostatics.py — 부력, 부심, 메타센터 높이(GM), 복원 암(GZ) 계산
================================================================
교재 식 (2.37):  GM = I_O / V_sub − GB
대경사각에서는 Shapely 기반 기하학적 절단으로 GZ를 직접 계산한다.

교재 참조: White 유체역학 9판, 2.8절
"""

import numpy as np
from scipy.optimize import brentq
from shapely.geometry import Polygon, box
from shapely.affinity import rotate as shapely_rotate


# ═══════════════════════════════════════════
# 1. 소경사각 GM (해석적 / 수치적)
# ═══════════════════════════════════════════

def compute_gm_numerical(section, s: float, kg_offset: float = 0.0) -> float:
    """
    임의 단면에 대한 소경사각 GM을 수치적으로 계산.

    절차:
      1. keel 좌표에서 흘수선 높이 d 결정 (부력 = 무게 조건)
      2. 흘수선에서의 수면 폭 → I_O 계산
      3. 잠긴 영역의 면적/도심 → V_sub, KB 계산
      4. GM = KB + BM − KG
    """
    poly_keel = section.keel_coords_polygon()
    A_total = poly_keel.area
    A_target = s * A_total  # 필요 잠긴 면적

    # 흘수선 높이 d 탐색 (이분법)
    y_min = poly_keel.bounds[1]
    y_max = poly_keel.bounds[3]

    def area_error(y_w):
        clip = box(-1e6, -1e6, 1e6, y_w)
        sub = poly_keel.intersection(clip)
        return sub.area - A_target

    d = brentq(area_error, y_min + 1e-10, y_max - 1e-10, xtol=1e-12)

    # 잠긴 영역
    clip = box(-1e6, -1e6, 1e6, d)
    submerged = poly_keel.intersection(clip)
    V_sub = submerged.area  # 단위 길이당 체적 = 면적
    KB = submerged.centroid.y  # keel 기준 부심 높이

    # 흘수선 면적의 관성모멘트 I_O
    # 흘수선에서의 수면 폭 구하기: y = d에서의 교차 폭
    waterline = box(-1e6, d - 1e-6, 1e6, d + 1e-6)
    wl_inter = poly_keel.intersection(waterline)
    if wl_inter.is_empty:
        return 0.0
    w = wl_inter.bounds[2] - wl_inter.bounds[0]  # 수면 폭
    I_O = w**3 / 12  # 직사각형 수면 근사

    # GM 계산
    BM = I_O / V_sub
    KG = section.get_KG(kg_offset)
    GM = KB + BM - KG

    return GM


# ═══════════════════════════════════════════
# 2. 대경사각 GZ (Shapely 기하학적 방법)
# ═══════════════════════════════════════════

def compute_gz(section, s: float, theta_deg: float,
               kg_offset: float = 0.0) -> dict:
    """
    임의 경사각 θ에서 복원 암 GZ를 계산.

    절차:
      1. G 중심 좌표계에서 물체 Polygon 생성
      2. θ만큼 회전 (G 기준)
      3. 이분법으로 흘수선 높이 결정 (잠긴 면적 = s × 전체 면적)
      4. 잠긴 영역의 도심 B' 계산
      5. GZ = B'.x (G가 원점이므로)

    Returns
    -------
    dict with keys:
      'GZ'         : 복원 암 (양수 = 복원, 음수 = 전복)
      'theta'      : 경사각 (degrees)
      'waterline'  : 흘수선 y 좌표
      'B_prime'    : 부심 좌표 (x, y)
      'G'          : 중력중심 (0, 0)
      'body_poly'  : 회전된 물체 Polygon
      'sub_poly'   : 잠긴 영역 Polygon
    """
    body = section.get_polygon(kg_offset)
    A_total = body.area
    A_target = s * A_total

    # θ 회전 (shapely는 반시계방향 양수, 우현 기울임은 시계방향 = 음수)
    if abs(theta_deg) < 1e-10:
        rotated = body
    else:
        rotated = shapely_rotate(body, -theta_deg, origin=(0, 0))

    y_min_r = rotated.bounds[1]
    y_max_r = rotated.bounds[3]

    # 흘수선 탐색
    def area_error(y_w):
        clip = box(-1e6, -1e6, 1e6, y_w)
        sub = rotated.intersection(clip)
        if sub.is_empty:
            return -A_target
        return sub.area - A_target

    # 면적 함수가 단조증가이므로 brentq 적용
    try:
        y_w = brentq(area_error, y_min_r - 0.01, y_max_r + 0.01, xtol=1e-10)
    except ValueError:
        y_w = (y_min_r + y_max_r) / 2

    # 잠긴 영역 계산
    clip = box(-1e6, -1e6, 1e6, y_w)
    sub = rotated.intersection(clip)

    if sub.is_empty or sub.area < 1e-12:
        return {
            'GZ': 0.0, 'theta': theta_deg, 'waterline': y_w,
            'B_prime': (0, 0), 'G': (0, 0),
            'body_poly': rotated, 'sub_poly': None,
        }

    B_prime = (sub.centroid.x, sub.centroid.y)
    GZ = B_prime[0]  # G는 원점이므로

    return {
        'GZ': GZ,
        'theta': theta_deg,
        'waterline': y_w,
        'B_prime': B_prime,
        'G': (0.0, 0.0),
        'body_poly': rotated,
        'sub_poly': sub,
    }


# ═══════════════════════════════════════════
# 3. GZ 곡선 (복원 암 vs 경사각)
# ═══════════════════════════════════════════

def compute_gz_curve(section, s: float, kg_offset: float = 0.0,
                     theta_max: float = 60.0, n_points: int = 121) -> dict:
    """
    경사각 0° ~ theta_max까지의 GZ 곡선 계산.

    Returns
    -------
    dict with keys:
      'thetas'  : 경사각 배열 (degrees)
      'GZ'      : GZ 값 배열
      'GM_eq'   : 등가 GM 배열 (GZ/sin(θ))
      'details' : 각 경사각별 상세 결과 리스트
    """
    thetas = np.linspace(0, theta_max, n_points)
    GZ_arr = np.zeros(n_points)
    GM_eq_arr = np.zeros(n_points)
    details = []

    for i, theta in enumerate(thetas):
        result = compute_gz(section, s, theta, kg_offset)
        GZ_arr[i] = result['GZ']
        details.append(result)

        if abs(theta) > 1e-6:
            GM_eq_arr[i] = result['GZ'] / np.sin(np.radians(theta))
        else:
            # θ→0 극한: GM_eq = GM
            GM_eq_arr[i] = compute_gm_numerical(section, s, kg_offset)

    return {
        'thetas': thetas,
        'GZ': GZ_arr,
        'GM_eq': GM_eq_arr,
        'details': details,
    }
