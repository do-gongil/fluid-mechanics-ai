"""
nozzle_solver.py
================
1차원 등엔트로피 + 운동량 + 에너지 방정식 기반 추력 솔버.

지배 방정식
-----------
1) 질량 보존 (정상 1D):
    ṁ = ρ V A = const   (모든 단면)

2) 에너지 보존 (단열, 정체엔탈피 보존):
    h0 = h + V^2/2 = cp T0   →   T/T0 = 1/(1 + (γ-1)/2 M^2)

3) 운동량 + 등엔트로피:
    P/P0 = (T/T0)^(γ/(γ-1))
    A/A* = (1/M) [ (2/(γ+1)) (1 + (γ-1)/2 M^2) ]^((γ+1)/(2(γ-1)))

추력 (운동량 방정식 1D):
    F_ideal = ṁ (V_e - V_in) + (P_e - P_atm) A_e
    F_real  = λ_div * ṁ V_e - ṁ V_in + (P_e - P_atm) A_e
        λ_div = 0.5 (1 + cos α)   (Rao 발산각 손실 계수, α: 발산 반각)

가정: 정상 1D 등엔트로피 코어 흐름 + 발산각에 의한 추력 손실만 보정.
충격파/마찰/경계층 미반영.
"""

from __future__ import annotations
import numpy as np
from scipy.optimize import brentq
from dataclasses import dataclass, field
from typing import Optional

from nozzle_geometry import NozzleGeometry


@dataclass
class FlowConditions:
    P0: float          # 정체압 [Pa]
    T0: float          # 정체온도 [K]
    m_dot: float       # 질량유량 [kg/s]
    P_atm: float = 101325.0  # 대기압 [Pa]
    gamma: float = 1.4
    R: float = 287.0   # 공기 [J/(kg·K)]; 로켓가스 근사 가능


@dataclass
class SolverResult:
    x: np.ndarray
    A: np.ndarray
    M: np.ndarray
    P: np.ndarray
    T: np.ndarray
    V: np.ndarray
    rho: np.ndarray
    F: float                # 추력 [N]
    M_exit: float
    P_exit: float
    V_exit: float
    V_in: float
    choked: bool
    valid: bool
    half_angle_deg: float = 0.0   # 발산 반각 [deg]
    lambda_div: float = 1.0        # 발산 손실 계수
    reason: str = ""


# 등엔트로피 관계식
def area_ratio(M: float, gamma: float = 1.4) -> float:
    """A/A* (등엔트로피)."""
    g = gamma
    term = (2.0 / (g + 1.0)) * (1.0 + (g - 1.0) / 2.0 * M * M)
    return (1.0 / M) * term ** ((g + 1.0) / (2.0 * (g - 1.0)))


def mach_from_area_ratio(AR: float, gamma: float = 1.4, supersonic: bool = True) -> float:
    """면적비 AR=A/A*로부터 Mach 수 역산. brentq."""
    if AR < 1.0 - 1e-9:
        raise ValueError(f"A/A* < 1 (={AR:.4f}): 등엔트로피 불가")
    if abs(AR - 1.0) < 1e-9:
        return 1.0
    f = lambda M: area_ratio(M, gamma) - AR
    if supersonic:
        return brentq(f, 1.0 + 1e-6, 50.0, xtol=1e-8)
    return brentq(f, 1e-4, 1.0 - 1e-6, xtol=1e-8)


def isentropic_T_ratio(M: float, gamma: float = 1.4) -> float:
    return 1.0 / (1.0 + (gamma - 1.0) / 2.0 * M * M)


def isentropic_P_ratio(M: float, gamma: float = 1.4) -> float:
    return isentropic_T_ratio(M, gamma) ** (gamma / (gamma - 1.0))


def choked_mass_flow(P0: float, T0: float, A_throat: float,
                     gamma: float = 1.4, R: float = 287.0) -> float:
    """초킹 시 최대 질량유량."""
    g = gamma
    return A_throat * P0 / np.sqrt(T0) * np.sqrt(g / R) * \
           (2.0 / (g + 1.0)) ** ((g + 1.0) / (2.0 * (g - 1.0)))


# 메인 솔버
def divergence_loss(geom: NozzleGeometry) -> tuple[float, float]:
    """노즐 발산부 반각과 Rao 발산 손실 계수 λ_div = 0.5(1+cos α)."""
    r_t = np.sqrt(geom.A_throat / np.pi)
    r_e = np.sqrt(geom.A_exit / np.pi)
    L_div = geom.L * (1.0 - geom.x_throat_frac)
    half_angle = np.arctan(max(r_e - r_t, 0.0) / L_div)
    lam = 0.5 * (1.0 + np.cos(half_angle))
    return float(half_angle), float(lam)


def solve_nozzle(geom: NozzleGeometry, flow: FlowConditions,
                 n_grid: int = 100,
                 use_div_loss: bool = True) -> SolverResult:
    """1D 등엔트로피 노즐 솔버. SolverResult 반환.

    use_div_loss=True 이면 운동량 추력에 Rao 발산 손실 λ_div 적용.
    """
    g = flow.gamma
    R = flow.R

    m_dot_max = choked_mass_flow(flow.P0, flow.T0, geom.A_throat, g, R)
    if flow.m_dot > m_dot_max * 1.0001:
        return SolverResult(
            x=np.array([]), A=np.array([]), M=np.array([]),
            P=np.array([]), T=np.array([]), V=np.array([]), rho=np.array([]),
            F=np.nan, M_exit=np.nan, P_exit=np.nan, V_exit=np.nan, V_in=np.nan,
            choked=False, valid=False,
            reason=f"required m_dot={flow.m_dot:.3f} > choked limit {m_dot_max:.3f}",
        )

    m_dot_eff = m_dot_max

    x, A = geom.grid(n_grid)
    AR = A / geom.A_throat
    x_t = geom.L * geom.x_throat_frac

    M = np.empty_like(x)
    for i, (xi, ari) in enumerate(zip(x, AR)):
        ari = max(ari, 1.0)
        sup = xi > x_t
        try:
            M[i] = mach_from_area_ratio(ari, g, supersonic=sup)
        except Exception:
            M[i] = 1.0

    T = flow.T0 * isentropic_T_ratio(M, g)
    P = flow.P0 * isentropic_P_ratio(M, g)
    a = np.sqrt(g * R * T)
    V = M * a
    rho = P / (R * T)

    V_exit = float(V[-1])
    V_in = float(V[0])
    P_exit = float(P[-1])
    A_exit = float(A[-1])

    half_ang, lam = divergence_loss(geom)
    if use_div_loss:
        F = lam * m_dot_eff * V_exit - m_dot_eff * V_in \
            + (P_exit - flow.P_atm) * A_exit
    else:
        F = m_dot_eff * (V_exit - V_in) + (P_exit - flow.P_atm) * A_exit

    return SolverResult(
        x=x, A=A, M=M, P=P, T=T, V=V, rho=rho,
        F=F, M_exit=float(M[-1]), P_exit=P_exit,
        V_exit=V_exit, V_in=V_in,
        choked=True, valid=bool(np.isfinite(F)),
        half_angle_deg=float(np.degrees(half_ang)),
        lambda_div=lam,
    )


# 보존법칙 검증 헬퍼
def check_mass_conservation(res: SolverResult) -> float:
    """모든 단면에서 ṁ = ρVA의 상대 표준편차 [%] 반환."""
    m_dot_local = res.rho * res.V * res.A
    return float(np.std(m_dot_local) / np.mean(m_dot_local) * 100)


def check_energy_conservation(res: SolverResult, T0: float,
                              gamma: float = 1.4, R: float = 287.0) -> float:
    """정체엔탈피 h0 = cp T + V^2/2 가 cp T0와 일치하는지 [%] 반환."""
    cp = gamma * R / (gamma - 1.0)
    h0_local = cp * res.T + 0.5 * res.V ** 2
    h0_ref = cp * T0
    return float(np.max(np.abs(h0_local - h0_ref)) / h0_ref * 100)


def check_throat_mach(res: SolverResult, geom: NozzleGeometry) -> float:
    """솔버가 목 위치(x_throat_frac)에서 M=1을 재현하는지 [%] 반환."""
    x_t = geom.L * geom.x_throat_frac
    i_t = int(np.argmin(np.abs(res.x - x_t)))
    return float(abs(res.M[i_t] - 1.0) * 100)



# 이상 추력계수 (검증용)
def ideal_thrust_coefficient(P0: float, P_exit: float, P_atm: float,
                             A_exit: float, A_throat: float,
                             gamma: float = 1.4) -> float:
    """이상 추력계수 C_F (Sutton, Rocket Propulsion Elements).

    C_F = sqrt[ 2γ²/(γ-1) * (2/(γ+1))^((γ+1)/(γ-1)) * (1-(Pe/P0)^((γ-1)/γ)) ]
          + (Pe-Pa)/P0 * Ae/At
    """
    g = gamma
    term1 = 2.0 * g * g / (g - 1.0)
    term2 = (2.0 / (g + 1.0)) ** ((g + 1.0) / (g - 1.0))
    term3 = 1.0 - (P_exit / P0) ** ((g - 1.0) / g)
    momentum = np.sqrt(term1 * term2 * term3)
    pressure = (P_exit - P_atm) / P0 * (A_exit / A_throat)
    return momentum + pressure
