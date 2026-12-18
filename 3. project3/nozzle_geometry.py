"""
nozzle_geometry.py
==================
수축-확대(De Laval) 노즐의 1차원 면적 분포 A(x) 정의.

입구(x=0) → 목(x=x_t) → 출구(x=L)로 이어지는 매끄러운 형상을
코사인 보간으로 생성한다. 목 위치는 길이의 35% 지점 (전형적 설계).
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass


@dataclass
class NozzleGeometry:
    A_in: float       # 입구 면적 [m^2]
    A_throat: float   # 목 면적 [m^2]
    A_exit: float     # 출구 면적 [m^2]
    L: float          # 노즐 길이 [m]
    x_throat_frac: float = 0.35  # 목 위치 (길이 비율)

    def __post_init__(self):
        if min(self.A_in, self.A_throat, self.A_exit, self.L) <= 0:
            raise ValueError("모든 기하 파라미터는 양수여야 합니다.")
        if self.A_throat > self.A_in or self.A_throat > self.A_exit:
            raise ValueError("목 면적은 입구/출구보다 작아야 합니다.")

    def area(self, x: np.ndarray) -> np.ndarray:
        """위치 x [0,L]에서 단면적 A(x)."""
        x = np.asarray(x, dtype=float)
        x_t = self.L * self.x_throat_frac
        A = np.empty_like(x)

        # 수축부: 코사인 보간 A_in -> A_throat
        mask_c = x <= x_t
        xi = x[mask_c] / x_t  # 0 -> 1
        A[mask_c] = self.A_throat + 0.5 * (self.A_in - self.A_throat) * (1 + np.cos(np.pi * xi))

        # 확대부: 코사인 보간 A_throat -> A_exit
        mask_d = ~mask_c
        xi = (x[mask_d] - x_t) / (self.L - x_t)
        A[mask_d] = self.A_throat + 0.5 * (self.A_exit - self.A_throat) * (1 - np.cos(np.pi * xi))
        return A

    def grid(self, n: int = 200):
        """등간격 그리드 + 목 위치 강제 삽입 (목에서 A=A_throat 정확)."""
        x_t = self.L * self.x_throat_frac
        x_lin = np.linspace(0.0, self.L, n)
        x = np.sort(np.unique(np.concatenate([x_lin, [x_t]])))
        return x, self.area(x)
