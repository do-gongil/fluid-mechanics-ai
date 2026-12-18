"""Analytical solutions for 2D steady incompressible Navier-Stokes test cases.

Reference: White, *Fluid Mechanics*, 9th Ed., §4.10 (exact solutions of N-S).

Non-dimensional form (see docs/physics_spec.md):
    Poiseuille:  u = 1 - y^2,  v = 0,  p = p0 - (2/Re) * x
                 domain x in [0, L], y in [-1, 1]
    Couette:     u = y,        v = 0,  p = const
                 domain x in [0, L], y in [0, 1]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# Analytical solutions
# ---------------------------------------------------------------------------

def poiseuille_exact(
    x: np.ndarray,
    y: np.ndarray,
    Re: float = 100.0,
    p0: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Plane Poiseuille flow between parallel plates at y = +/- 1.

    Non-dimensional (h = 1, U_c = U_max).
    u(y) = 1 - y^2,  v = 0,  dp/dx = -2/Re.
    """
    u = 1.0 - y ** 2
    v = np.zeros_like(x) if x.shape == y.shape else np.zeros_like(y)
    v = v + 0.0 * x  # broadcast safety
    p = p0 - (2.0 / Re) * x
    return u, v, p


def couette_exact(
    x: np.ndarray,
    y: np.ndarray,
    Uw: float = 1.0,
    p0: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Plane Couette flow: lower wall at rest (y=0), upper wall (y=1) moving at Uw.

    u(y) = Uw * y,  v = 0,  p = p0 (constant).
    """
    u = Uw * y
    v = np.zeros_like(u)
    p = p0 * np.ones_like(u)
    # broadcast x dependence (none, but keep shape consistent with grid)
    p = p + 0.0 * x
    return u, v, p


# ---------------------------------------------------------------------------
# PDE residual checker (sanity verification)
# ---------------------------------------------------------------------------

@dataclass
class ResidualReport:
    case: str
    continuity_max: float
    momentum_x_max: float
    momentum_y_max: float

    def passes(self, tol: float = 1e-3) -> bool:
        return (
            self.continuity_max < tol
            and self.momentum_x_max < tol
            and self.momentum_y_max < tol
        )

    def __str__(self) -> str:  # pragma: no cover
        return (
            f"[{self.case}] sanity check\n"
            f"  max|continuity|  = {self.continuity_max:.2e}\n"
            f"  max|momentum_x|  = {self.momentum_x_max:.2e}\n"
            f"  max|momentum_y|  = {self.momentum_y_max:.2e}"
        )


def _central_diff(field: np.ndarray, h: float, axis: int) -> np.ndarray:
    """2nd-order central difference on a uniform grid (one-sided at edges)."""
    return np.gradient(field, h, axis=axis, edge_order=2)


def check_residuals(
    case: str,
    X: np.ndarray,
    Y: np.ndarray,
    U: np.ndarray,
    V: np.ndarray,
    P: np.ndarray,
    Re: float,
) -> ResidualReport:
    """Plug the analytical (U, V, P) back into N-S and check residuals are ~0.

    Uses central finite differences on the (X, Y) tensor grid.
    Edges are excluded from the max statistics to avoid one-sided FD error.
    """
    dx = X[0, 1] - X[0, 0]
    dy = Y[1, 0] - Y[0, 0]

    u_x = _central_diff(U, dx, axis=1)
    u_y = _central_diff(U, dy, axis=0)
    v_x = _central_diff(V, dx, axis=1)
    v_y = _central_diff(V, dy, axis=0)
    p_x = _central_diff(P, dx, axis=1)
    p_y = _central_diff(P, dy, axis=0)

    u_xx = _central_diff(u_x, dx, axis=1)
    u_yy = _central_diff(u_y, dy, axis=0)
    v_xx = _central_diff(v_x, dx, axis=1)
    v_yy = _central_diff(v_y, dy, axis=0)

    r_c = u_x + v_y
    r_m1 = U * u_x + V * u_y + p_x - (1.0 / Re) * (u_xx + u_yy)
    r_m2 = U * v_x + V * v_y + p_y - (1.0 / Re) * (v_xx + v_yy)

    # exclude 2-cell boundary on each side (FD edge error)
    s = (slice(2, -2), slice(2, -2))
    return ResidualReport(
        case=case,
        continuity_max=float(np.max(np.abs(r_c[s]))),
        momentum_x_max=float(np.max(np.abs(r_m1[s]))),
        momentum_y_max=float(np.max(np.abs(r_m2[s]))),
    )


# ---------------------------------------------------------------------------
# Grid + dataset generation
# ---------------------------------------------------------------------------

def make_grid(
    case: str,
    nx: int = 50,
    ny: int = 50,
    L: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a uniform validation grid matching docs/validation_protocol.md."""
    if case == "poiseuille":
        x = np.linspace(0.0, L, nx)
        y = np.linspace(-1.0, 1.0, ny)
    elif case == "couette":
        x = np.linspace(0.0, L, nx)
        y = np.linspace(0.0, 1.0, ny)
    else:
        raise ValueError(f"unknown case: {case}")
    X, Y = np.meshgrid(x, y, indexing="xy")
    return X, Y


def generate_dataset(case: str, nx: int, ny: int, Re: float, out_path: Path) -> ResidualReport:
    X, Y = make_grid(case, nx=nx, ny=ny)
    if case == "poiseuille":
        U, V, P = poiseuille_exact(X, Y, Re=Re)
    elif case == "couette":
        U, V, P = couette_exact(X, Y, Uw=1.0)
    else:
        raise ValueError(f"unknown case: {case}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        X=X, Y=Y, U=U, V=V, P=P,
        Re=np.array([Re]),
        case=np.array(case),
    )

    return check_residuals(case, X, Y, U, V, P, Re)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate analytical N-S validation grids.")
    parser.add_argument("--case", choices=["poiseuille", "couette", "both"], default="both")
    parser.add_argument("--nx", type=int, default=50)
    parser.add_argument("--ny", type=int, default=50)
    parser.add_argument("--re", type=float, default=100.0)
    parser.add_argument("--out", type=str, default="data")
    args = parser.parse_args(argv)

    out_dir = Path(args.out)
    cases = ["poiseuille", "couette"] if args.case == "both" else [args.case]

    reports = []
    for c in cases:
        out_file = out_dir / f"{c}_exact.npz"
        report = generate_dataset(c, args.nx, args.ny, args.re, out_file)
        print(report)
        print(f"  saved -> {out_file}")
        reports.append(report)

    all_pass = all(r.passes(tol=1e-3) for r in reports)
    print()
    print(("PASS" if all_pass else "FAIL") + " - PDE residual sanity check")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
