"""Sampling utilities: collocation (LHS), boundary points, pressure anchor."""

from __future__ import annotations

import numpy as np
import torch
from scipy.stats import qmc


def lhs_collocation(
    n: int,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    seed: int = 42,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Latin Hypercube Sampling over a rectangular domain.

    Returns a tensor of shape (n, 2) with columns (x, y), requires_grad=True,
    placed on `device`.
    """
    sampler = qmc.LatinHypercube(d=2, seed=seed)
    pts = sampler.random(n)  # in [0, 1]^2
    pts[:, 0] = x_range[0] + pts[:, 0] * (x_range[1] - x_range[0])
    pts[:, 1] = y_range[0] + pts[:, 1] * (y_range[1] - y_range[0])
    t = torch.tensor(pts, dtype=torch.float32, device=device)
    t.requires_grad_(True)
    return t


def boundary_points(
    case: str,
    n_per_wall: int = 80,
    L: float = 1.0,
    Re: float = 100.0,
    device: str | torch.device = "cpu",
) -> dict[str, torch.Tensor]:
    """Generate boundary points + target values for Poiseuille or Couette.

    To make the problem well-posed (and avoid the trivial u=v=0 minimum),
    we specify the inlet velocity profile u(0, y) along with no-slip walls.
    """
    def _T(*arrs):
        return torch.tensor(np.stack(arrs, axis=-1), dtype=torch.float32, device=device)
    _t = lambda a: torch.tensor(a, dtype=torch.float32, device=device)

    if case == "poiseuille":
        x_w = np.linspace(0.0, L, n_per_wall)
        y_top = np.full_like(x_w, +1.0)
        y_bot = np.full_like(x_w, -1.0)
        # walls: u=v=0
        # inlet: u(y) = 1 - y^2, v=0   (parabolic Poiseuille profile)
        y_in = np.linspace(-1.0, 1.0, n_per_wall)
        x_in = np.zeros_like(y_in)
        u_in = 1.0 - y_in ** 2
        v_in = np.zeros_like(y_in)
        # outlet: v=0; pressure anchored to exact value (-2/Re)*L
        y_out = y_in.copy()
        x_out = np.full_like(y_out, L)
        v_out = np.zeros_like(y_out)
        p_out = -2.0 / Re * L * np.ones_like(y_out)

        return {
            "top": {"xy": _T(x_w, y_top),  "u": _t(np.zeros_like(x_w)), "v": _t(np.zeros_like(x_w))},
            "bot": {"xy": _T(x_w, y_bot),  "u": _t(np.zeros_like(x_w)), "v": _t(np.zeros_like(x_w))},
            "inlet":  {"xy": _T(x_in, y_in),  "u": _t(u_in), "v": _t(v_in)},
            "outlet": {"xy": _T(x_out, y_out), "v": _t(v_out), "p": _t(p_out)},
        }

    if case == "couette":
        x_w = np.linspace(0.0, L, n_per_wall)
        y_top = np.full_like(x_w, 1.0)
        y_bot = np.zeros_like(x_w)
        # walls: top u=1, bot u=0
        # inlet: u(y) = y, v=0   (linear Couette profile)
        y_in = np.linspace(0.0, 1.0, n_per_wall)
        x_in = np.zeros_like(y_in)
        u_in = y_in.copy()
        v_in = np.zeros_like(y_in)
        y_out = y_in.copy()
        x_out = np.full_like(y_out, L)
        v_out = np.zeros_like(y_out)

        return {
            "top": {"xy": _T(x_w, y_top),  "u": _t(np.ones_like(x_w)),  "v": _t(np.zeros_like(x_w))},
            "bot": {"xy": _T(x_w, y_bot),  "u": _t(np.zeros_like(x_w)), "v": _t(np.zeros_like(x_w))},
            "inlet":  {"xy": _T(x_in, y_in),  "u": _t(u_in), "v": _t(v_in)},
            "outlet": {"xy": _T(x_out, y_out), "v": _t(v_out)},
        }

    raise ValueError(f"unknown case: {case}")


def pressure_anchor(
    case: str,
    L: float = 1.0,
    Re: float = 100.0,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, float]:
    """Single anchor point fixing the pressure gauge."""
    if case == "poiseuille":
        xy = torch.tensor([[L / 2.0, 0.0]], dtype=torch.float32, device=device)
        p_value = -2.0 / Re * (L / 2.0)
    elif case == "couette":
        xy = torch.tensor([[L / 2.0, 0.5]], dtype=torch.float32, device=device)
        p_value = 0.0
    else:
        raise ValueError(f"unknown case: {case}")
    return xy, float(p_value)
