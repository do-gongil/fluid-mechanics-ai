"""PDE residual + boundary loss for 2D steady incompressible Navier-Stokes.

All derivatives are computed by torch.autograd.grad (automatic differentiation).
"""

from __future__ import annotations

import torch

from pinn_model import PINN


def _grad(out: torch.Tensor, inp: torch.Tensor) -> torch.Tensor:
    """First-order gradient via autograd."""
    g = torch.autograd.grad(
        out, inp,
        grad_outputs=torch.ones_like(out),
        retain_graph=True,
        create_graph=True,
    )[0]
    return g


def pde_residuals(
    model: PINN, xy: torch.Tensor, Re: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (continuity, momentum-x, momentum-y) residuals at collocation points."""
    x = xy[:, 0:1]
    y = xy[:, 1:2]
    # forward
    u, v, p = model(x, y)
    # first derivatives
    u_x = _grad(u, x);  u_y = _grad(u, y)
    v_x = _grad(v, x);  v_y = _grad(v, y)
    p_x = _grad(p, x);  p_y = _grad(p, y)
    # second derivatives
    u_xx = _grad(u_x, x); u_yy = _grad(u_y, y)
    v_xx = _grad(v_x, x); v_yy = _grad(v_y, y)

    r_c  = u_x + v_y
    r_m1 = u * u_x + v * u_y + p_x - (1.0 / Re) * (u_xx + u_yy)
    r_m2 = u * v_x + v * v_y + p_y - (1.0 / Re) * (v_xx + v_yy)
    return r_c, r_m1, r_m2


def boundary_loss(model: PINN, bc: dict) -> torch.Tensor:
    """MSE of (u, v, p) targets on each boundary group when provided."""
    loss = torch.zeros((), dtype=torch.float32, device=bc["top"]["xy"].device)
    for key, group in bc.items():
        xy = group["xy"]
        x = xy[:, 0:1]; y = xy[:, 1:2]
        u_pred, v_pred, p_pred = model(x, y)
        if "u" in group:
            loss = loss + torch.mean((u_pred.squeeze(-1) - group["u"]) ** 2)
        if "v" in group:
            loss = loss + torch.mean((v_pred.squeeze(-1) - group["v"]) ** 2)
        if "p" in group:
            loss = loss + torch.mean((p_pred.squeeze(-1) - group["p"]) ** 2)
    return loss


def anchor_loss(model: PINN, anchor_xy: torch.Tensor, anchor_p: float) -> torch.Tensor:
    """Single-point pressure anchor to remove constant degree of freedom."""
    x = anchor_xy[:, 0:1]; y = anchor_xy[:, 1:2]
    _, _, p_pred = model(x, y)
    return (p_pred.squeeze() - anchor_p) ** 2


def total_loss(
    model: PINN,
    collocation_xy: torch.Tensor,
    bc: dict,
    anchor_xy: torch.Tensor,
    anchor_p: float,
    Re: float,
    lam_c: float = 1.0,
    lam_m: float = 1.0,
    lam_bc: float = 10.0,
    lam_p: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute total weighted loss and return component dict for logging."""
    r_c, r_m1, r_m2 = pde_residuals(model, collocation_xy, Re)
    L_c  = torch.mean(r_c ** 2)
    L_m1 = torch.mean(r_m1 ** 2)
    L_m2 = torch.mean(r_m2 ** 2)
    L_m  = L_m1 + L_m2
    L_bc = boundary_loss(model, bc)
    L_p  = anchor_loss(model, anchor_xy, anchor_p)

    L = lam_c * L_c + lam_m * L_m + lam_bc * L_bc + lam_p * L_p

    components = {
        "L_total": float(L.detach()),
        "L_c":     float(L_c.detach()),
        "L_m":     float(L_m.detach()),
        "L_bc":    float(L_bc.detach()),
        "L_p":     float(L_p.detach()),
    }
    return L, components
