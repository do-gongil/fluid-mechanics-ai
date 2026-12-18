"""Validation metrics: L2 relative error, mean divergence."""

from __future__ import annotations

import numpy as np
import torch

from pinn_model import PINN


def predict_on_grid(model: PINN, X: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Forward-pass over a numpy grid; returns (U, V, P) as numpy arrays."""
    model.eval()
    dev = next(model.parameters()).device
    with torch.no_grad():
        x = torch.tensor(X.reshape(-1, 1), dtype=torch.float32, device=dev)
        y = torch.tensor(Y.reshape(-1, 1), dtype=torch.float32, device=dev)
        u, v, p = model(x, y)
    U = u.cpu().numpy().reshape(X.shape)
    V = v.cpu().numpy().reshape(X.shape)
    P = p.cpu().numpy().reshape(X.shape)
    return U, V, P


def l2_error(pred: np.ndarray, exact: np.ndarray) -> float:
    """Relative L2 error if exact is non-trivial, else absolute RMSE."""
    denom = np.sqrt(np.mean(exact ** 2))
    if denom < 1e-12:
        return float(np.sqrt(np.mean((pred - exact) ** 2)))
    return float(np.sqrt(np.mean((pred - exact) ** 2)) / denom)


def pressure_l2_error(pred: np.ndarray, exact: np.ndarray) -> float:
    """Pressure compare after removing mean offset (gauge invariance)."""
    p1 = pred - pred.mean()
    p2 = exact - exact.mean()
    return l2_error(p1, p2)


def mean_divergence(model: PINN, X: np.ndarray, Y: np.ndarray) -> float:
    """Mean |du/dx + dv/dy| over the validation grid (autograd)."""
    model.eval()
    dev = next(model.parameters()).device
    x = torch.tensor(X.reshape(-1, 1), dtype=torch.float32, device=dev, requires_grad=True)
    y = torch.tensor(Y.reshape(-1, 1), dtype=torch.float32, device=dev, requires_grad=True)
    u, v, _ = model(x, y)
    u_x = torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u),
                              retain_graph=True, create_graph=False)[0]
    v_y = torch.autograd.grad(v, y, grad_outputs=torch.ones_like(v),
                              retain_graph=False, create_graph=False)[0]
    div = u_x + v_y
    return float(torch.mean(torch.abs(div)).detach().cpu())


def evaluate_run(
    model: PINN,
    exact_npz_path: str,
) -> dict[str, float]:
    """Compute all validation metrics for a trained model against analytical data."""
    d = np.load(exact_npz_path, allow_pickle=True)
    X, Y = d["X"], d["Y"]
    U_ex, V_ex, P_ex = d["U"], d["V"], d["P"]

    U_pr, V_pr, P_pr = predict_on_grid(model, X, Y)
    div_mean = mean_divergence(model, X, Y)

    return {
        "L2_u":  l2_error(U_pr, U_ex) * 100,            # %
        "L2_v":  float(np.sqrt(np.mean((V_pr - V_ex) ** 2))),  # absolute (V=0 exactly)
        "L2_p":  pressure_l2_error(P_pr, P_ex) * 100,   # %
        "mean_div": div_mean,
        "max_abs_u_err": float(np.max(np.abs(U_pr - U_ex))),
        "max_abs_p_err": float(np.max(np.abs((P_pr - P_pr.mean()) - (P_ex - P_ex.mean())))),
    }
