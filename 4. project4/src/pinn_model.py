"""PINN network for 2D steady incompressible Navier-Stokes.

Input  : (x, y)
Output : (u, v, p)

Choice: fully-connected with tanh activation. tanh has continuous 2nd derivatives,
which keeps PDE residuals well-behaved for autograd.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class PINN(nn.Module):
    def __init__(self, layers: list[int] | None = None) -> None:
        super().__init__()
        if layers is None:
            # CPU-friendly: 4 hidden layers x 40 neurons is enough for Poiseuille/Couette
            layers = [2, 40, 40, 40, 40, 3]
        modules: list[nn.Module] = []
        for i in range(len(layers) - 1):
            linear = nn.Linear(layers[i], layers[i + 1])
            nn.init.xavier_normal_(linear.weight)
            nn.init.zeros_(linear.bias)
            modules.append(linear)
            if i < len(layers) - 2:
                modules.append(nn.Tanh())
        self.net = nn.Sequential(*modules)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        inp = torch.cat([x, y], dim=-1)
        out = self.net(inp)
        u, v, p = out[..., 0:1], out[..., 1:2], out[..., 2:3]
        return u, v, p


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
