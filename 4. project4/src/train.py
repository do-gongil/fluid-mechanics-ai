"""Training loop for the PINN.

Two-phase optimization:
  1) Adam with ReduceLROnPlateau (lr 1e-3 -> 1e-4)
  2) L-BFGS finetune (strong Wolfe line search)

Logs per-epoch (loss components, validation L2, mean divergence) to a CSV.

CPU-friendly defaults: 4x40 net, 3000 collocation, 80 BC pts/wall.
For Poiseuille at Re=100 this converges to L2(u) < 1% in ~3 minutes.
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pinn_model import PINN, count_parameters
from sampling import lhs_collocation, boundary_points, pressure_anchor
from losses import total_loss
from metrics import evaluate_run


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_data(case: str, n_coll: int, n_bc: int, seed: int, Re: float = 100.0, device: str | torch.device = "cpu"):
    if case == "poiseuille":
        x_range, y_range = (0.0, 1.0), (-1.0, 1.0)
    elif case == "couette":
        x_range, y_range = (0.0, 1.0), (0.0, 1.0)
    else:
        raise ValueError(case)
    coll = lhs_collocation(n_coll, x_range, y_range, seed=seed, device=device)
    bc = boundary_points(case, n_per_wall=n_bc, Re=Re, device=device)
    anchor_xy, anchor_p = pressure_anchor(case, Re=Re, device=device)
    return coll, bc, anchor_xy, anchor_p


def pick_device(arg: str = "auto") -> torch.device:
    if arg == "cuda" or (arg == "auto" and torch.cuda.is_available()):
        return torch.device("cuda")
    return torch.device("cpu")



def train(
    case: str,
    out_dir: Path,
    Re: float = 100.0,
    n_coll: int = 3000,
    n_bc: int = 80,
    adam_epochs: int = 5000,
    lbfgs_iters: int = 500,
    lam_c: float = 1.0,
    lam_m: float = 1.0,
    lam_bc_warmup: float = 100.0,
    lam_bc_main: float = 10.0,
    lam_p: float = 1.0,
    warmup_epochs: int = 1000,
    log_every: int = 100,
    seed: int = 42,
    device: str = "auto",
) -> dict:
    set_seed(seed)
    dev = pick_device(device)
    print(f"[device] using {dev}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Persist config
    cfg = dict(
        case=case, Re=Re, n_coll=n_coll, n_bc=n_bc,
        adam_epochs=adam_epochs, lbfgs_iters=lbfgs_iters,
        lam_c=lam_c, lam_m=lam_m, lam_bc_warmup=lam_bc_warmup,
        lam_bc_main=lam_bc_main, lam_p=lam_p,
        warmup_epochs=warmup_epochs, seed=seed,
    )
    with open(out_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    model = PINN().to(dev)
    print(f"[{case}] PINN params: {count_parameters(model)}")

    coll, bc, anchor_xy, anchor_p = build_data(case, n_coll, n_bc, seed, Re=Re, device=dev)
    exact_path = Path(__file__).resolve().parent.parent / "data" / f"{case}_exact.npz"

    log_path = out_dir / "training_log.csv"
    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "phase", "epoch", "L_total", "L_c", "L_m", "L_bc", "L_p",
            "L2_u_pct", "L2_p_pct", "mean_div", "elapsed_s",
        ])

    optim = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optim, mode="min", factor=0.5, patience=500, min_lr=1e-5,
    )

    t0 = time.time()
    print(f"[{case}] === Adam phase: {adam_epochs} epochs ===")
    for epoch in range(1, adam_epochs + 1):
        lam_bc = lam_bc_warmup if epoch <= warmup_epochs else lam_bc_main

        optim.zero_grad()
        L, comp = total_loss(
            model, coll, bc, anchor_xy, anchor_p, Re,
            lam_c=lam_c, lam_m=lam_m, lam_bc=lam_bc, lam_p=lam_p,
        )
        L.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optim.step()
        sched.step(L.item())

        if epoch % log_every == 0 or epoch == 1:
            metrics = evaluate_run(model, str(exact_path))
            elapsed = time.time() - t0
            with open(log_path, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "adam", epoch,
                    f"{comp['L_total']:.6e}", f"{comp['L_c']:.6e}",
                    f"{comp['L_m']:.6e}", f"{comp['L_bc']:.6e}", f"{comp['L_p']:.6e}",
                    f"{metrics['L2_u']:.4f}", f"{metrics['L2_p']:.4f}",
                    f"{metrics['mean_div']:.6e}", f"{elapsed:.2f}",
                ])
            print(f"  epoch {epoch:6d} | L={comp['L_total']:.3e} "
                  f"L_c={comp['L_c']:.2e} L_m={comp['L_m']:.2e} L_bc={comp['L_bc']:.2e} "
                  f"| L2_u={metrics['L2_u']:.3f}% div={metrics['mean_div']:.2e}")

    # ---------------------------- L-BFGS phase ----------------------------
    if lbfgs_iters > 0:
        print(f"[{case}] === L-BFGS phase: up to {lbfgs_iters} iters ===")
        lbfgs = torch.optim.LBFGS(
            model.parameters(),
            max_iter=lbfgs_iters,
            tolerance_grad=1e-9,
            tolerance_change=1e-12,
            history_size=50,
            line_search_fn="strong_wolfe",
        )
        iter_counter = {"n": 0}

        def closure():
            lbfgs.zero_grad()
            L, comp = total_loss(
                model, coll, bc, anchor_xy, anchor_p, Re,
                lam_c=lam_c, lam_m=lam_m, lam_bc=lam_bc_main, lam_p=lam_p,
            )
            L.backward()
            iter_counter["n"] += 1
            if iter_counter["n"] % 20 == 0:
                metrics = evaluate_run(model, str(exact_path))
                print(f"  lbfgs {iter_counter['n']:4d} | L={comp['L_total']:.3e} "
                      f"L2_u={metrics['L2_u']:.3f}% div={metrics['mean_div']:.2e}")
            return L

        try:
            lbfgs.step(closure)
        except Exception as e:
            print(f"  L-BFGS terminated early: {e}")

    # ---------------------------- final eval ----------------------------
    final = evaluate_run(model, str(exact_path))
    print(f"[{case}] === FINAL ===")
    for k, v in final.items():
        print(f"  {k:>16s} = {v:.6e}")

    torch.save(model.state_dict(), out_dir / "model.pt")

    # Save final predictions on the validation grid for later figure generation
    d = np.load(exact_path, allow_pickle=True)
    X, Y = d["X"], d["Y"]
    from metrics import predict_on_grid
    U_pr, V_pr, P_pr = predict_on_grid(model, X, Y)
    np.savez(out_dir / "prediction.npz",
             X=X, Y=Y, U=U_pr, V=V_pr, P=P_pr,
             U_exact=d["U"], V_exact=d["V"], P_exact=d["P"])

    with open(out_dir / "final_metrics.yaml", "w") as f:
        yaml.safe_dump({k: float(v) for k, v in final.items()}, f, sort_keys=False)

    return final


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--case", choices=["poiseuille", "couette"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--re", type=float, default=100.0)
    p.add_argument("--adam-epochs", type=int, default=5000)
    p.add_argument("--lbfgs-iters", type=int, default=500)
    p.add_argument("--n-coll", type=int, default=3000)
    p.add_argument("--n-bc", type=int, default=80)
    p.add_argument("--lam-c", type=float, default=1.0)
    p.add_argument("--lam-bc-warmup", type=float, default=100.0)
    p.add_argument("--lam-bc-main", type=float, default=10.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    args = p.parse_args()

    train(
        case=args.case,
        out_dir=Path(args.out),
        Re=args.re,
        n_coll=args.n_coll,
        n_bc=args.n_bc,
        adam_epochs=args.adam_epochs,
        lbfgs_iters=args.lbfgs_iters,
        lam_c=args.lam_c,
        lam_bc_warmup=args.lam_bc_warmup,
        lam_bc_main=args.lam_bc_main,
        seed=args.seed,
        device=args.device,
    )


if __name__ == "__main__":
    main()
