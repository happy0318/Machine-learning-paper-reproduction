"""Reproduce the paper's 2D synthetic-distribution experiments (FM w/ Diffusion vs FM w/ OT).

Usage:
    python src/train_2d.py --dataset 8gaussians --method fm_ot --steps 3000
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
import numpy as np

from config import RESULTS, FIGURES, DEVICE, SEED
from datasets import sample_2d, SAMPLERS
from models import MLPVelocityField
from flow_matching import (
    GaussianConditionalPath, cfm_loss, sample_coupling, uniform_t, adaptive_t,
)
from solvers import adaptive_dopri5_solve, euler_solve, trajectory_geometry
from metrics import rbf_mmd, sliced_wasserstein_1d, mode_coverage

METHODS = {
    "fm_vp":            dict(path="vp", coupling="independent", time="uniform",  sigma_min=1e-3),
    "fm_ot":            dict(path="ot", coupling="independent", time="uniform",  sigma_min=0.0),
    "ot_cfm":           dict(path="ot", coupling="hungarian",   time="uniform",  sigma_min=0.0),
    "adaptive_only":    dict(path="ot", coupling="independent", time="adaptive", sigma_min=0.0),
    "sinkhorn_only":    dict(path="ot", coupling="sinkhorn",    time="uniform",  sigma_min=0.0),
    "otr_cfm":          dict(path="ot", coupling="hungarian",   time="adaptive", sigma_min=0.0),
    "otr_cfm_entropic": dict(path="ot", coupling="sinkhorn",    time="adaptive", sigma_min=0.0),
}


def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)


def build_model(method: str):
    cfg = METHODS[method]
    path = GaussianConditionalPath(kind=cfg["path"], sigma_min=cfg["sigma_min"])
    model = MLPVelocityField(dim=2, width=128, depth=4).to(DEVICE)
    return model, path, cfg


def train(model, path, cfg, dataset: str, steps: int, batch: int, lr: float, seed: int):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
    losses = []
    t_start = time.time()
    for step in range(steps):
        x1 = sample_2d(dataset, batch, DEVICE)
        x0, x1m, cost = sample_coupling(x1, cfg["coupling"])
        t = adaptive_t(batch, lam=0.6, device=DEVICE) if cfg["time"] == "adaptive" else uniform_t(batch, DEVICE)
        loss = cfm_loss(model, path, x0, x1m, t)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        losses.append(loss.item())
        if (step + 1) % 500 == 0:
            print(f"  step {step+1}/{steps}  loss={np.mean(losses[-100:]):.5f}  "
                  f"OT-cost={cost.item():.3f}  elapsed={time.time()-t_start:.1f}s", flush=True)
    return losses, time.time() - t_start


@torch.no_grad()
def evaluate(model, dataset: str, n_eval: int = 1024):
    ref = sample_2d(dataset, n_eval, DEVICE)
    x0 = torch.randn(n_eval, 2, device=DEVICE)
    xs, nfe, _ = adaptive_dopri5_solve(model, x0, atol=1e-3, rtol=1e-3)
    straight, ke = trajectory_geometry(model, x0, n_steps=32)
    metrics = {
        "mmd2": rbf_mmd(xs, ref),
        "sw1": sliced_wasserstein_1d(xs, ref, n_proj=128),
        "nfe_adaptive": nfe,
        "straightness": straight.mean().item(),
        "kinetic_energy": ke.mean().item(),
        "low_nfe_mmd2": {},
        "mean_norm": xs.norm(dim=1).mean().item(),
    }
    for n_steps in (4, 8, 16, 32):
        x_e, _ = euler_solve(model, x0.clone(), n_steps=n_steps)
        metrics["low_nfe_mmd2"][str(n_steps)] = rbf_mmd(x_e, ref)
    if dataset == "8gaussians":
        angles = torch.arange(8, device=DEVICE) * (math.pi / 4)
        centers = 2.0 * torch.stack([torch.cos(angles), torch.sin(angles)], dim=1)
        cov, fracs = mode_coverage(xs, centers, min_frac=0.5)
        metrics["mode_coverage"] = cov
        metrics["mode_fractions"] = [round(v, 4) for v in fracs]
    return metrics, xs.cpu(), ref.cpu()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="8gaussians", choices=list(SAMPLERS.keys()))
    p.add_argument("--method", default="fm_ot", choices=list(METHODS.keys()))
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--no-fig", action="store_true")
    args = p.parse_args()

    set_seed(args.seed)
    model, path, cfg = build_model(args.method)
    print(f"[{args.dataset} | {args.method}] steps={args.steps} batch={args.batch} "
          f"path={cfg['path']} coupling={cfg['coupling']} t={cfg['time']}", flush=True)
    losses, elapsed = train(model, path, cfg, args.dataset, args.steps, args.batch, args.lr, args.seed)
    metrics, xs, ref = evaluate(model, args.dataset)
    metrics.update({"dataset": args.dataset, "method": args.method, "steps": args.steps,
                    "batch": args.batch, "seed": args.seed, "train_seconds": round(elapsed, 1),
                    "final_loss": float(np.mean(losses[-100:]))})

    out = RESULTS / f"2d_{args.dataset}_{args.method}_s{args.seed}.json"
    out.write_text(json.dumps({"config": cfg, "loss_curve": losses[::10], "metrics": metrics}, indent=2),
                   encoding="utf-8")
    torch.save({"model": model.state_dict(), "config": cfg, "dataset": args.dataset,
                "metrics": metrics}, RESULTS / f"ckpt_2d_{args.dataset}_{args.method}_s{args.seed}.pt")

    if not args.no_fig:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
        axes[0].scatter(ref[:, 0], ref[:, 1], s=6, alpha=0.5, color="#2b6cb0", label="Real $q(x_1)$")
        axes[0].set_title("Reference samples"); axes[0].axis("equal"); axes[0].legend(fontsize=8)
        axes[1].scatter(xs[:, 0], xs[:, 1], s=6, alpha=0.5, color="#dd6b20", label=f"Generated ({args.method})")
        axes[1].set_title(f"Generated | MMD²={metrics['mmd2']:.4f}, NFE={metrics['nfe_adaptive']}")
        axes[1].axis("equal"); axes[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(FIGURES / f"samples_{args.dataset}_{args.method}_s{args.seed}.png", dpi=160)
        plt.close(fig)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
