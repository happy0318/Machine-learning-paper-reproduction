"""Partial high-dimensional reproduction on sklearn 8x8 handwritten digits (CPU).

Mirrors Table 1 of Lipman et al.: identical architecture/hyperparameters/steps,
compare FM w/ Diffusion (VP path) vs FM w/ OT (linear path) vs our OTR-CFM.
"""
import argparse
import json
import time

import torch
import numpy as np
from sklearn.linear_model import LogisticRegression

from config import RESULTS, FIGURES, DEVICE, SEED
from datasets import load_digits
from models import ConvVelocityField
from flow_matching import (
    GaussianConditionalPath, cfm_loss, sample_coupling, uniform_t, adaptive_t,
)
from solvers import rk4_solve, euler_solve
from metrics import rbf_mmd, sliced_wasserstein_1d
from train_2d import METHODS, set_seed


def train(model, path, cfg, x_real, steps, batch, lr):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
    N = x_real.shape[0]
    losses = []
    t0 = time.time()
    for step in range(steps):
        idx = torch.randint(0, N, (batch,), device=DEVICE)
        x1 = x_real[idx]
        x0, x1m, _ = sample_coupling(x1, cfg["coupling"])
        t = adaptive_t(batch, lam=0.6, device=DEVICE) if cfg["time"] == "adaptive" else uniform_t(batch, DEVICE)
        loss = cfm_loss(model, path, x0, x1m, t)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        losses.append(loss.item())
        if (step + 1) % 1000 == 0:
            print(f"  step {step+1}/{steps} loss={np.mean(losses[-200:]):.5f} "
                  f"elapsed={time.time()-t0:.1f}s", flush=True)
    return losses, time.time() - t0


@torch.no_grad()
def evaluate(model, x_real, y_real, n_eval=512, n_steps=16):
    x0 = torch.randn(n_eval, 1, 8, 8, device=DEVICE)
    xs, nfe = rk4_solve(model, x0, n_steps=n_steps)  # nfe = 4*n_steps
    ref = x_real[torch.randint(0, x_real.shape[0], (n_eval,), device=DEVICE)]

    # Classifier-based proxy: coverage of 10 digit classes + mean predicted confidence
    clf = LogisticRegression(max_iter=500, C=1.0)
    clf.fit(x_real.flatten(1).cpu().numpy(), y_real.cpu().numpy())
    probs = clf.predict_proba(xs.flatten(1).cpu().numpy())
    pred = probs.argmax(1)
    covered = len(np.unique(pred))
    conf = probs.max(1).mean()

    # Low-step Euler degradation (paper Fig. 7 style)
    euler_mmd = {}
    for k in (2, 4, 8, 16):
        xe, _ = euler_solve(model, x0.clone(), n_steps=k)
        euler_mmd[str(k)] = rbf_mmd(xe, ref, sigmas=(0.5, 1.0, 2.0, 4.0), max_n=512)

    return {
        "mmd2": rbf_mmd(xs, ref, sigmas=(0.5, 1.0, 2.0, 4.0), max_n=512),
        "sw1": sliced_wasserstein_1d(xs, ref, n_proj=64),
        "nfe": nfe,
        "class_coverage": int(covered),
        "mean_classifier_conf": float(conf),
        "low_nfe_mmd2": euler_mmd,
        "pixel_mean_err": float((xs.mean(0) - ref.mean(0)).abs().mean().item()),
    }, xs.cpu()


def save_grid(xs, name, n=64):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(8, 8, figsize=(6, 6))
    for i, ax in enumerate(axes.flat):
        ax.imshow(xs[i, 0].numpy(), cmap="gray", vmin=-1, vmax=1)
        ax.axis("off")
    fig.subplots_adjust(wspace=0.05, hspace=0.05)
    fig.savefig(FIGURES / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", default="fm_ot", choices=list(METHODS.keys()))
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args()

    set_seed(args.seed)
    x_real, y_real = load_digits()
    x_real = x_real.to(DEVICE)
    cfg = METHODS[args.method]
    path = GaussianConditionalPath(kind=cfg["path"], sigma_min=cfg["sigma_min"])
    model = ConvVelocityField().to(DEVICE)
    print(f"[digits | {args.method}] steps={args.steps} params={sum(p.numel() for p in model.parameters())}",
          flush=True)

    losses, elapsed = train(model, path, cfg, x_real, args.steps, args.batch, args.lr)
    metrics, xs = evaluate(model, x_real, y_real)
    metrics.update({"dataset": "sklearn_digits_8x8", "method": args.method, "steps": args.steps,
                    "batch": args.batch, "seed": args.seed, "train_seconds": round(elapsed, 1),
                    "final_loss": float(np.mean(losses[-100:])),
                    "params": sum(p.numel() for p in model.parameters())})
    (RESULTS / f"digits_{args.method}_s{args.seed}.json").write_text(
        json.dumps({"config": cfg, "loss_curve": losses[::20], "metrics": metrics}, indent=2),
        encoding="utf-8")
    save_grid(xs, f"digits_samples_{args.method}.png")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
