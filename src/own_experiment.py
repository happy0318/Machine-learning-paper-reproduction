"""OWN EXPERIMENT: OTR-CFM on an asymmetric multi-scale mixture + an application demo.

Improvement (OTR-CFM) = minibatch OT endpoint coupling + kinetically adaptive
time sampling pi_lambda(t) = [(1-lam) + lam*4t(1-t)] / (1 - lam/3), lam = 0.6.

The dataset `imbalanced_rings` is NOT used in the paper's 2D figures; it is
designed here to stress cross-mode trajectory crossing and endpoint conditioning.
"""
import argparse
import json
import time

import torch
import numpy as np

from config import RESULTS, DEVICE, SEED
from datasets import sample_2d, SAMPLERS
from models import MLPVelocityField
from flow_matching import (
    GaussianConditionalPath, cfm_loss, sample_coupling, uniform_t, adaptive_t,
    hungarian_ot_coupling,
)
from solvers import adaptive_dopri5_solve, euler_solve, trajectory_geometry
from metrics import rbf_mmd, sliced_wasserstein_1d, mode_coverage
from train_2d import METHODS, set_seed, build_model, train

CORE_METHODS = ["fm_vp", "fm_ot", "ot_cfm", "adaptive_only", "otr_cfm"]
SEEDS = [2026, 2027, 2028]
DATASET = "imbalanced_rings"


def run_main(steps=4000, batch=256, seeds=SEEDS):
    all_runs = {}
    for method in CORE_METHODS + ["otr_cfm_entropic"]:
        use_seeds = seeds if method != "otr_cfm_entropic" else seeds[:1]
        all_runs[method] = []
        for seed in use_seeds:
            out_path = RESULTS / f"2d_{DATASET}_{method}_s{seed}.json"
            if out_path.exists():
                print(f"reuse {out_path.name}", flush=True)
                all_runs[method].append(json.loads(out_path.read_text(encoding="utf-8"))["metrics"])
                continue
            set_seed(seed)
            model, path, cfg = build_model(method)
            losses, elapsed = train(model, path, cfg, DATASET, steps, batch, 1e-3, seed)
            ref = sample_2d(DATASET, 1024, DEVICE)
            x0 = torch.randn(1024, 2, device=DEVICE)
            xs, nfe, _ = adaptive_dopri5_solve(model, x0, atol=1e-3, rtol=1e-3)
            straight, ke = trajectory_geometry(model, x0, n_steps=32)
            metrics = {
                "dataset": DATASET, "method": method, "steps": steps, "batch": batch,
                "seed": seed, "train_seconds": round(elapsed, 1),
                "final_loss": float(np.mean(losses[-100:])),
                "mmd2": rbf_mmd(xs, ref),
                "sw1": sliced_wasserstein_1d(xs, ref),
                "nfe_adaptive": nfe,
                "straightness": straight.mean().item(),
                "kinetic_energy": ke.mean().item(),
                "low_nfe_mmd2": {str(k): rbf_mmd(euler_solve(model, x0.clone(), k)[0], ref)
                                 for k in (4, 8, 16)},
            }
            out_path.write_text(json.dumps({"config": cfg, "loss_curve": losses[::20],
                                            "metrics": metrics}, indent=2), encoding="utf-8")
            torch.save({"model": model.state_dict(), "config": cfg, "dataset": DATASET,
                        "metrics": metrics}, RESULTS / f"ckpt_2d_{DATASET}_{method}_s{seed}.pt")
            all_runs[method].append(metrics)
            print(f"[{method} s={seed}] MMD2={metrics['mmd2']:.5f} SW1={metrics['sw1']:.4f} "
                  f"NFE={nfe} straight={metrics['straightness']:.3f} ({elapsed:.1f}s)", flush=True)

    # Aggregate
    keys = ["mmd2", "sw1", "nfe_adaptive", "straightness", "kinetic_energy", "final_loss"]
    summary = {}
    for method, runs in all_runs.items():
        summary[method] = {
            "n_seeds": len(runs),
            **{k: {"mean": float(np.mean([r[k] for r in runs])),
                   "std": float(np.std([r[k] for r in runs]))} for k in keys},
            "low_nfe_mmd2": {str(k): float(np.mean([r["low_nfe_mmd2"][str(k)] for r in runs]))
                             for k in (4, 8, 16)},
            "runs": runs,
        }
    base = summary["fm_ot"]["mmd2"]["mean"]
    ours = summary["otr_cfm"]["mmd2"]["mean"]
    summary["comparison"] = {
        "otr_cfm_vs_fm_ot_mmd2_reduction_pct": 100.0 * (base - ours) / base,
        "fm_ot_mmd2": base, "otr_cfm_mmd2": ours,
        "fm_ot_nfe": summary["fm_ot"]["nfe_adaptive"]["mean"],
        "otr_cfm_nfe": summary["otr_cfm"]["nfe_adaptive"]["mean"],
    }
    (RESULTS / "own_experiment_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== SUMMARY ===", flush=True)
    for m in CORE_METHODS:
        s = summary[m]
        print(f"{m:16s} MMD2={s['mmd2']['mean']:.5f}±{s['mmd2']['std']:.5f} "
              f"SW1={s['sw1']['mean']:.4f} NFE={s['nfe_adaptive']['mean']:.1f} "
              f"straight={s['straightness']['mean']:.3f}", flush=True)
    print(json.dumps(summary["comparison"], indent=2), flush=True)
    return summary


def run_application(steps=2500, batch=256, seed=SEED):
    """Application scenario: unpaired 2D domain translation / morphing.

    Source q_s = 8 Gaussians (scale 2.0), target q_t = spiral.
    Only samples from the two domains are available (no paired correspondences,
    no densities). We train v_theta(x,t) with x0 ~ q_s, x1 ~ q_t and the
    OTR-CFM objective; generation integrates from q_s to q_t.
    Potential use case: unpaired cell-state / single-cell perturbation transport.
    """
    set_seed(seed)
    path = GaussianConditionalPath("ot", sigma_min=0.0)
    out = {}
    for method, coupling, t_mode in [("fm_ot_app", "independent", "uniform"),
                                     ("otr_cfm_app", "hungarian", "adaptive")]:
        set_seed(seed)
        model = MLPVelocityField(dim=2, width=128, depth=4).to(DEVICE)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-5)
        t0 = time.time()
        for step in range(steps):
            x1 = sample_2d("spiral", batch, DEVICE)
            x0 = sample_2d("8gaussians", batch, DEVICE)
            if coupling == "hungarian":
                x1m, _ = hungarian_ot_coupling(x0, x1)
            else:
                x1m = x1
            t = adaptive_t(batch, 0.6, DEVICE) if t_mode == "adaptive" else uniform_t(batch, DEVICE)
            loss = cfm_loss(model, path, x0, x1m, t)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sched.step()
        ref = sample_2d("spiral", 1024, DEVICE)
        x_init = sample_2d("8gaussians", 1024, DEVICE)
        xs, nfe, _ = adaptive_dopri5_solve(model, x_init, atol=1e-3, rtol=1e-3)
        out[method] = {
            "mmd2_to_target": rbf_mmd(xs, ref),
            "sw1_to_target": sliced_wasserstein_1d(xs, ref),
            "nfe_adaptive": nfe,
            "train_seconds": round(time.time() - t0, 1),
            "final_loss": loss.item(),
        }
        print(f"[application {method}] {out[method]}", flush=True)
        torch.save({"model": model.state_dict(), "samples": xs.cpu()},
                   RESULTS / f"application_{method}.pt")
    (RESULTS / "application_translation.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["main", "application", "all"], default="all")
    p.add_argument("--steps", type=int, default=4000)
    args = p.parse_args()
    if args.mode in ("main", "all"):
        run_main(steps=args.steps)
    if args.mode in ("application", "all"):
        run_application()
