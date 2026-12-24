"""Generate all report figures from saved experiment JSON / checkpoints."""
import json
import math
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import RESULTS, FIGURES, DEVICE
from datasets import sample_2d
from models import MLPVelocityField
from solvers import euler_solve
from metrics import rbf_mmd

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150


def load_metrics(dataset, method, seed=2026):
    f = RESULTS / f"2d_{dataset}_{method}_s{seed}.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def generated_samples(dataset, method, seed=2026, n=1024, solver="adaptive"):
    ckpt = RESULTS / f"ckpt_2d_{dataset}_{method}_s{seed}.pt"
    if not ckpt.exists():
        return None
    state = torch.load(ckpt, map_location=DEVICE, weights_only=False)
    model = MLPVelocityField(dim=2, width=128, depth=4).to(DEVICE)
    model.load_state_dict(state["model"])
    model.eval()
    torch.manual_seed(seed + 7)
    x0 = torch.randn(n, 2, device=DEVICE)
    if solver == "adaptive":
        from solvers import adaptive_dopri5_solve
        xs, _, _ = adaptive_dopri5_solve(model, x0, atol=1e-3, rtol=1e-3)
    else:
        xs, _ = euler_solve(model, x0, n_steps=int(solver))
    return xs.cpu()


def fig_framework():
    """Schematic: noise -> data probability path and conditional vs marginal fields."""
    fig, ax = plt.subplots(figsize=(8.4, 2.7))
    # draw illustrative 1D Gaussian-to-bimodal path densities
    xs = np.linspace(-4, 4, 300)
    ts = [0.0, 0.35, 0.7, 1.0]
    colors = ["#3182ce", "#4299e1", "#ed8936", "#dd6b20"]
    for t, c in zip(ts, colors):
        s = 1.0 - 0.85 * t
        mu1, mu2 = -1.6 * t, 1.6 * t
        p = 0.5 * (np.exp(-((xs - mu1) ** 2) / (2 * s ** 2))
                   + np.exp(-((xs - mu2) ** 2) / (2 * s ** 2))) / (s * math.sqrt(2 * math.pi))
        ax.plot(xs, p, color=c, lw=2, label=f"t = {t:.2f}")
    ax.set_xlabel("x"); ax.set_ylabel(r"$p_t(x)$")
    ax.set_title("高斯先验到双峰数据分布的概率路径  $p_t=[\\phi_t]_\\# p_0$")
    ax.legend(ncol=4, fontsize=9, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig1_probability_path.png", dpi=170)
    plt.close(fig)


def fig_repro_samples():
    datasets = ["8gaussians", "spiral", "moons", "checkerboard"]
    methods = ["fm_vp", "fm_ot", "ot_cfm"]
    fig, axes = plt.subplots(4, 4, figsize=(11.5, 10.5))
    for i, ds in enumerate(datasets):
        torch.manual_seed(2026)
        ref = sample_2d(ds, 800).cpu()
        axes[i, 0].scatter(ref[:, 0], ref[:, 1], s=4, alpha=0.55, color="#2b6cb0")
        axes[i, 0].set_title(f"{ds}: 真实分布 $q(x_1)$", fontsize=9)
        for j, m in enumerate(methods, 1):
            xs = generated_samples(ds, m, 2026)
            rec = load_metrics(ds, m, 2026)
            if xs is None:
                axes[i, j].axis("off"); continue
            axes[i, j].scatter(xs[:, 0], xs[:, 1], s=4, alpha=0.55,
                               color=["#805ad5", "#dd6b20", "#2f855a"][j - 1])
            mmd = rec["metrics"]["mmd2"] if rec else float("nan")
            nfe = rec["metrics"]["nfe_adaptive"] if rec else -1
            axes[i, j].set_title(f"{m} | MMD2={mmd:.4f}, NFE={nfe}", fontsize=8.5)
        for ax in axes[i]:
            ax.set_xlim(-4.2, 4.2); ax.set_ylim(-4.2, 4.2)
            ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
            ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig2_repro_samples.png", dpi=160)
    plt.close(fig)


def fig_low_nfe():
    ds = "8gaussians"
    methods = ["fm_vp", "fm_ot", "ot_cfm"]
    labels = {"fm_vp": "FM w/ Diffusion (VP)", "fm_ot": "FM w/ OT (原文)", "ot_cfm": "Minibatch OT-CFM"}
    colors = {"fm_vp": "#805ad5", "fm_ot": "#dd6b20", "ot_cfm": "#2f855a"}
    fig, ax = plt.subplots(figsize=(6.6, 3.5))
    for m in methods:
        rec = load_metrics(ds, m)
        if not rec:
            continue
        d = rec["metrics"]["low_nfe_mmd2"]
        steps = sorted(int(k) for k in d)
        ax.plot(steps, [d[str(k)] for k in steps], "-o", color=colors[m], label=labels[m], lw=2)
    ax.set_xlabel("Euler 固定步长数 NFE"); ax.set_ylabel(r"MMD2 (越低越好)")
    ax.set_title("低 NFE 采样下的分布误差（8-Gaussians）")
    ax.set_xticks([4, 8, 16, 32]); ax.grid(alpha=0.25); ax.legend(fontsize=8.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig3_low_nfe.png", dpi=170)
    plt.close(fig)


def fig_own_experiment():
    f = RESULTS / "own_experiment_summary.json"
    if not f.exists():
        return
    s = json.loads(f.read_text(encoding="utf-8"))
    ds = "imbalanced_rings"
    methods = ["fm_vp", "fm_ot", "ot_cfm", "adaptive_only", "otr_cfm"]
    short = {"fm_vp": "FM-VP", "fm_ot": "FM-OT", "ot_cfm": "OT-CFM",
             "adaptive_only": "时间加权", "otr_cfm": "OTR-CFM(本文)"}
    colors = ["#805ad5", "#dd6b20", "#3182ce", "#d69e2e", "#2f855a"]

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.6))
    torch.manual_seed(2026)
    ref = sample_2d(ds, 900).cpu()
    axes[0].scatter(ref[:, 0], ref[:, 1], s=5, alpha=0.5, color="#2b6cb0")
    axes[0].set_title("自有实验目标：非对称多尺度环形混合")
    xs = generated_samples(ds, "fm_ot", 2026)
    if xs is not None:
        axes[1].scatter(xs[:, 0], xs[:, 1], s=5, alpha=0.5, color="#dd6b20")
        axes[1].set_title("论文基线 FM-OT 生成")
    xs2 = generated_samples(ds, "otr_cfm", 2026)
    if xs2 is not None:
        axes[2].scatter(xs2[:, 0], xs2[:, 1], s=5, alpha=0.5, color="#2f855a")
        axes[2].set_title("改进方法 OTR-CFM 生成")
    for ax in axes:
        ax.set_xlim(-4.6, 4.6); ax.set_ylim(-4.6, 4.6)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig4_own_samples.png", dpi=165)
    plt.close(fig)

    # metric bars with error bars
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.2))
    for ax, key, title in zip(axes, ["mmd2", "nfe_adaptive", "straightness"],
                              ["MMD2 (3 seeds, 越低越好)", "自适应 ODE NFE (越低越好)",
                               "轨迹直线度 (越接近 1 越好)"]):
        vals = [s[m][key]["mean"] for m in methods]
        errs = [s[m][key]["std"] for m in methods]
        ax.bar(range(len(methods)), vals, yerr=errs, color=colors, capsize=4, alpha=0.9)
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels([short[m] for m in methods], fontsize=8, rotation=12)
        ax.set_title(title, fontsize=9.5)
        ax.grid(axis="y", alpha=0.25); ax.spines[["top", "right"]].set_visible(False)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.02 * max(vals), f"{v:.3f}", ha="center", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig5_own_metrics.png", dpi=165)
    plt.close(fig)


def fig_application():
    f = RESULTS / "application_translation.json"
    if not f.exists():
        return
    d = json.loads(f.read_text(encoding="utf-8"))
    p1 = RESULTS / "application_otr_cfm_app.pt"
    p2 = RESULTS / "application_fm_ot_app.pt"
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3))
    torch.manual_seed(2026)
    src = sample_2d("8gaussians", 800).cpu()
    tgt = sample_2d("spiral", 800).cpu()
    axes[0].scatter(src[:, 0], src[:, 1], s=4, alpha=0.5, color="#718096")
    axes[0].set_title("源域 $q_s$ (8-Gaussians)")
    axes[1].scatter(tgt[:, 0], tgt[:, 1], s=4, alpha=0.5, color="#2b6cb0")
    axes[1].set_title("目标域 $q_t$ (Spiral)")
    if p1.exists():
        xs = torch.load(p1, map_location="cpu", weights_only=False)["samples"]
        axes[2].scatter(xs[:, 0], xs[:, 1], s=4, alpha=0.5, color="#2f855a")
        axes[2].set_title(f"OTR-CFM 迁移 | MMD2={d['otr_cfm_app']['mmd2_to_target']:.4f}")
    for ax in axes:
        ax.set_xlim(-4, 4); ax.set_ylim(-4, 4)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig6_application.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    fig_framework()
    fig_repro_samples()
    fig_low_nfe()
    fig_own_experiment()
    fig_application()
    print("figures:", sorted(p.name for p in FIGURES.glob("*.png")))
