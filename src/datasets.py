"""2D synthetic distributions (paper-style) + real digit dataset for scaling test."""
import math
import torch
import numpy as np


def sample_8gaussians(n: int, scale: float = 2.0, device="cpu") -> torch.Tensor:
    """8 evenly spaced Gaussian modes on a circle (paper Sec. 6 / Fig. 1 style)."""
    centers = scale * torch.tensor(
        [[math.cos(i * math.pi / 4), math.sin(i * math.pi / 4)] for i in range(8)],
        dtype=torch.float32, device=device,
    )
    idx = torch.randint(0, 8, (n,), device=device)
    return centers[idx] + 0.12 * torch.randn(n, 2, device=device)


def sample_spiral(n: int, device="cpu") -> torch.Tensor:
    """Two-armed 2D spiral (Lipman et al. Fig. 1)."""
    u = torch.rand(n, device=device)
    arm = torch.randint(0, 2, (n,), device=device)
    theta = 3.0 * math.pi * u + arm * math.pi
    r = 0.15 + 0.9 * u
    xy = torch.stack([r * torch.cos(theta), r * torch.sin(theta)], dim=1)
    return xy + 0.02 * torch.randn_like(xy)


def sample_moons(n: int, device="cpu") -> torch.Tensor:
    from sklearn.datasets import make_moons
    x, _ = make_moons(n_samples=n, noise=0.06, random_state=0)
    return torch.tensor(x, dtype=torch.float32, device=device)


def sample_checkerboard(n: int, device="cpu") -> torch.Tensor:
    """Continuous checkerboard on [-2, 2]^2 (rejection-free approximation)."""
    xy = torch.empty(0, 2, device=device)
    while xy.shape[0] < n:
        cand = 4.0 * torch.rand(n * 2, 2, device=device) - 2.0
        ix = torch.floor((cand[:, 0] + 2.0) / 0.5).long()
        iy = torch.floor((cand[:, 1] + 2.0) / 0.5).long()
        keep = ((ix + iy) % 2 == 0) & (torch.rand(n * 2, device=device) < 0.75)
        # radial bias to fade near boundary
        keep = keep & (cand.pow(2).sum(1) < 4.0)
        xy = torch.cat([xy, cand[keep]], dim=0)
    return xy[:n]


def sample_imbalanced_rings(n: int, device="cpu") -> torch.Tensor:
    """OWN EXPERIMENT target: asymmetric multi-scale mixture.

    3 concentric arcs/rings with unbalanced weights (0.45 / 0.25 / 0.15)
    plus 2 small off-center anisotropic clusters (0.10 / 0.05).
    Designed to stress independent endpoint pairing and time-conditioning:
    widely separated modes force crossing trajectories, and unequal scales
    make the marginal velocity field strongly non-uniform in time.
    """
    w = torch.tensor([0.45, 0.25, 0.15, 0.10, 0.05], device=device)
    counts = torch.multinomial(w, n, replacement=True)
    out = torch.zeros(n, 2, device=device)
    specs = [
        (0, 1.0, 0.10, 0.0, 2.0 * math.pi),
        (1, 2.0, 0.12, 0.2, 2.0 * math.pi - 0.4),
        (2, 2.9, 0.13, 0.6, 2.0 * math.pi - 0.9),
    ]
    for k, radius, scale, lo, hi in specs:
        mask = counts == k
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        th = lo + (hi - lo) * torch.rand(cnt, device=device)
        c = torch.stack([radius * torch.cos(th), radius * torch.sin(th)], dim=1)
        out[mask] = c + scale * torch.randn(cnt, 2, device=device)
    # anisotropic off-center blobs
    mask = counts == 3
    cnt = int(mask.sum())
    if cnt:
        z = torch.randn(cnt, 2, device=device) * torch.tensor([0.35, 0.10], device=device)
        R = torch.tensor([[0.7, -0.714], [0.714, 0.7]], device=device)
        out[mask] = z @ R.T + torch.tensor([-3.2, 2.4], device=device)
    mask = counts == 4
    cnt = int(mask.sum())
    if cnt:
        z = torch.randn(cnt, 2, device=device) * torch.tensor([0.16, 0.30], device=device)
        out[mask] = z + torch.tensor([3.4, -2.2], device=device)
    return out


SAMPLERS = {
    "8gaussians": sample_8gaussians,
    "spiral": sample_spiral,
    "moons": sample_moons,
    "checkerboard": sample_checkerboard,
    "imbalanced_rings": sample_imbalanced_rings,
}


def sample_2d(name: str, n: int, device="cpu") -> torch.Tensor:
    return SAMPLERS[name](n, device=device)


def load_digits(normalize: bool = True):
    """ sklearn built-in 8x8 handwritten digits (1797 samples), no download needed.
    Returns tensor (N, 1, 8, 8) in [0, 1] and labels (N,).
    """
    from sklearn.datasets import load_digits as _load
    d = _load()
    x = d.images[:, None, :, :].astype("float32") / 16.0  # [0,1]
    if normalize:
        x = 2.0 * x - 1.0  # [-1,1]
    return torch.from_numpy(x), torch.from_numpy(d.target.astype("int64"))
