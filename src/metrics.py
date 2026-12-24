"""Distribution-level and trajectory-level evaluation metrics."""
import torch


@torch.no_grad()
def rbf_mmd(x: torch.Tensor, y: torch.Tensor, sigmas=(0.2, 0.5, 1.0, 2.0, 5.0),
            max_n: int = 1024) -> float:
    """Unbiased squared MMD with a mixture of RBF kernels (lower = closer)."""
    x = x[:max_n].flatten(1).float()
    y = y[:max_n].flatten(1).float()
    dx = torch.cdist(x, x).pow(2)
    dy = torch.cdist(y, y).pow(2)
    dxy = torch.cdist(x, y).pow(2)
    nx, ny = x.shape[0], y.shape[0]
    val = 0.0
    for s in sigmas:
        kxx = torch.exp(-dx / (2 * s * s))
        kyy = torch.exp(-dy / (2 * s * s))
        kxy = torch.exp(-dxy / (2 * s * s))
        m = kxx.sum() / (nx * (nx - 1)) + kyy.sum() / (ny * (ny - 1)) - 2 * kxy.mean()
        val += m.item() / len(sigmas)
    return max(0.0, val)


@torch.no_grad()
def sliced_wasserstein_1d(x: torch.Tensor, y: torch.Tensor, n_proj: int = 128) -> float:
    """Sliced Wasserstein-1 distance (lower = closer)."""
    x = x.flatten(1).float()
    y = y.flatten(1).float()
    d = x.shape[1]
    theta = torch.randn(d, n_proj, device=x.device)
    theta = theta / theta.norm(dim=0, keepdim=True)
    px = x @ theta
    py = y @ theta
    px_s = torch.sort(px, dim=0).values
    py_s = torch.sort(py, dim=0).values
    return (px_s - py_s).abs().mean().item()


@torch.no_grad()
def mode_coverage(samples: torch.Tensor, centers: torch.Tensor, radius: float = 0.5,
                  min_frac: float = 0.5) -> tuple:
    """Fraction of mixture modes receiving at least `min_frac` of uniform share."""
    d = torch.cdist(samples.float(), centers.float())
    assign = d.argmin(dim=1)
    counts = torch.bincount(assign, minlength=centers.shape[0]).float()
    fracs = counts / counts.sum().clamp_min(1)
    hit = (fracs >= min_frac / centers.shape[0])
    return hit.float().mean().item(), fracs.tolist()
