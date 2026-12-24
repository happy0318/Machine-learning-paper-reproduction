"""Gaussian Conditional Flow Matching (Lipman et al., ICLR 2023) + our OTR-CFM extension.

Equations numbering follows arXiv:2210.02747:
  Eq.(5)   L_FM   = E_{t,x~p_t} ||v_theta(x,t) - u_t(x)||^2
  Eq.(9)   L_CFM  = E_{t,x1~q,x~p_t(.|x1)} ||v_theta(x,t) - u_t(x|x1)||^2
  Eq.(15)  u_t(x|x1) = (sigma'_t/sigma_t)(x - mu_t) + mu'_t
  Eq.(20)-(23) OT path: mu_t = t*x1, sigma_t = 1-(1-sigma_min)t,
           target u_t(psi_t(x0)|x1) = x1 - (1-sigma_min)*x0
"""
import torch
from scipy.optimize import linear_sum_assignment


class GaussianConditionalPath:
    """Gaussian conditional path p_t(x|x1) = N(mu_t(x1), sigma_t^2 I)."""

    def __init__(self, kind: str = "ot", sigma_min: float = 0.0, beta_int: float = 10.0):
        assert kind in ("ot", "vp")
        self.kind = kind
        self.sigma_min = sigma_min
        self.beta_int = beta_int

    def mu_t(self, x1: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t = t.reshape(-1, *([1] * (x1.ndim - 1)))
        if self.kind == "ot":
            return t * x1
        # VP (Example I, reversed time): a_t = exp(-T(t)/2), T(t) = beta_int/2*(1-t)^2
        a = torch.exp(-0.5 * self.beta_int * (1.0 - t) ** 2)
        return a * x1

    def sigma_t(self, t: torch.Tensor) -> torch.Tensor:
        if self.kind == "ot":
            return 1.0 - (1.0 - self.sigma_min) * t
        a2 = torch.exp(-self.beta_int * (1.0 - t) ** 2)
        return torch.sqrt(torch.clamp(1.0 - a2, min=1e-6))

    def dmu_dt(self, x1: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if self.kind == "ot":
            return x1
        t = t.reshape(-1, *([1] * (x1.ndim - 1)))
        return 0.5 * self.beta_int * (1.0 - t) * self.mu_t(x1, t)

    def dsigma_dt(self, t: torch.Tensor) -> torch.Tensor:
        if self.kind == "ot":
            return torch.full_like(t, -(1.0 - self.sigma_min))
        a2 = torch.exp(-self.beta_int * (1.0 - t) ** 2)
        sig = self.sigma_t(t)
        return -0.5 * self.beta_int * (1.0 - t) * a2 / sig

    def sample(self, x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Affine flow psi_t(x0) = sigma_t(t)*x0 + mu_t(x1, t)  [Eq. 11]."""
        s = self.sigma_t(t).reshape(-1, *([1] * (x1.ndim - 1)))
        return s * x0 + self.mu_t(x1, t)

    def target_velocity(self, x: torch.Tensor, x1: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """General closed-form conditional velocity  [Eq. 15]."""
        s = self.sigma_t(t).reshape(-1, *([1] * (x1.ndim - 1)))
        ds = self.dsigma_dt(t).reshape(-1, *([1] * (x1.ndim - 1)))
        return (ds / s) * (x - self.mu_t(x1, t)) + self.dmu_dt(x1, t)

    def ot_target(self, x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
        """Eq.(23) exact target for OT path: x1 - (1 - sigma_min) x0."""
        return x1 - (1.0 - self.sigma_min) * x0


# ----------------------------- endpoint couplings -----------------------------

def independent_coupling(x1: torch.Tensor) -> torch.Tensor:
    """Original paper: x0 ~ N(0, I), independent of x1."""
    return torch.randn_like(x1)


def hungarian_ot_coupling(x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
    """Minibatch exact OT coupling via Hungarian algorithm (squared Euclidean cost)."""
    C = torch.cdist(x0.flatten(1), x1.flatten(1)).pow(2)
    row, col = linear_sum_assignment(C.detach().cpu().numpy())
    return x1[torch.as_tensor(col, device=x1.device)], C[row, col].mean()


def sinkhorn_ot_coupling(x0: torch.Tensor, x1: torch.Tensor, eps: float = 0.05,
                         n_iters: int = 20, tau: float = 1.0, return_idx: bool = False):
    """Entropic-regularized minibatch OT coupling (log-domain Sinkhorn), returns matched x1.

    Solves min_{P in U(B,B)} <C, P> + eps * KL(P || (1/B)11^T) with
    C_ij = ||x0_i - x1_j||^2 / mean(C), then draws one column j ~ P_i per row i.
    Compared with hard Hungarian pairing, entropic OT softens outlier assignments
    while keeping the data marginal in expectation (lower transport cost, smoother
    training targets).
    """
    C = torch.cdist(x0.flatten(1), x1.flatten(1)).pow(2)
    Cn = C / C.mean().clamp_min(1e-8)
    B = C.shape[0]
    f = torch.zeros(B, device=C.device)
    g = torch.zeros(B, device=C.device)
    for _ in range(n_iters):
        f = -eps * torch.logsumexp((g[None, :] - Cn) / eps, dim=1)
        g = -eps * torch.logsumexp((f[:, None] - Cn) / eps, dim=0)
    logP = (f[:, None] + g[None, :] - Cn) / eps
    P = torch.softmax(logP / tau, dim=1)
    idx = torch.multinomial(P, 1).squeeze(1)
    if return_idx:
        return x1[idx], C[torch.arange(B, device=C.device), idx].mean()
    return x1[idx]


def sample_coupling(x1: torch.Tensor, mode: str, eps: float = 0.05,
                    sinkhorn_iters: int = 20):
    """Return (x0, x1_matched, transport_cost_mean)."""
    B = x1.shape[0]
    if mode == "independent":
        x0 = torch.randn_like(x1)
        cost = torch.cdist(x0.flatten(1), x1.flatten(1)).pow(2).mean()
        return x0, x1, cost
    x0 = torch.randn_like(x1)
    if mode == "hungarian":
        x1m, cost = hungarian_ot_coupling(x0, x1)
        return x0, x1m, cost
    if mode == "sinkhorn":
        x1m, cost = sinkhorn_ot_coupling(x0, x1, eps=eps, n_iters=sinkhorn_iters,
                                         return_idx=True)
        return x0, x1m, cost
    raise ValueError(f"unknown coupling: {mode}")


# ----------------------------- time distributions -----------------------------

def uniform_t(B: int, device="cpu") -> torch.Tensor:
    return torch.rand(B, device=device)


def adaptive_t(B: int, lam: float = 0.6, device="cpu") -> torch.Tensor:
    """Sample t from pi_lambda(t) = [(1-lam) + lam*4t(1-t)] / (1 - lam/3).

    Mid-time emphasis reduces gradient budget spent on endpoint regions where
    sigma_t -> 0 makes the velocity field ill-conditioned, while putting more
    weight on t ~ 0.5 where conditional paths cross and posterior averaging is hardest.
    Inverted exactly by bisection on the polynomial CDF.
    """
    if lam <= 0:
        return uniform_t(B, device)
    u = torch.rand(B, device=device)
    target = u * (1.0 - lam / 3.0)
    lo = torch.zeros(B, device=device)
    hi = torch.ones(B, device=device)
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        cdf = (1.0 - lam) * mid + lam * (2.0 * mid ** 2 - (4.0 / 3.0) * mid ** 3)
        lo = torch.where(cdf < target, mid, lo)
        hi = torch.where(cdf < target, hi, mid)
    return 0.5 * (lo + hi)


# ----------------------------- training objective -----------------------------

def cfm_loss(model, path: GaussianConditionalPath, x0: torch.Tensor, x1: torch.Tensor,
             t: torch.Tensor, exact_ot_target: bool = True) -> torch.Tensor:
    xt = path.sample(x0, x1, t)
    if exact_ot_target and path.kind == "ot":
        # Eq.(23): exactly equals Eq.(15) evaluated at xt = psi_t(x0)
        target = path.ot_target(x0, x1)
    else:
        target = path.target_velocity(xt, x1, t)
    pred = model(xt, t)
    return ((pred - target) ** 2).flatten(1).mean(dim=1).mean()
