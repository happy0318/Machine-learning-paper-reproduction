"""ODE solvers for sampling from a learned velocity field dx/dt = v_theta(x, t)."""
import torch


@torch.no_grad()
def euler_solve(model, x0: torch.Tensor, n_steps: int = 16, t0: float = 0.0,
                t1: float = 1.0, keep_traj: bool = False):
    x = x0.clone()
    dt = (t1 - t0) / n_steps
    traj = [(t0, x.clone())] if keep_traj else None
    for k in range(n_steps):
        t = torch.full((x.shape[0],), t0 + k * dt, device=x.device)
        x = x + dt * model(x, t)
        if keep_traj:
            traj.append((t0 + (k + 1) * dt, x.clone()))
    return (x, n_steps, traj) if keep_traj else (x, n_steps)


@torch.no_grad()
def rk4_solve(model, x0: torch.Tensor, n_steps: int = 8, t0: float = 0.0,
              t1: float = 1.0, keep_traj: bool = False):
    x = x0.clone()
    dt = (t1 - t0) / n_steps
    nfe = 0
    traj = [(t0, x.clone())] if keep_traj else None
    for k in range(n_steps):
        t = torch.full((x.shape[0],), t0 + k * dt, device=x.device)
        k1 = model(x, t); nfe += 1
        k2 = model(x + 0.5 * dt * k1, t + 0.5 * dt); nfe += 1
        k3 = model(x + 0.5 * dt * k2, t + 0.5 * dt); nfe += 1
        k4 = model(x + dt * k3, t + dt); nfe += 1
        x = x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        if keep_traj:
            traj.append((t0 + (k + 1) * dt, x.clone()))
    return (x, nfe, traj) if keep_traj else (x, nfe)


# Dormand-Prince 5(4) coefficients (FSAL)
_DP_C = [0.0, 0.2, 0.3, 0.8, 8 / 9, 1.0, 1.0]
_DP_A = [
    [],
    [1 / 5],
    [3 / 40, 9 / 40],
    [44 / 45, -56 / 15, 32 / 9],
    [19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729],
    [9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656],
    [35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84],
]
_DP_B5 = [35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84, 0.0]
_DP_B4 = [5179 / 57600, 0.0, 7571 / 16695, 393 / 640, -92097 / 339200, 187 / 2100, 1 / 40]


@torch.no_grad()
def adaptive_dopri5_solve(model, x0: torch.Tensor, t0: float = 0.0, t1: float = 1.0,
                          atol: float = 1e-3, rtol: float = 1e-3, max_steps: int = 400):
    """Batch-shared adaptive Dormand-Prince 5(4); returns (x_final, nfe, n_accepted)."""
    x = x0.clone()
    t = t0
    h = min(0.05, t1 - t0)
    nfe = 0
    accepted = 0
    k_last = None
    B = x.shape[0]
    while t < t1 - 1e-8 and accepted < max_steps:
        h = min(h, t1 - t)
        ks = []
        for stage in range(7):
            if stage == 0 and k_last is not None:
                ks.append(k_last)  # FSAL reuse: no new function evaluation
                continue
            y_stage = x.clone()
            for j, a in enumerate(_DP_A[stage]):
                y_stage = y_stage + h * a * ks[j]
            t_stage = torch.full((B,), t + _DP_C[stage] * h, device=x.device)
            ks.append(model(y_stage, t_stage))
            nfe += 1
        y5 = x + h * sum(_DP_B5[j] * ks[j] for j in range(7))
        y4 = x + h * sum(_DP_B4[j] * ks[j] for j in range(7))
        err = (y5 - y4).abs()
        scale = atol + rtol * torch.maximum(x.abs(), y5.abs())
        err_norm = (err / scale).pow(2).mean().sqrt().item()
        if err_norm <= 1.0 or h < 1e-5:
            x = y5
            t += h
            accepted += 1
            k_last = ks[6]  # f(t+h, y5) == k7 (FSAL)
            fac = 0.9 * (err_norm ** -0.2) if err_norm > 1e-12 else 5.0
            h *= min(max(fac, 0.2), 5.0)
        else:
            fac = max(0.9 * (err_norm ** -0.2), 0.1)
            h *= fac
    return x, nfe, accepted


@torch.no_grad()
def trajectory_geometry(model, x0: torch.Tensor, n_steps: int = 32):
    """Return per-sample straightness and kinetic energy of an ODE trajectory.

    straightness = ||phi_1(x0)-x0|| / sum_k ||phi_{t_{k+1}} - phi_{t_k}|| in (0, 1]
    kinetic_energy = sum_k ||v_theta(phi_{t_k}, t_k)|| * dt  (lower ~ more OT-like)
    """
    x = x0.clone()
    dt = 1.0 / n_steps
    B = x0.shape[0]
    arc = torch.zeros(B, device=x.device)
    ke = torch.zeros(B, device=x.device)
    for k in range(n_steps):
        t = torch.full((B,), k * dt, device=x.device)
        v = model(x, t)
        x_next = x + dt * v
        arc = arc + (x_next - x).norm(dim=1)
        ke = ke + v.norm(dim=1) * dt
        x = x_next
    disp = (x - x0).norm(dim=1)
    straightness = disp / arc.clamp_min(1e-8)
    return straightness, ke
