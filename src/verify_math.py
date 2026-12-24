"""Unit checks for the mathematical identities used in the reproduction.

Run: python src/verify_math.py
"""
import torch
from flow_matching import GaussianConditionalPath, adaptive_t, sample_coupling

torch.manual_seed(0)
B = 2000
x1 = torch.randn(B, 2) * 2.0
x0 = torch.randn(B, 2)
t = torch.rand(B)

# 1. OT path: Eq.(15) evaluated at psi_t(x0) must equal Eq.(23)
p_ot = GaussianConditionalPath("ot", sigma_min=0.0)
xt = p_ot.sample(x0, x1, t)
err = (p_ot.target_velocity(xt, x1, t) - p_ot.ot_target(x0, x1)).abs().max().item()
assert err < 1e-3, err
print(f"[PASS] OT Eq.(15) == Eq.(23): max abs err = {err:.3e}")

# 2. sigma_min > 0 variant
p_ot_s = GaussianConditionalPath("ot", sigma_min=0.1)
xt_s = p_ot_s.sample(x0, x1, t)
err_s = (p_ot_s.target_velocity(xt_s, x1, t) - p_ot_s.ot_target(x0, x1)).abs().max().item()
assert err_s < 1e-3, err_s
print(f"[PASS] OT with sigma_min=0.1: max abs err = {err_s:.3e}")

# 3. VP path is finite with clamped sigma
p_vp = GaussianConditionalPath("vp", sigma_min=1e-3)
u_vp = p_vp.target_velocity(p_vp.sample(x0, x1, t), x1, t)
assert torch.isfinite(u_vp).all()
print("[PASS] VP conditional velocity is finite on t in [0,1]")

# 4. pi_lambda(t) distribution sanity (uniform mixture + mid-time bump)
for lam in (0.0, 0.3, 0.6, 0.9):
    ts = adaptive_t(200000, lam=lam)
    mid = ((ts > 0.25) & (ts < 0.75)).float().mean().item()
    assert abs(ts.mean().item() - 0.5) < 0.01
    print(f"[PASS] pi_lambda(lam={lam:.1f}): mean={ts.mean().item():.4f}, P(0.25<t<0.75)={mid:.4f}")

# 5. Endpoint coupling transport cost ordering
_, _, c_ind = sample_coupling(x1[:256], "independent")
_, _, c_hun = sample_coupling(x1[:256], "hungarian")
_, _, c_sink = sample_coupling(x1[:256], "sinkhorn")
assert c_hun < 0.5 * c_ind and c_sink < 0.5 * c_ind
print(f"[PASS] OT cost ordering: independent={c_ind:.2f}, sinkhorn={c_sink:.2f}, hungarian={c_hun:.2f}")
