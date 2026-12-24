"""Velocity-field networks v_theta(x, t) used across all experiments."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def time_features(t: torch.Tensor, n_freq: int = 16) -> torch.Tensor:
    """Sinusoidal embedding of scalar time t -> (B, 2*n_freq+1)."""
    t = t.reshape(-1, 1)
    freqs = torch.arange(1, n_freq + 1, device=t.device, dtype=t.dtype) * math.pi
    ang = t * freqs
    return torch.cat([t, torch.sin(ang), torch.cos(ang)], dim=1)


class MLPVelocityField(nn.Module):
    """MLP velocity field for 2D synthetic distributions (paper Sec. 6 style)."""

    def __init__(self, dim: int = 2, width: int = 128, depth: int = 4, n_freq: int = 16):
        super().__init__()
        in_dim = dim + 2 * n_freq + 1
        layers = [nn.Linear(in_dim, width), nn.SiLU()]
        for _ in range(depth - 1):
            layers += [nn.Linear(width, width), nn.SiLU()]
        self.net = nn.Sequential(*layers)
        self.head = nn.Linear(width, dim)
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.head(self.net(torch.cat([x, time_features(t, 16)], dim=1)))


class FiLMResBlock(nn.Module):
    def __init__(self, ch: int, t_dim: int = 33):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1)
        self.film = nn.Linear(t_dim, 2 * ch)
        self.norm1 = nn.GroupNorm(min(8, ch), ch)
        self.norm2 = nn.GroupNorm(min(8, ch), ch)

    def forward(self, x, t_emb):
        gamma, beta = self.film(t_emb).chunk(2, dim=1)
        gamma = gamma[:, :, None, None]
        beta = beta[:, :, None, None]
        h = F.silu(self.norm1(self.conv1(x)))
        h = gamma * h + beta
        h = self.norm2(self.conv2(h))
        return F.silu(x + h)


class ConvVelocityField(nn.Module):
    """Small conditional CNN velocity field for 8x8 digit images (CPU-friendly)."""

    def __init__(self, channels: int = 1, base: int = 32, n_freq: int = 16):
        super().__init__()
        t_dim = 2 * n_freq + 1
        self.t_net = nn.Sequential(nn.Linear(t_dim, 128), nn.SiLU(), nn.Linear(128, 128))
        self.stem = nn.Conv2d(channels, base, 3, padding=1)
        self.blocks = nn.ModuleList([FiLMResBlock(base, 128) for _ in range(3)])
        self.head = nn.Conv2d(base, channels, 3, padding=1)
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        B, C = x.shape[0], x.shape[1]
        t = t.reshape(B)
        te = self.t_net(time_features(t, 16))
        h = self.stem(x)
        for blk in self.blocks:
            h = blk(h, te)
        return self.head(h).reshape(B, C, x.shape[2], x.shape[3])
