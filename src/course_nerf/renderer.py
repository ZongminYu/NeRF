from __future__ import annotations

import torch

from .encoding import PositionalEncoder
from .model import RadianceField


def _sample_depths(
    ray_count: int,
    near: float,
    far: float,
    num_samples: int,
    randomized: bool,
    device: torch.device,
) -> torch.Tensor:
    z_vals = torch.linspace(near, far, num_samples, device=device).expand(ray_count, num_samples)
    if not randomized:
        return z_vals

    mids = 0.5 * (z_vals[:, :-1] + z_vals[:, 1:])
    lower = torch.cat([z_vals[:, :1], mids], dim=-1)
    upper = torch.cat([mids, z_vals[:, -1:]], dim=-1)
    noise = torch.rand_like(z_vals)
    return lower + (upper - lower) * noise


def render_rays(
    model: RadianceField,
    position_encoder: PositionalEncoder,
    direction_encoder: PositionalEncoder,
    rays_o: torch.Tensor,
    rays_d: torch.Tensor,
    near: float,
    far: float,
    num_samples: int = 96,
    randomized: bool = True,
    white_background: bool = True,
) -> dict[str, torch.Tensor]:
    ray_count = rays_o.shape[0]
    z_vals = _sample_depths(ray_count, near, far, num_samples, randomized, rays_o.device)
    points = rays_o[:, None, :] + rays_d[:, None, :] * z_vals[..., None]
    directions = torch.nn.functional.normalize(rays_d, dim=-1)
    viewdirs = directions[:, None, :].expand_as(points)

    encoded_positions = position_encoder(points.reshape(-1, 3))
    encoded_directions = direction_encoder(viewdirs.reshape(-1, 3))
    rgb_samples, sigma = model(encoded_positions, encoded_directions)

    rgb_samples = rgb_samples.view(ray_count, num_samples, 3)
    sigma = sigma.view(ray_count, num_samples)

    deltas = z_vals[:, 1:] - z_vals[:, :-1]
    infinity_pad = torch.full((ray_count, 1), 1e10, device=rays_o.device)
    deltas = torch.cat([deltas, infinity_pad], dim=-1)

    alpha = 1.0 - torch.exp(-sigma * deltas)
    transmittance = torch.cumprod(
        torch.cat([torch.ones((ray_count, 1), device=rays_o.device), 1.0 - alpha + 1e-10], dim=-1),
        dim=-1,
    )[:, :-1]
    weights = alpha * transmittance

    rgb = torch.sum(weights[..., None] * rgb_samples, dim=1)
    depth = torch.sum(weights * z_vals, dim=-1)
    opacity = torch.sum(weights, dim=-1)
    if white_background:
        rgb = rgb + (1.0 - opacity[..., None])

    return {
        "rgb": rgb,
        "depth": depth,
        "opacity": opacity,
        "weights": weights,
        "z_vals": z_vals,
        "alpha": alpha,
        "sigma": sigma,
        "rgb_samples": rgb_samples,
    }
