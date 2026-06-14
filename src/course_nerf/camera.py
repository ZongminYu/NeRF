from __future__ import annotations

import math

import torch


def generate_rays(
    height: int,
    width: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    c2w: torch.Tensor,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if device is None:
        device = c2w.device

    xs = torch.arange(width, device=device, dtype=torch.float32)
    ys = torch.arange(height, device=device, dtype=torch.float32)
    grid_x, grid_y = torch.meshgrid(xs, ys, indexing="xy")

    dirs = torch.stack(
        [
            (grid_x - cx) / fx,
            -(grid_y - cy) / fy,
            -torch.ones_like(grid_x),
        ],
        dim=-1,
    )

    rays_d = torch.sum(dirs[..., None, :] * c2w[:3, :3], dim=-1)
    rays_o = c2w[:3, 3].expand_as(rays_d)
    return rays_o, rays_d


def build_orbit_poses(reference_poses: torch.Tensor, num_frames: int = 40) -> torch.Tensor:
    centers = reference_poses[:, :3, 3]
    scene_center = centers.mean(dim=0)
    offsets = centers - scene_center
    radius = offsets.norm(dim=-1).median().item()
    radius = max(radius, 1e-2)

    up = reference_poses[:, :3, 1].mean(dim=0)
    up = up / up.norm()

    start = offsets[0]
    start = start - torch.dot(start, up) * up
    if start.norm() < 1e-4:
        start = torch.tensor([1.0, 0.0, 0.0], device=reference_poses.device)
    axis_a = start / start.norm()
    axis_b = torch.cross(up, axis_a, dim=0)
    axis_b = axis_b / axis_b.norm()

    poses: list[torch.Tensor] = []
    for angle in torch.linspace(0.0, 2.0 * math.pi, num_frames + 1, device=reference_poses.device)[:-1]:
        center = scene_center + radius * (math.cos(angle.item()) * axis_a + math.sin(angle.item()) * axis_b)
        forward = scene_center - center
        forward = forward / forward.norm()
        right = torch.cross(forward, up, dim=0)
        right = right / right.norm()
        true_up = torch.cross(right, forward, dim=0)
        true_up = true_up / true_up.norm()

        c2w = torch.eye(4, device=reference_poses.device)
        c2w[:3, 0] = right
        c2w[:3, 1] = true_up
        c2w[:3, 2] = -forward
        c2w[:3, 3] = center
        poses.append(c2w)

    return torch.stack(poses, dim=0)
