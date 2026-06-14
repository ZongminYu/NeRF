from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from course_nerf.camera import generate_rays  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a tiny synthetic NeRF scene for smoke tests and evaluation demos.")
    parser.add_argument("--output-dir", default="tmp\\toy_scene")
    parser.add_argument("--train-views", type=int, default=8)
    parser.add_argument("--test-views", type=int, default=2)
    parser.add_argument("--height", type=int, default=48)
    parser.add_argument("--width", type=int, default=48)
    parser.add_argument("--camera-radius", type=float, default=3.2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def look_at(camera_position: torch.Tensor, target: torch.Tensor, up_hint: torch.Tensor) -> torch.Tensor:
    forward = target - camera_position
    forward = forward / forward.norm()
    right = torch.cross(forward, up_hint, dim=0)
    right = right / right.norm()
    true_up = torch.cross(right, forward, dim=0)
    true_up = true_up / true_up.norm()

    pose = torch.eye(4, dtype=torch.float32)
    pose[:3, 0] = right
    pose[:3, 1] = true_up
    pose[:3, 2] = -forward
    pose[:3, 3] = camera_position
    return pose


def render_scene(height: int, width: int, focal: float, pose: torch.Tensor) -> np.ndarray:
    rays_o, rays_d = generate_rays(height, width, focal, focal, width / 2.0, height / 2.0, pose)
    rays_o = rays_o.reshape(-1, 3)
    rays_d = torch.nn.functional.normalize(rays_d.reshape(-1, 3), dim=-1)

    background = torch.ones((rays_o.shape[0], 3), dtype=torch.float32)
    color = background.clone()
    best_t = torch.full((rays_o.shape[0],), float("inf"), dtype=torch.float32)

    light_dir = torch.tensor([0.4, 0.8, 0.45], dtype=torch.float32)
    light_dir = light_dir / light_dir.norm()

    spheres = [
        (torch.tensor([0.0, -0.05, 0.0], dtype=torch.float32), 0.55, torch.tensor([0.92, 0.32, 0.25], dtype=torch.float32)),
        (torch.tensor([-0.7, -0.25, 0.55], dtype=torch.float32), 0.33, torch.tensor([0.20, 0.55, 0.95], dtype=torch.float32)),
    ]

    for center, radius, base_color in spheres:
        oc = rays_o - center
        a = torch.sum(rays_d * rays_d, dim=-1)
        b = 2.0 * torch.sum(oc * rays_d, dim=-1)
        c = torch.sum(oc * oc, dim=-1) - radius * radius
        discriminant = b * b - 4.0 * a * c
        hit_mask = discriminant > 0.0
        if not torch.any(hit_mask):
            continue

        sqrt_disc = torch.sqrt(torch.clamp(discriminant, min=0.0))
        t0 = (-b - sqrt_disc) / (2.0 * a)
        t1 = (-b + sqrt_disc) / (2.0 * a)
        t = torch.where(t0 > 1e-4, t0, t1)
        valid = hit_mask & (t > 1e-4) & (t < best_t)
        if not torch.any(valid):
            continue

        hit_points = rays_o[valid] + t[valid, None] * rays_d[valid]
        normals = torch.nn.functional.normalize(hit_points - center, dim=-1)
        diffuse = torch.clamp(torch.sum(normals * light_dir, dim=-1, keepdim=True), min=0.0)
        shaded = base_color[None, :] * (0.30 + 0.70 * diffuse)

        best_t[valid] = t[valid]
        color[valid] = shaded

    plane_y = -0.95
    denominator = rays_d[:, 1]
    plane_t = (plane_y - rays_o[:, 1]) / (denominator + 1e-8)
    plane_valid = torch.abs(denominator) > 1e-5
    plane_valid = plane_valid & (plane_t > 1e-4) & (plane_t < best_t)
    if torch.any(plane_valid):
        plane_points = rays_o[plane_valid] + plane_t[plane_valid, None] * rays_d[plane_valid]
        checker = ((torch.floor((plane_points[:, 0] + 2.0) * 2.0) + torch.floor((plane_points[:, 2] + 2.0) * 2.0)) % 2 == 0)
        base_a = torch.tensor([0.93, 0.93, 0.90], dtype=torch.float32)
        base_b = torch.tensor([0.72, 0.78, 0.82], dtype=torch.float32)
        plane_color = torch.where(checker[:, None], base_a[None, :], base_b[None, :])
        plane_normal = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32)
        diffuse = torch.clamp(torch.dot(plane_normal, light_dir), min=0.0)
        plane_color = plane_color * (0.45 + 0.55 * diffuse)
        best_t[plane_valid] = plane_t[plane_valid]
        color[plane_valid] = plane_color

    return color.view(height, width, 3).clamp(0.0, 1.0).numpy()


def save_metadata(output_dir: Path, file_name: str, frames: list[dict], focal: float, width: int, height: int) -> None:
    metadata = {
        "fl_x": focal,
        "fl_y": focal,
        "cx": width / 2.0,
        "cy": height / 2.0,
        "w": width,
        "h": height,
        "frames": frames,
    }
    with (output_dir / file_name).open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    output_dir = Path(args.output_dir)
    image_dir = output_dir / "images"
    output_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)

    total_views = args.train_views + args.test_views
    target = torch.tensor([0.0, -0.15, 0.0], dtype=torch.float32)
    up_hint = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32)
    focal = 0.5 * args.width / math.tan(math.radians(40.0) / 2.0)

    train_frames: list[dict] = []
    test_frames: list[dict] = []

    for view_index in range(total_views):
        angle = 2.0 * math.pi * view_index / total_views
        elevation = 0.25 + 0.12 * math.sin(2.0 * angle)
        camera_position = torch.tensor(
            [
                args.camera_radius * math.cos(angle),
                elevation,
                args.camera_radius * math.sin(angle),
            ],
            dtype=torch.float32,
        )
        pose = look_at(camera_position, target, up_hint)
        image = render_scene(args.height, args.width, focal, pose)

        image_name = f"images/view_{view_index:03d}.png"
        Image.fromarray((image * 255.0).astype(np.uint8)).save(output_dir / image_name)
        frame = {"file_path": image_name.replace('\\', '/'), "transform_matrix": pose.tolist()}
        if view_index < args.train_views:
            train_frames.append(frame)
        else:
            test_frames.append(frame)

    save_metadata(output_dir, "transforms_train.json", train_frames, focal, args.width, args.height)
    save_metadata(output_dir, "transforms_test.json", test_frames, focal, args.width, args.height)

    print(
        json.dumps(
            {
                "output_dir": str(output_dir.resolve()),
                "train_views": len(train_frames),
                "test_views": len(test_frames),
                "height": args.height,
                "width": args.width,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()