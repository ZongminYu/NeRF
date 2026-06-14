from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from course_nerf import build_orbit_poses, generate_rays, load_transforms_scene, render_rays  # noqa: E402
from course_nerf.encoding import PositionalEncoder  # noqa: E402
from course_nerf.model import RadianceField  # noqa: E402
from course_nerf.visualization import (  # noqa: E402
    save_gif,
    save_pose_plot,
    save_ray_weights,
    save_render_summary,
    save_training_curve,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render report assets from a trained NeRF checkpoint.")
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", default="outputs\\report")
    parser.add_argument("--image-index", type=int, default=-1)
    parser.add_argument("--orbit-frames", type=int, default=24)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


@torch.no_grad()
def render_pose(model, position_encoder, direction_encoder, scene, pose, num_samples, device):
    rays_o, rays_d = generate_rays(scene.height, scene.width, scene.fx, scene.fy, scene.cx, scene.cy, pose.to(device), device=device)
    flat_rays_o = rays_o.reshape(-1, 3)
    flat_rays_d = torch.nn.functional.normalize(rays_d.reshape(-1, 3), dim=-1)

    outputs = {"rgb": [], "depth": [], "opacity": [], "weights": [], "z_vals": []}
    chunk = 4096
    for start in range(0, flat_rays_o.shape[0], chunk):
        rendered = render_rays(
            model=model,
            position_encoder=position_encoder,
            direction_encoder=direction_encoder,
            rays_o=flat_rays_o[start : start + chunk],
            rays_d=flat_rays_d[start : start + chunk],
            near=scene.near,
            far=scene.far,
            num_samples=num_samples,
            randomized=False,
            white_background=scene.white_background,
        )
        for key in outputs:
            outputs[key].append(rendered[key].cpu())

    rgb = torch.cat(outputs["rgb"]).view(scene.height, scene.width, 3).numpy()
    depth = torch.cat(outputs["depth"]).view(scene.height, scene.width).numpy()
    opacity = torch.cat(outputs["opacity"]).view(scene.height, scene.width).numpy()
    weights = torch.cat(outputs["weights"]).numpy()
    z_vals = torch.cat(outputs["z_vals"]).numpy()
    return rgb, depth, opacity, weights, z_vals


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    config = checkpoint["config"]

    scene = load_transforms_scene(
        dataset_dir=args.dataset_dir,
        downsample=config["downsample"],
        hold_every=config["hold_every"],
        near=checkpoint["scene"]["near"],
        far=checkpoint["scene"]["far"],
        white_background=checkpoint["scene"]["white_background"],
    )

    position_encoder = PositionalEncoder(num_frequencies=config["position_frequencies"])
    direction_encoder = PositionalEncoder(num_frequencies=config["direction_frequencies"])
    model = RadianceField(
        position_dim=position_encoder.output_dims,
        direction_dim=direction_encoder.output_dims,
        hidden_dim=config["hidden_dim"],
        num_layers=config["num_layers"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    image_index = int(scene.test_indices[0].item() if len(scene.test_indices) > 0 else scene.train_indices[0].item())
    if 0 <= args.image_index < len(scene.images):
        image_index = args.image_index

    rgb, depth, opacity, weights, z_vals = render_pose(
        model=model,
        position_encoder=position_encoder,
        direction_encoder=direction_encoder,
        scene=scene,
        pose=scene.poses[image_index],
        num_samples=config["num_samples"],
        device=device,
    )

    save_render_summary(
        ground_truth=scene.images[image_index].numpy(),
        rendered=rgb,
        depth=depth,
        opacity=opacity,
        output_path=figure_dir / "render_summary.png",
    )
    center_ray = (scene.height * scene.width) // 2
    save_ray_weights(z_vals[center_ray], weights[center_ray], figure_dir / "ray_weights.png")
    save_pose_plot(scene.poses, figure_dir / "camera_poses.png")
    save_training_curve(checkpoint.get("losses", []), figure_dir / "loss_curve.png")

    orbit_poses = build_orbit_poses(scene.poses.to(device), num_frames=args.orbit_frames)
    frames: list[np.ndarray] = []
    for pose in orbit_poses:
        orbit_rgb, _, _, _, _ = render_pose(
            model=model,
            position_encoder=position_encoder,
            direction_encoder=direction_encoder,
            scene=scene,
            pose=pose,
            num_samples=config["num_samples"],
            device=device,
        )
        frames.append(orbit_rgb)
    save_gif(frames, output_dir / "orbit.gif", fps=12)


if __name__ == "__main__":
    main()
