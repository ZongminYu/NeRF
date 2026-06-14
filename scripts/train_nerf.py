from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from tqdm import trange

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from course_nerf import build_ray_bundle, load_transforms_scene, render_rays  # noqa: E402
from course_nerf.encoding import PositionalEncoder  # noqa: E402
from course_nerf.metrics import summarize_image_metrics  # noqa: E402
from course_nerf.model import RadianceField  # noqa: E402
from course_nerf.visualization import save_pose_plot, save_render_summary, save_training_curve  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a minimal NeRF model for a course project.")
    parser.add_argument("--dataset-dir", required=True, help="Directory containing transforms JSON and images.")
    parser.add_argument("--output-dir", default="outputs\\run", help="Directory for checkpoints and figures.")
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--num-samples", type=int, default=96)
    parser.add_argument("--hidden-dim", type=int, default=192)
    parser.add_argument("--num-layers", type=int, default=8)
    parser.add_argument("--position-frequencies", type=int, default=10)
    parser.add_argument("--direction-frequencies", type=int, default=4)
    parser.add_argument("--near", type=float, default=2.0)
    parser.add_argument("--far", type=float, default=6.0)
    parser.add_argument("--downsample", type=int, default=1)
    parser.add_argument("--hold-every", type=int, default=8)
    parser.add_argument("--validate-every", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


@torch.no_grad()
def render_image(
    model: RadianceField,
    position_encoder: PositionalEncoder,
    direction_encoder: PositionalEncoder,
    scene,
    image_index: int,
    num_samples: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    rays_o, rays_d, colors = build_ray_bundle(scene, torch.tensor([image_index], dtype=torch.long))
    chunk = 4096
    outputs: dict[str, list[torch.Tensor]] = {"rgb": [], "depth": [], "opacity": [], "weights": [], "z_vals": []}

    for start in range(0, rays_o.shape[0], chunk):
        bundle = render_rays(
            model=model,
            position_encoder=position_encoder,
            direction_encoder=direction_encoder,
            rays_o=rays_o[start : start + chunk].to(device),
            rays_d=rays_d[start : start + chunk].to(device),
            near=scene.near,
            far=scene.far,
            num_samples=num_samples,
            randomized=False,
            white_background=scene.white_background,
        )
        for key in outputs:
            outputs[key].append(bundle[key].cpu())

    rgb = torch.cat(outputs["rgb"], dim=0).view(scene.height, scene.width, 3)
    depth = torch.cat(outputs["depth"], dim=0).view(scene.height, scene.width)
    opacity = torch.cat(outputs["opacity"], dim=0).view(scene.height, scene.width)
    weights = torch.cat(outputs["weights"], dim=0)
    z_vals = torch.cat(outputs["z_vals"], dim=0)

    return {
        "rgb": rgb,
        "depth": depth,
        "opacity": opacity,
        "weights": weights,
        "z_vals": z_vals,
        "ground_truth": colors.view(scene.height, scene.width, 3),
    }


@torch.no_grad()
def evaluate_split(
    model: RadianceField,
    position_encoder: PositionalEncoder,
    direction_encoder: PositionalEncoder,
    scene,
    indices: torch.Tensor,
    num_samples: int,
    device: torch.device,
) -> dict[str, float | int]:
    if len(indices) == 0:
        return {"num_images": 0, "mse": float("nan"), "psnr": float("nan"), "ssim": float("nan")}

    mse_values: list[float] = []
    psnr_values: list[float] = []
    ssim_values: list[float] = []
    for image_index in indices.tolist():
        preview = render_image(
            model=model,
            position_encoder=position_encoder,
            direction_encoder=direction_encoder,
            scene=scene,
            image_index=image_index,
            num_samples=num_samples,
            device=device,
        )
        metrics = summarize_image_metrics(preview["rgb"], preview["ground_truth"])
        mse_values.append(metrics["mse"])
        psnr_values.append(metrics["psnr"])
        ssim_values.append(metrics["ssim"])

    return {
        "num_images": len(mse_values),
        "mse": float(sum(mse_values) / len(mse_values)),
        "psnr": float(sum(psnr_values) / len(psnr_values)),
        "ssim": float(sum(ssim_values) / len(ssim_values)),
    }


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    output_dir = Path(args.output_dir)
    figure_dir = output_dir / "figures"
    checkpoint_dir = output_dir / "checkpoints"
    figure_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    scene = load_transforms_scene(
        dataset_dir=args.dataset_dir,
        downsample=args.downsample,
        hold_every=args.hold_every,
        near=args.near,
        far=args.far,
    )
    train_rays_o, train_rays_d, train_rgb = build_ray_bundle(scene, scene.train_indices)

    position_encoder = PositionalEncoder(num_frequencies=args.position_frequencies)
    direction_encoder = PositionalEncoder(num_frequencies=args.direction_frequencies)
    model = RadianceField(
        position_dim=position_encoder.output_dims,
        direction_dim=direction_encoder.output_dims,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    losses: list[float] = []
    validation_index = int(scene.test_indices[0].item() if len(scene.test_indices) > 0 else scene.train_indices[0].item())

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    train_start = time.perf_counter()

    progress = trange(args.iterations, desc="Training", leave=False)
    for iteration in progress:
        sample_ids = torch.randint(0, train_rays_o.shape[0], (args.batch_size,))
        rays_o = train_rays_o[sample_ids].to(device)
        rays_d = train_rays_d[sample_ids].to(device)
        target_rgb = train_rgb[sample_ids].to(device)

        render = render_rays(
            model=model,
            position_encoder=position_encoder,
            direction_encoder=direction_encoder,
            rays_o=rays_o,
            rays_d=rays_d,
            near=scene.near,
            far=scene.far,
            num_samples=args.num_samples,
            randomized=True,
            white_background=scene.white_background,
        )
        loss = torch.mean((render["rgb"] - target_rgb) ** 2)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        losses.append(float(loss.item()))
        progress.set_postfix(loss=f"{loss.item():.6f}")

        if (iteration + 1) % args.validate_every == 0 or iteration == args.iterations - 1:
            model.eval()
            preview = render_image(
                model=model,
                position_encoder=position_encoder,
                direction_encoder=direction_encoder,
                scene=scene,
                image_index=validation_index,
                num_samples=args.num_samples,
                device=device,
            )
            save_render_summary(
                ground_truth=preview["ground_truth"].numpy(),
                rendered=preview["rgb"].numpy(),
                depth=preview["depth"].numpy(),
                opacity=preview["opacity"].numpy(),
                output_path=figure_dir / f"render_summary_{iteration + 1:06d}.png",
            )
            model.train()

    save_training_curve(losses, figure_dir / "loss_curve.png")
    save_pose_plot(scene.poses, figure_dir / "camera_poses.png")

    elapsed_seconds = time.perf_counter() - train_start
    iterations_per_second = (len(losses) / elapsed_seconds) if elapsed_seconds > 0 else float("nan")
    peak_gpu_memory_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
        if device.type == "cuda"
        else None
    )

    checkpoint = {
        "model_state": model.state_dict(),
        "scene": {
            "dataset_dir": str(Path(args.dataset_dir).resolve()),
            "near": scene.near,
            "far": scene.far,
            "white_background": scene.white_background,
            "height": scene.height,
            "width": scene.width,
        },
        "config": {
            "hidden_dim": args.hidden_dim,
            "num_layers": args.num_layers,
            "position_frequencies": args.position_frequencies,
            "direction_frequencies": args.direction_frequencies,
            "num_samples": args.num_samples,
            "downsample": args.downsample,
            "hold_every": args.hold_every,
        },
        "losses": losses,
    }
    torch.save(checkpoint, checkpoint_dir / "latest.pt")

    model.eval()
    eval_indices = scene.test_indices if len(scene.test_indices) > 0 else scene.train_indices[:1]
    evaluation = evaluate_split(
        model=model,
        position_encoder=position_encoder,
        direction_encoder=direction_encoder,
        scene=scene,
        indices=eval_indices,
        num_samples=args.num_samples,
        device=device,
    )

    metrics = {
        "final_loss": losses[-1],
        "num_iterations": len(losses),
        "train_rays": int(train_rays_o.shape[0]),
        "eval_split": "test" if len(scene.test_indices) > 0 else "train_preview",
        "efficiency": {
            "elapsed_seconds": elapsed_seconds,
            "iterations_per_second": iterations_per_second,
            "seconds_per_iteration": (elapsed_seconds / len(losses)) if losses else float("nan"),
            "peak_gpu_memory_mb": peak_gpu_memory_mb,
        },
        "train_config": {
            "iterations": args.iterations,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "num_samples": args.num_samples,
            "hidden_dim": args.hidden_dim,
            "num_layers": args.num_layers,
            "position_frequencies": args.position_frequencies,
            "direction_frequencies": args.direction_frequencies,
            "seed": args.seed,
            "device": str(device),
        },
        "eval": evaluation,
    }
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)


if __name__ == "__main__":
    main()
