from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from course_nerf import generate_rays, load_transforms_scene, render_rays  # noqa: E402
from course_nerf.encoding import PositionalEncoder  # noqa: E402
from course_nerf.metrics import summarize_image_metrics  # noqa: E402
from course_nerf.model import RadianceField  # noqa: E402
from course_nerf.visualization import save_render_summary  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained NeRF checkpoint on train/test views.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset-dir", default=None, help="Override dataset directory saved in the checkpoint.")
    parser.add_argument("--output-dir", default="outputs\\eval")
    parser.add_argument("--split", choices=["train", "test", "all"], default="test")
    parser.add_argument("--max-images", type=int, default=None, help="Optional cap on the number of evaluated images.")
    parser.add_argument("--save-visualizations", type=int, default=3, help="Number of render summaries to save.")
    parser.add_argument("--chunk-size", type=int, default=4096)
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
    chunk_size: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    rays_o, rays_d = generate_rays(scene.height, scene.width, scene.fx, scene.fy, scene.cx, scene.cy, scene.poses[image_index].to(device), device=device)
    flat_rays_o = rays_o.reshape(-1, 3)
    flat_rays_d = torch.nn.functional.normalize(rays_d.reshape(-1, 3), dim=-1)

    outputs: dict[str, list[torch.Tensor]] = {"rgb": [], "depth": [], "opacity": []}
    for start in range(0, flat_rays_o.shape[0], chunk_size):
        batch = render_rays(
            model=model,
            position_encoder=position_encoder,
            direction_encoder=direction_encoder,
            rays_o=flat_rays_o[start : start + chunk_size],
            rays_d=flat_rays_d[start : start + chunk_size],
            near=scene.near,
            far=scene.far,
            num_samples=num_samples,
            randomized=False,
            white_background=scene.white_background,
        )
        for key in outputs:
            outputs[key].append(batch[key].cpu())

    return {
        "rgb": torch.cat(outputs["rgb"], dim=0).view(scene.height, scene.width, 3),
        "depth": torch.cat(outputs["depth"], dim=0).view(scene.height, scene.width),
        "opacity": torch.cat(outputs["opacity"], dim=0).view(scene.height, scene.width),
        "ground_truth": scene.images[image_index].cpu(),
    }


def resolve_scene(checkpoint: dict, dataset_override: str | None):
    dataset_dir = Path(dataset_override) if dataset_override else Path(checkpoint["scene"]["dataset_dir"])
    if not dataset_dir.exists():
        raise FileNotFoundError(
            "Dataset directory does not exist. Pass --dataset-dir to point to the transforms/images used for evaluation: "
            f"{dataset_dir}"
        )

    config = checkpoint["config"]
    return load_transforms_scene(
        dataset_dir=dataset_dir,
        downsample=config["downsample"],
        hold_every=config["hold_every"],
        near=checkpoint["scene"]["near"],
        far=checkpoint["scene"]["far"],
        white_background=checkpoint["scene"]["white_background"],
    )


def select_indices(scene, split: str) -> torch.Tensor:
    if split == "train":
        return scene.train_indices
    if split == "all":
        return torch.arange(len(scene.images), dtype=torch.long)
    return scene.test_indices if len(scene.test_indices) > 0 else scene.train_indices


def summarize(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": float("nan"), "std": float("nan"), "min": float("nan"), "max": float("nan")}
    return {
        "mean": float(statistics.fmean(values)),
        "std": float(statistics.pstdev(values)) if len(values) > 1 else 0.0,
        "min": float(min(values)),
        "max": float(max(values)),
    }


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    scene = resolve_scene(checkpoint, args.dataset_dir)
    config = checkpoint["config"]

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
    figure_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    indices = select_indices(scene, args.split)
    if args.max_images is not None:
        indices = indices[: args.max_images]
    if len(indices) == 0:
        raise ValueError("No images available for the requested split.")

    per_image: list[dict[str, float | int | str]] = []
    for position, image_index in enumerate(indices.tolist()):
        rendered = render_image(
            model=model,
            position_encoder=position_encoder,
            direction_encoder=direction_encoder,
            scene=scene,
            image_index=image_index,
            num_samples=config["num_samples"],
            chunk_size=args.chunk_size,
            device=device,
        )
        metrics = summarize_image_metrics(rendered["rgb"], rendered["ground_truth"])
        metrics_with_index = {
            "image_index": image_index,
            "image_path": scene.image_paths[image_index],
            **metrics,
        }
        per_image.append(metrics_with_index)

        if position < args.save_visualizations:
            save_render_summary(
                ground_truth=rendered["ground_truth"].numpy(),
                rendered=rendered["rgb"].numpy(),
                depth=rendered["depth"].numpy(),
                opacity=rendered["opacity"].numpy(),
                output_path=figure_dir / f"render_summary_{image_index:03d}.png",
            )

    summary = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "dataset_dir": str(Path(scene.image_paths[0]).resolve().parents[1] if scene.image_paths else ""),
        "split": args.split,
        "num_images": len(per_image),
        "mse": summarize([float(item["mse"]) for item in per_image]),
        "psnr": summarize([float(item["psnr"]) for item in per_image]),
        "ssim": summarize([float(item["ssim"]) for item in per_image]),
        "per_image": per_image,
    }

    with (output_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    with (output_dir / "per_image_metrics.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["image_index", "image_path", "mse", "psnr", "ssim"])
        writer.writeheader()
        writer.writerows(per_image)

    print(json.dumps({
        "split": summary["split"],
        "num_images": summary["num_images"],
        "psnr_mean": summary["psnr"]["mean"],
        "ssim_mean": summary["ssim"]["mean"],
        "mse_mean": summary["mse"]["mean"],
    }, indent=2))


if __name__ == "__main__":
    main()