from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from course_nerf import build_ray_bundle, load_transforms_scene, render_rays  # noqa: E402
from course_nerf.encoding import PositionalEncoder  # noqa: E402
from course_nerf.model import RadianceField  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark training-step efficiency for a NeRF config.")
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--learning-rate", type=float, default=5e-4)

    parser.add_argument("--num-samples", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--position-frequencies", type=int, default=8)
    parser.add_argument("--direction-frequencies", type=int, default=4)

    parser.add_argument("--near", type=float, default=2.0)
    parser.add_argument("--far", type=float, default=6.0)
    parser.add_argument("--downsample", type=int, default=1)
    parser.add_argument("--hold-every", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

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

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    step_times: list[float] = []
    total_steps = args.warmup + args.steps

    for step in range(total_steps):
        sample_ids = torch.randint(0, train_rays_o.shape[0], (args.batch_size,))
        rays_o = train_rays_o[sample_ids].to(device)
        rays_d = train_rays_d[sample_ids].to(device)
        target_rgb = train_rgb[sample_ids].to(device)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()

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

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t1 = time.perf_counter()

        if step >= args.warmup:
            step_times.append(t1 - t0)

    elapsed = float(sum(step_times))
    iterations_per_second = float(args.steps / elapsed) if elapsed > 0 else float("nan")
    seconds_per_iteration = float(elapsed / args.steps) if args.steps > 0 else float("nan")
    peak_gpu_memory_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
        if device.type == "cuda"
        else None
    )

    result = {
        "steps": args.steps,
        "warmup": args.warmup,
        "elapsed_seconds": elapsed,
        "iterations_per_second": iterations_per_second,
        "seconds_per_iteration": seconds_per_iteration,
        "peak_gpu_memory_mb": peak_gpu_memory_mb,
        "config": {
            "num_samples": args.num_samples,
            "hidden_dim": args.hidden_dim,
            "num_layers": args.num_layers,
            "position_frequencies": args.position_frequencies,
            "direction_frequencies": args.direction_frequencies,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "device": str(device),
        },
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
