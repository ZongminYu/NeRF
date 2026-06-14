from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from course_nerf.visualization import (  # noqa: E402
    save_observation_grid,
    save_ray_overlay,
    save_slide,
    save_trajectory_plot,
    save_video,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a presentation-friendly NeRF story video.")
    parser.add_argument("--frames-dir", required=True)
    parser.add_argument("--trajectory-file", required=False)
    parser.add_argument("--method-dir", default="outputs\\method_figures")
    parser.add_argument("--render-summary", default="outputs\\smoke_report\\figures\\render_summary.png")
    parser.add_argument("--ray-weights", default="outputs\\smoke_report\\figures\\ray_weights.png")
    parser.add_argument("--camera-poses", default="outputs\\smoke_report\\figures\\camera_poses.png")
    parser.add_argument("--output-dir", default="outputs\\story_video")
    parser.add_argument("--fps", type=int, default=10)
    return parser.parse_args()


def load_positions(path: Path) -> np.ndarray:
    values = np.loadtxt(path, comments="#")
    return values[:, 1:4]


def image_to_float_array(path: Path) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGB")).astype(np.float32) / 255.0


def resize_float_frame(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    from PIL import Image

    image = Image.fromarray((np.clip(frame, 0.0, 1.0) * 255).astype(np.uint8))
    image = image.resize((width, height), Image.Resampling.LANCZOS)
    return np.asarray(image).astype(np.float32) / 255.0


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    asset_dir = output_dir / "assets"
    slide_dir = output_dir / "slides"
    asset_dir.mkdir(parents=True, exist_ok=True)
    slide_dir.mkdir(parents=True, exist_ok=True)

    frame_paths = sorted(Path(args.frames_dir).glob("*.png"))
    if len(frame_paths) < 2:
        raise FileNotFoundError(f"Need at least two extracted frames in {args.frames_dir}")

    observation_grid = asset_dir / "observations.png"
    ray_overlay = asset_dir / "ray_overlay.png"
    trajectory_plot = asset_dir / "trajectory.png"

    save_observation_grid(frame_paths[:8], observation_grid)
    save_ray_overlay(frame_paths[len(frame_paths) // 2], ray_overlay)

    if args.trajectory_file and Path(args.trajectory_file).exists():
        save_trajectory_plot(load_positions(Path(args.trajectory_file)), trajectory_plot)

    slide_observations = slide_dir / "slide_01_observations.png"
    slide_motion = slide_dir / "slide_02_motion.png"
    slide_method = slide_dir / "slide_03_method.png"
    slide_results = slide_dir / "slide_04_results.png"

    save_slide(
        title="1. Multi-frame monocular observations",
        subtitle="Indoor walkthrough frames provide the visual evidence NeRF will fit.",
        image_paths=[observation_grid],
        output_path=slide_observations,
    )
    motion_images = [ray_overlay]
    if trajectory_plot.exists():
        motion_images.insert(0, trajectory_plot)
    save_slide(
        title="2. Camera motion and ray casting",
        subtitle="Each frame emits rays; points sampled along a ray explain where color and density come from.",
        image_paths=motion_images,
        output_path=slide_motion,
    )
    save_slide(
        title="3. How the 3D feature field is built",
        subtitle="Multi-view rays supervise one shared continuous field; positional encoding and the MLP let us query any 3D point.",
        image_paths=[
            Path(args.method_dir) / "feature_field_construction.png",
            Path(args.method_dir) / "method_overview.png",
            Path(args.method_dir) / "positional_encoding.png",
            Path(args.method_dir) / "ray_sampling.png",
        ],
        output_path=slide_method,
    )
    save_slide(
        title="4. Rendered outputs for presentation",
        subtitle="These are the final assets to show: RGB, depth, opacity, camera layout and per-ray contribution.",
        image_paths=[args.render_summary, args.ray_weights, args.camera_poses],
        output_path=slide_results,
    )

    slide_size = (1600, 896)
    frames: list[np.ndarray] = []
    for frame_path in frame_paths[:8]:
        frame = resize_float_frame(image_to_float_array(frame_path), *slide_size)
        for _ in range(args.fps // 2):
            frames.append(frame)

    for slide in [slide_observations, slide_motion, slide_method, slide_results]:
        slide_frame = resize_float_frame(image_to_float_array(slide), *slide_size)
        for _ in range(args.fps * 2):
            frames.append(slide_frame)

    save_video(frames, output_dir / "nerf_story.mp4", fps=args.fps)
    save_video(frames, output_dir / "nerf_story.gif", fps=args.fps)


if __name__ == "__main__":
    main()
