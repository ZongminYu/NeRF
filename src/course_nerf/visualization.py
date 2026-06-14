from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw


def save_training_curve(losses: list[float], output_path: str | Path) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 4))
    plt.plot(losses, linewidth=1.5)
    plt.xlabel("Iteration")
    plt.ylabel("MSE Loss")
    plt.title("NeRF Training Curve")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output, dpi=180)
    plt.close()


def save_pose_plot(poses: torch.Tensor, output_path: str | Path) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    centers = poses[:, :3, 3].cpu().numpy()
    forwards = (-poses[:, :3, 2]).cpu().numpy()

    figure = plt.figure(figsize=(6, 6))
    axis = figure.add_subplot(111, projection="3d")
    axis.scatter(centers[:, 0], centers[:, 1], centers[:, 2], s=18, c=np.arange(len(centers)), cmap="viridis")
    axis.quiver(
        centers[:, 0],
        centers[:, 1],
        centers[:, 2],
        forwards[:, 0],
        forwards[:, 1],
        forwards[:, 2],
        length=0.2,
        normalize=True,
        color="crimson",
    )
    axis.set_title("Camera Poses")
    axis.set_xlabel("X")
    axis.set_ylabel("Y")
    axis.set_zlabel("Z")
    plt.tight_layout()
    plt.savefig(output, dpi=180)
    plt.close(figure)


def save_render_summary(
    ground_truth: np.ndarray,
    rendered: np.ndarray,
    depth: np.ndarray,
    opacity: np.ndarray,
    output_path: str | Path,
) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 4, figsize=(16, 4))
    axes[0].imshow(np.clip(ground_truth, 0.0, 1.0))
    axes[0].set_title("Ground Truth")
    axes[1].imshow(np.clip(rendered, 0.0, 1.0))
    axes[1].set_title("Rendered")
    depth_plot = axes[2].imshow(depth, cmap="magma")
    axes[2].set_title("Depth")
    opacity_plot = axes[3].imshow(opacity, cmap="viridis")
    axes[3].set_title("Opacity")
    for axis in axes:
        axis.axis("off")
    figure.colorbar(depth_plot, ax=axes[2], fraction=0.046, pad=0.04)
    figure.colorbar(opacity_plot, ax=axes[3], fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(output, dpi=180)
    plt.close(figure)


def save_ray_weights(z_vals: np.ndarray, weights: np.ndarray, output_path: str | Path) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 4))
    plt.plot(z_vals, weights, marker="o", linewidth=1.2, markersize=3)
    plt.xlabel("Depth Sample")
    plt.ylabel("Weight")
    plt.title("Per-Ray Volume Rendering Weights")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output, dpi=180)
    plt.close()


def save_method_figures(output_dir: str | Path) -> None:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)

    x = np.linspace(-1.0, 1.0, 512)
    figure, axis = plt.subplots(figsize=(8, 4))
    axis.plot(x, x, label="x")
    for frequency in [1, 2, 4, 8]:
        axis.plot(x, np.sin(np.pi * frequency * x), label=f"sin({frequency}pi x)")
    axis.set_title("Positional Encoding Intuition")
    axis.legend(loc="upper right", fontsize=8)
    axis.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(root / "positional_encoding.png", dpi=180)
    plt.close(figure)

    z = np.linspace(0.0, 1.0, 32)
    density = np.exp(-((z - 0.6) ** 2) / 0.01)
    weights = density / density.sum()
    figure, axis = plt.subplots(figsize=(8, 3))
    axis.scatter(z, np.ones_like(z), s=15, color="royalblue")
    axis.vlines(z, 0.0, weights / weights.max(), color="darkorange", linewidth=2)
    axis.set_title("Ray Sampling and Importance Along One Ray")
    axis.set_xlabel("Sample position")
    axis.set_yticks([])
    plt.tight_layout()
    plt.savefig(root / "ray_sampling.png", dpi=180)
    plt.close(figure)

    figure, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].scatter([0], [0], s=80, c="black")
    axes[0].plot([0, 0.6], [0, 0.2], color="royalblue")
    axes[0].scatter(np.linspace(0.05, 0.55, 8), np.linspace(0.01, 0.18, 8), c="darkorange", s=20)
    axes[0].set_title("1. Cast a ray")
    axes[1].plot(np.linspace(-1, 1, 100), np.sin(6 * np.linspace(-1, 1, 100)), color="purple")
    axes[1].set_title("2. Encode position")
    axes[2].bar(["RGB", "Density"], [0.7, 0.5], color=["seagreen", "tomato"])
    axes[2].set_title("3. Predict and render")
    for axis in axes:
        axis.set_xticks([])
        axis.set_yticks([])
    plt.tight_layout()
    plt.savefig(root / "method_overview.png", dpi=180)
    plt.close(figure)

    figure, axes = plt.subplots(1, 4, figsize=(16, 4))
    scene_point = np.array([0.55, 0.5])
    camera_positions = np.array([[0.1, 0.2], [0.15, 0.8], [0.88, 0.55]])
    for position in camera_positions:
        axes[0].scatter(position[0], position[1], s=120, c="crimson")
        axes[0].plot([position[0], scene_point[0]], [position[1], scene_point[1]], color="royalblue", linewidth=2)
    axes[0].scatter(scene_point[0], scene_point[1], s=180, c="gold")
    axes[0].set_title("1. Multi-view observations")

    ray_start = np.array([0.1, 0.2])
    ray_end = np.array([0.82, 0.72])
    axes[1].plot([ray_start[0], ray_end[0]], [ray_start[1], ray_end[1]], color="royalblue", linewidth=2.5)
    samples = np.linspace(0.12, 0.78, 8)
    axes[1].scatter(samples, np.linspace(0.24, 0.68, 8), s=50, c=np.linspace(0.2, 1.0, 8), cmap="viridis")
    axes[1].set_title("2. Sample 3D points on rays")

    grid_x, grid_y = np.meshgrid(np.linspace(0.15, 0.9, 18), np.linspace(0.15, 0.85, 14))
    field_strength = np.exp(-((grid_x - 0.55) ** 2 + (grid_y - 0.5) ** 2) / 0.03)
    axes[2].scatter(grid_x, grid_y, c=field_strength, cmap="magma", s=40)
    axes[2].text(0.47, 0.08, "Shared continuous field F(x)", color="black")
    axes[2].set_title("3. Optimize one shared 3D field")

    axes[3].scatter(grid_x, grid_y, c=field_strength, cmap="magma", s=15, alpha=0.6)
    axes[3].scatter([0.65], [0.55], s=120, c="deepskyblue")
    axes[3].annotate("query x", (0.65, 0.55), (0.72, 0.68), arrowprops={"arrowstyle": "->", "color": "black"})
    axes[3].text(0.06, 0.16, "MLP(x, d) -> feature, sigma, rgb", color="black")
    axes[3].text(0.06, 0.06, "Volume rendering integrates all queried points", color="black")
    axes[3].set_title("4. Query anywhere in 3D")

    for axis in axes:
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.set_xticks([])
        axis.set_yticks([])
    plt.tight_layout()
    plt.savefig(root / "feature_field_construction.png", dpi=180)
    plt.close(figure)


def save_gif(frames: list[np.ndarray], output_path: str | Path, fps: int = 12) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(output, [(np.clip(frame, 0.0, 1.0) * 255).astype(np.uint8) for frame in frames], fps=fps)


def save_video(frames: list[np.ndarray], output_path: str | Path, fps: int = 12) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(output, [(np.clip(frame, 0.0, 1.0) * 255).astype(np.uint8) for frame in frames], fps=fps)


def save_observation_grid(image_paths: list[str | Path], output_path: str | Path, columns: int = 4) -> None:
    loaded = [Image.open(path).convert("RGB") for path in image_paths]
    if not loaded:
        raise ValueError("At least one observation image is required.")

    thumb_width = 360
    thumb_height = int(loaded[0].height * thumb_width / loaded[0].width)
    rows = int(np.ceil(len(loaded) / columns))
    canvas = Image.new("RGB", (columns * thumb_width, rows * thumb_height + rows * 32), color=(248, 248, 248))
    drawer = ImageDraw.Draw(canvas)

    for index, image in enumerate(loaded):
        resized = image.resize((thumb_width, thumb_height), Image.Resampling.LANCZOS)
        row, column = divmod(index, columns)
        x = column * thumb_width
        y = row * (thumb_height + 32)
        canvas.paste(resized, (x, y))
        drawer.text((x + 8, y + thumb_height + 6), f"Observation {index + 1}", fill=(20, 20, 20))

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


def save_trajectory_plot(positions: np.ndarray, output_path: str | Path) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    figure = plt.figure(figsize=(10, 4))
    axis_3d = figure.add_subplot(121, projection="3d")
    axis_3d.plot(positions[:, 0], positions[:, 1], positions[:, 2], color="royalblue", linewidth=1.6)
    axis_3d.scatter(positions[0, 0], positions[0, 1], positions[0, 2], color="green", s=40, label="Start")
    axis_3d.scatter(positions[-1, 0], positions[-1, 1], positions[-1, 2], color="crimson", s=40, label="End")
    axis_3d.set_title("3D Camera Trajectory")
    axis_3d.set_xlabel("X")
    axis_3d.set_ylabel("Y")
    axis_3d.set_zlabel("Z")
    axis_3d.legend(loc="upper right")

    axis_top = figure.add_subplot(122)
    axis_top.plot(positions[:, 0], positions[:, 2], color="darkorange", linewidth=1.6)
    axis_top.scatter(positions[0, 0], positions[0, 2], color="green", s=35)
    axis_top.scatter(positions[-1, 0], positions[-1, 2], color="crimson", s=35)
    axis_top.set_title("Top View Trajectory")
    axis_top.set_xlabel("X")
    axis_top.set_ylabel("Z")
    axis_top.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output, dpi=180)
    plt.close(figure)


def save_ray_overlay(image_path: str | Path, output_path: str | Path) -> None:
    image = Image.open(image_path).convert("RGB")
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    width, height = canvas.size

    camera = (width // 2, height - 24)
    targets = [
        (int(width * 0.25), int(height * 0.30)),
        (int(width * 0.50), int(height * 0.42)),
        (int(width * 0.75), int(height * 0.35)),
    ]

    draw.ellipse((camera[0] - 8, camera[1] - 8, camera[0] + 8, camera[1] + 8), fill=(220, 20, 60))
    draw.text((camera[0] + 12, camera[1] - 18), "Camera", fill=(220, 20, 60))

    for ray_index, target in enumerate(targets, start=1):
        draw.line((camera, target), fill=(30, 144, 255), width=3)
        for ratio in np.linspace(0.2, 0.8, 5):
            px = int(camera[0] + ratio * (target[0] - camera[0]))
            py = int(camera[1] + ratio * (target[1] - camera[1]))
            draw.ellipse((px - 3, py - 3, px + 3, py + 3), fill=(255, 165, 0))
        draw.ellipse((target[0] - 6, target[1] - 6, target[0] + 6, target[1] + 6), outline=(255, 215, 0), width=3)
        draw.text((target[0] + 8, target[1] - 12), f"Ray {ray_index}", fill=(255, 215, 0))

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


def save_slide(
    title: str,
    image_paths: list[str | Path],
    output_path: str | Path,
    subtitle: str | None = None,
) -> None:
    slide_width, slide_height = 1600, 896
    margin = 32
    header_height = 100
    canvas = Image.new("RGB", (slide_width, slide_height), color=(245, 247, 250))
    drawer = ImageDraw.Draw(canvas)
    drawer.text((margin, 22), title, fill=(20, 20, 20))
    if subtitle:
        drawer.text((margin, 58), subtitle, fill=(90, 90, 90))

    loaded = [Image.open(path).convert("RGB") for path in image_paths if Path(path).exists()]
    if not loaded:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(output)
        return

    if len(loaded) == 1:
        target_boxes = [(margin, header_height + margin, slide_width - margin, slide_height - margin)]
    elif len(loaded) == 2:
        target_boxes = [
            (margin, header_height + margin, slide_width // 2 - margin // 2, slide_height - margin),
            (slide_width // 2 + margin // 2, header_height + margin, slide_width - margin, slide_height - margin),
        ]
    else:
        target_boxes = [
            (margin, header_height + margin, slide_width // 2 - margin // 2, slide_height // 2 - margin // 2),
            (slide_width // 2 + margin // 2, header_height + margin, slide_width - margin, slide_height // 2 - margin // 2),
            (margin, slide_height // 2 + margin // 2, slide_width // 2 - margin // 2, slide_height - margin),
            (slide_width // 2 + margin // 2, slide_height // 2 + margin // 2, slide_width - margin, slide_height - margin),
        ]

    for image, box in zip(loaded, target_boxes):
        x0, y0, x1, y1 = box
        box_width = x1 - x0
        box_height = y1 - y0
        resized = image.copy()
        resized.thumbnail((box_width, box_height), Image.Resampling.LANCZOS)
        paste_x = x0 + (box_width - resized.width) // 2
        paste_y = y0 + (box_height - resized.height) // 2
        canvas.paste(resized, (paste_x, paste_y))

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)
