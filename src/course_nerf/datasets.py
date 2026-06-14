from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .camera import generate_rays


@dataclass
class NeRFScene:
    images: torch.Tensor
    poses: torch.Tensor
    height: int
    width: int
    fx: float
    fy: float
    cx: float
    cy: float
    train_indices: torch.Tensor
    test_indices: torch.Tensor
    image_paths: list[str]
    white_background: bool
    near: float
    far: float


def _resolve_json_paths(dataset_dir: Path) -> tuple[Path, Path | None]:
    train_json = dataset_dir / "transforms_train.json"
    test_json = dataset_dir / "transforms_test.json"
    single_json = dataset_dir / "transforms.json"

    if train_json.exists():
        return train_json, test_json if test_json.exists() else None
    if single_json.exists():
        return single_json, None
    raise FileNotFoundError(f"Could not find transforms JSON under {dataset_dir}")


def _load_image(path: Path, downsample: int, white_background: bool) -> np.ndarray:
    image = Image.open(path)
    if downsample > 1:
        new_size = (image.width // downsample, image.height // downsample)
        image = image.resize(new_size, Image.Resampling.LANCZOS)

    array = np.asarray(image).astype(np.float32) / 255.0
    if array.ndim == 2:
        array = np.repeat(array[..., None], 3, axis=-1)
    if array.shape[-1] == 4:
        rgb = array[..., :3]
        alpha = array[..., 3:4]
        background = np.ones_like(rgb) if white_background else np.zeros_like(rgb)
        array = rgb * alpha + background * (1.0 - alpha)
    return array[..., :3]


def _camera_intrinsics(metadata: dict, width: int, height: int, downsample: int) -> tuple[float, float, float, float]:
    if "fl_x" in metadata:
        fx = float(metadata["fl_x"]) / downsample
        fy = float(metadata.get("fl_y", metadata["fl_x"])) / downsample
        cx = float(metadata.get("cx", width / 2.0))
        cy = float(metadata.get("cy", height / 2.0))
        return fx, fy, cx / downsample, cy / downsample

    camera_angle_x = float(metadata["camera_angle_x"])
    fx = 0.5 * width / math.tan(0.5 * camera_angle_x)
    fy = fx
    cx = width / 2.0
    cy = height / 2.0
    return fx, fy, cx, cy


def _collect_frames(dataset_dir: Path, metadata: dict, downsample: int, white_background: bool) -> tuple[list[np.ndarray], list[np.ndarray], list[str]]:
    images: list[np.ndarray] = []
    poses: list[np.ndarray] = []
    image_paths: list[str] = []

    for frame in metadata["frames"]:
        file_path = Path(frame["file_path"])
        if not file_path.suffix:
            file_path = file_path.with_suffix(".png")
        resolved = dataset_dir / file_path
        if not resolved.exists():
            raise FileNotFoundError(f"Missing image file: {resolved}")
        images.append(_load_image(resolved, downsample=downsample, white_background=white_background))
        poses.append(np.asarray(frame["transform_matrix"], dtype=np.float32))
        image_paths.append(str(resolved))

    return images, poses, image_paths


def load_transforms_scene(
    dataset_dir: str | Path,
    downsample: int = 1,
    hold_every: int = 8,
    white_background: bool = True,
    near: float = 2.0,
    far: float = 6.0,
) -> NeRFScene:
    root = Path(dataset_dir)
    train_json, test_json = _resolve_json_paths(root)

    with train_json.open("r", encoding="utf-8") as file:
        train_meta = json.load(file)

    train_images, train_poses, train_paths = _collect_frames(root, train_meta, downsample, white_background)
    height, width = train_images[0].shape[:2]
    fx, fy, cx, cy = _camera_intrinsics(train_meta, width, height, downsample)

    if test_json is not None:
        with test_json.open("r", encoding="utf-8") as file:
            test_meta = json.load(file)
        test_images, test_poses, test_paths = _collect_frames(root, test_meta, downsample, white_background)
        images = train_images + test_images
        poses = train_poses + test_poses
        image_paths = train_paths + test_paths
        train_indices = torch.arange(len(train_images), dtype=torch.long)
        test_indices = torch.arange(len(train_images), len(images), dtype=torch.long)
    else:
        images = train_images
        poses = train_poses
        image_paths = train_paths
        indices = torch.arange(len(images), dtype=torch.long)
        test_mask = indices % hold_every == 0
        test_indices = indices[test_mask]
        train_indices = indices[~test_mask]
        if len(train_indices) == 0:
            train_indices = indices
            test_indices = indices[:1]

    return NeRFScene(
        images=torch.from_numpy(np.stack(images)).float(),
        poses=torch.from_numpy(np.stack(poses)).float(),
        height=height,
        width=width,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        train_indices=train_indices,
        test_indices=test_indices,
        image_paths=image_paths,
        white_background=white_background,
        near=near,
        far=far,
    )


def build_ray_bundle(scene: NeRFScene, indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    origins: list[torch.Tensor] = []
    directions: list[torch.Tensor] = []
    colors: list[torch.Tensor] = []

    for index in indices.tolist():
        rays_o, rays_d = generate_rays(
            height=scene.height,
            width=scene.width,
            fx=scene.fx,
            fy=scene.fy,
            cx=scene.cx,
            cy=scene.cy,
            c2w=scene.poses[index],
        )
        origins.append(rays_o.reshape(-1, 3))
        directions.append(torch.nn.functional.normalize(rays_d.reshape(-1, 3), dim=-1))
        colors.append(scene.images[index].reshape(-1, 3))

    return torch.cat(origins, dim=0), torch.cat(directions, dim=0), torch.cat(colors, dim=0)
