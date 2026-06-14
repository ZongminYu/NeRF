from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert official tiny_nerf_data.npz into transforms JSON scene files.")
    parser.add_argument("--input", default="data\\downloads\\tiny_nerf_data.npz")
    parser.add_argument("--output-dir", default="data\\tiny_nerf")
    parser.add_argument("--hold-every", type=int, default=8, help="Use every Nth frame for the test split.")
    return parser.parse_args()


def build_metadata(frames: list[dict], focal: float, width: int, height: int) -> dict:
    return {
        "fl_x": float(focal),
        "fl_y": float(focal),
        "cx": width / 2.0,
        "cy": height / 2.0,
        "w": width,
        "h": height,
        "frames": frames,
    }


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    image_dir = output_dir / "images"
    output_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)

    data = np.load(input_path)
    images = data["images"]
    poses = data["poses"]
    focal = float(data["focal"])
    height, width = images.shape[1:3]

    train_frames: list[dict] = []
    test_frames: list[dict] = []
    for index, (image, pose) in enumerate(zip(images, poses, strict=True)):
        image_path = image_dir / f"frame_{index:03d}.png"
        image_u8 = np.clip(image * 255.0, 0.0, 255.0).astype(np.uint8)
        Image.fromarray(image_u8).save(image_path)

        frame = {
            "file_path": image_path.relative_to(output_dir).as_posix(),
            "transform_matrix": pose.astype(np.float32).tolist(),
        }
        if index % args.hold_every == 0:
            test_frames.append(frame)
        else:
            train_frames.append(frame)

    if not train_frames:
        raise ValueError("No training frames were created. Decrease --hold-every.")
    if not test_frames:
        test_frames.append(train_frames.pop())

    with (output_dir / "transforms_train.json").open("w", encoding="utf-8") as file:
        json.dump(build_metadata(train_frames, focal, width, height), file, indent=2)

    with (output_dir / "transforms_test.json").open("w", encoding="utf-8") as file:
        json.dump(build_metadata(test_frames, focal, width, height), file, indent=2)

    print(
        json.dumps(
            {
                "input": str(input_path.resolve()),
                "output_dir": str(output_dir.resolve()),
                "num_images": int(images.shape[0]),
                "train_images": len(train_frames),
                "test_images": len(test_frames),
                "image_size": [int(height), int(width)],
                "focal": focal,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()