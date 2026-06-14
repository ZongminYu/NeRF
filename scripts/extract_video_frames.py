from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v2 as imageio


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract frames from a monocular video.")
    parser.add_argument("--video", required=True, help="Input video path.")
    parser.add_argument("--output", required=True, help="Directory to store extracted frames.")
    parser.add_argument("--step", type=int, default=5, help="Keep one frame every N frames.")
    parser.add_argument("--limit", type=int, default=0, help="Optional maximum number of saved frames.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    reader = imageio.get_reader(args.video)
    saved = 0
    for frame_index, frame in enumerate(reader):
        if frame_index % args.step != 0:
            continue
        imageio.imwrite(output_dir / f"frame_{saved:04d}.png", frame)
        saved += 1
        if args.limit and saved >= args.limit:
            break
    reader.close()
    print(f"Saved {saved} frames to {output_dir}")


if __name__ == "__main__":
    main()
