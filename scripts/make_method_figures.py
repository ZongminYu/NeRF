from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from course_nerf.visualization import save_method_figures  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="Create presentation-friendly NeRF method figures.")
    parser.add_argument("--output-dir", default="outputs\\method_figures")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    save_method_figures(Path(args.output_dir))
