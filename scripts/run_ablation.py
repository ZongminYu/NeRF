"""Run a structured ablation study: only one variable changes per group.

Groups
------
A1  position_frequencies  : 4 / 6 / 8* / 10
A2  num_samples            : 16 / 32 / 64* / 128
A3  network capacity       : (hid=64, L=4) / (hid=128, L=6)* / (hid=192, L=8)

(*) marks the shared baseline config.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Shared baseline that every group anchors to
# ---------------------------------------------------------------------------
BASELINE = dict(
    iterations=2000,
    batch_size=4096,
    learning_rate=5e-4,
    num_samples=64,
    hidden_dim=128,
    num_layers=6,
    position_frequencies=8,
    direction_frequencies=4,
    near=2.0,
    far=6.0,
    validate_every=2000,
)

# ---------------------------------------------------------------------------
# Ablation plan  {group_name: [{override_kwargs}, ...]}
# ---------------------------------------------------------------------------
ABLATIONS: dict[str, list[dict]] = {
    "A1_pos_freq": [
        {"position_frequencies": 4,  "label": "L_pos=4"},
        {"position_frequencies": 6,  "label": "L_pos=6"},
        {"position_frequencies": 8,  "label": "L_pos=8 (baseline)"},
        {"position_frequencies": 10, "label": "L_pos=10"},
    ],
    "A2_num_samples": [
        {"num_samples": 16,  "label": "N=16"},
        {"num_samples": 32,  "label": "N=32"},
        {"num_samples": 64,  "label": "N=64 (baseline)"},
        {"num_samples": 128, "label": "N=128"},
    ],
    "A3_network_size": [
        {"hidden_dim": 64,  "num_layers": 4, "label": "64×4 (small)"},
        {"hidden_dim": 128, "num_layers": 6, "label": "128×6 (baseline)"},
        {"hidden_dim": 192, "num_layers": 8, "label": "192×8 (large)"},
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Orchestrate NeRF ablation experiments.")
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--output-root", default="outputs/ablation")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--groups", nargs="+", default=list(ABLATIONS.keys()),
                        help="Which groups to run. Default: all.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print commands without executing them.")
    return parser.parse_args()


def cfg_to_args(cfg: dict) -> list[str]:
    """Convert a flat config dict into CLI arguments for train_nerf.py."""
    mapping = {
        "iterations":           "--iterations",
        "batch_size":           "--batch-size",
        "learning_rate":        "--learning-rate",
        "num_samples":          "--num-samples",
        "hidden_dim":           "--hidden-dim",
        "num_layers":           "--num-layers",
        "position_frequencies": "--position-frequencies",
        "direction_frequencies":"--direction-frequencies",
        "near":                 "--near",
        "far":                  "--far",
        "validate_every":       "--validate-every",
    }
    args: list[str] = []
    for key, flag in mapping.items():
        if key in cfg:
            args += [flag, str(cfg[key])]
    return args


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root)
    train_script = str(PROJECT_ROOT / "scripts" / "train_nerf.py")
    eval_script  = str(PROJECT_ROOT / "scripts" / "evaluate_nerf.py")

    summary: dict[str, list[dict]] = {}

    for group_name in args.groups:
        if group_name not in ABLATIONS:
            print(f"[WARN] Unknown group {group_name!r}, skipping.")
            continue

        group_summary: list[dict] = []
        for run_cfg in ABLATIONS[group_name]:
            label = run_cfg.get("label", "")
            run_name = (label.replace(" ", "_").replace("(", "").replace(")", "")
                            .replace("*", "").replace("=", "").replace("×", "x")
                            .replace("/", "_"))
            run_dir = output_root / group_name / run_name

            # Merge baseline + overrides (drop "label" key)
            full_cfg = {**BASELINE, **{k: v for k, v in run_cfg.items() if k != "label"}}

            # ---- TRAIN ----
            train_cmd = [
                sys.executable, train_script,
                "--dataset-dir", args.dataset_dir,
                "--output-dir", str(run_dir),
                "--device", args.device,
            ] + cfg_to_args(full_cfg)

            print(f"\n[{group_name}] {label}")
            print("  TRAIN:", " ".join(train_cmd))

            if not args.dry_run:
                checkpoint = run_dir / "checkpoints" / "latest.pt"
                if checkpoint.exists():
                    print("  (checkpoint already exists — skipping training)")
                else:
                    result = subprocess.run(train_cmd, check=True)
                    if result.returncode != 0:
                        print(f"  [ERROR] Training failed for {label}")
                        continue

            # ---- EVAL ----
            eval_dir = run_dir / "eval"
            eval_cmd = [
                sys.executable, eval_script,
                "--checkpoint", str(run_dir / "checkpoints" / "latest.pt"),
                "--dataset-dir", args.dataset_dir,
                "--output-dir", str(eval_dir),
                "--split", "test",
                "--save-visualizations", "2",
                "--device", args.device,
            ]
            print("  EVAL:", " ".join(eval_cmd))

            if not args.dry_run:
                metrics_path = eval_dir / "metrics.json"
                if not metrics_path.exists():
                    subprocess.run(eval_cmd, check=True)

                with metrics_path.open("r", encoding="utf-8") as fh:
                    metrics = json.load(fh)

                group_summary.append({
                    "label": label,
                    "run_dir": str(run_dir),
                    "psnr": metrics["psnr"]["mean"],
                    "ssim": metrics["ssim"]["mean"],
                    "mse":  metrics["mse"]["mean"],
                    "psnr_std": metrics["psnr"]["std"],
                    "ssim_std": metrics["ssim"]["std"],
                    "config": {k: v for k, v in full_cfg.items()
                               if k in ("position_frequencies", "num_samples",
                                        "hidden_dim", "num_layers",
                                        "iterations")},
                })
                print(f"  → PSNR={metrics['psnr']['mean']:.2f}  SSIM={metrics['ssim']['mean']:.4f}")

        summary[group_name] = group_summary

    # Write consolidated summary
    if not args.dry_run:
        summary_path = output_root / "ablation_summary.json"
        with summary_path.open("w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        print(f"\nSummary written to {summary_path}")


if __name__ == "__main__":
    main()
