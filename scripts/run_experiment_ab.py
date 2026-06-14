from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Config:
    name: str
    num_samples: int
    hidden_dim: int
    num_layers: int
    position_frequencies: int = 8
    direction_frequencies: int = 4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Experiment A (multi-seed robustness) and B (quality-efficiency tradeoff).")
    parser.add_argument("--dataset-dir", default="data/tiny_nerf")
    parser.add_argument("--output-root", default="outputs/exp_ab")
    parser.add_argument("--device", default="cuda")

    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--validate-every", type=int, default=2000)

    parser.add_argument("--a-seeds", nargs="+", type=int, default=[0, 1, 42])
    parser.add_argument("--b-seed", type=int, default=42)

    parser.add_argument("--benchmark-steps", type=int, default=220)
    parser.add_argument("--benchmark-warmup", type=int, default=20)

    parser.add_argument("--skip-a", action="store_true")
    parser.add_argument("--skip-b", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def run_cmd(cmd: list[str], dry_run: bool) -> None:
    print(" ".join(cmd))
    if dry_run:
        return
    env = dict(os.environ)
    env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    subprocess.run(cmd, check=True, env=env)


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    if len(values) == 1:
        return float(values[0]), 0.0
    return float(statistics.fmean(values)), float(statistics.pstdev(values))


def train_and_eval(
    cfg: Config,
    seed: int,
    args: argparse.Namespace,
    run_dir: Path,
) -> tuple[dict, dict]:
    train_script = PROJECT_ROOT / "scripts" / "train_nerf.py"
    eval_script = PROJECT_ROOT / "scripts" / "evaluate_nerf.py"

    checkpoint_path = run_dir / "checkpoints" / "latest.pt"
    train_metrics_path = run_dir / "metrics.json"

    train_cmd = [
        sys.executable,
        str(train_script),
        "--dataset-dir", args.dataset_dir,
        "--output-dir", str(run_dir),
        "--device", args.device,
        "--iterations", str(args.iterations),
        "--batch-size", str(args.batch_size),
        "--learning-rate", str(args.learning_rate),
        "--num-samples", str(cfg.num_samples),
        "--hidden-dim", str(cfg.hidden_dim),
        "--num-layers", str(cfg.num_layers),
        "--position-frequencies", str(cfg.position_frequencies),
        "--direction-frequencies", str(cfg.direction_frequencies),
        "--near", "2.0",
        "--far", "6.0",
        "--validate-every", str(args.validate_every),
        "--seed", str(seed),
    ]

    if not checkpoint_path.exists() or not train_metrics_path.exists():
        run_cmd(train_cmd, args.dry_run)

    eval_dir = run_dir / "eval"
    eval_metrics_path = eval_dir / "metrics.json"
    eval_cmd = [
        sys.executable,
        str(eval_script),
        "--checkpoint", str(checkpoint_path),
        "--dataset-dir", args.dataset_dir,
        "--output-dir", str(eval_dir),
        "--split", "test",
        "--save-visualizations", "2",
        "--device", args.device,
    ]

    if not eval_metrics_path.exists():
        run_cmd(eval_cmd, args.dry_run)

    if args.dry_run:
        return {}, {}

    train_metrics = load_json(train_metrics_path)
    eval_metrics = load_json(eval_metrics_path)
    return train_metrics, eval_metrics


def benchmark_config(
    cfg: Config,
    args: argparse.Namespace,
    out_path: Path,
) -> dict:
    bench_script = PROJECT_ROOT / "scripts" / "benchmark_efficiency.py"

    cmd = [
        sys.executable,
        str(bench_script),
        "--dataset-dir", args.dataset_dir,
        "--output", str(out_path),
        "--device", args.device,
        "--steps", str(args.benchmark_steps),
        "--warmup", str(args.benchmark_warmup),
        "--batch-size", str(args.batch_size),
        "--learning-rate", str(args.learning_rate),
        "--num-samples", str(cfg.num_samples),
        "--hidden-dim", str(cfg.hidden_dim),
        "--num-layers", str(cfg.num_layers),
        "--position-frequencies", str(cfg.position_frequencies),
        "--direction-frequencies", str(cfg.direction_frequencies),
        "--seed", str(args.b_seed),
    ]

    if not out_path.exists():
        run_cmd(cmd, args.dry_run)

    if args.dry_run:
        return {}
    return load_json(out_path)


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()

    output_root = Path(args.output_root)
    runs_root = output_root / "runs"
    tables_root = output_root / "tables"
    benches_root = output_root / "benchmarks"
    summary_root = output_root / "summary"

    a_baseline = Config(name="baseline_128x6_N64", num_samples=64, hidden_dim=128, num_layers=6)
    a_best = Config(name="best_192x8_N64", num_samples=64, hidden_dim=192, num_layers=8)

    b_num_samples = [
        Config(name="N16_128x6", num_samples=16, hidden_dim=128, num_layers=6),
        Config(name="N32_128x6", num_samples=32, hidden_dim=128, num_layers=6),
        Config(name="N64_128x6", num_samples=64, hidden_dim=128, num_layers=6),
        Config(name="N128_128x6", num_samples=128, hidden_dim=128, num_layers=6),
    ]
    b_network = [
        Config(name="N64_64x4", num_samples=64, hidden_dim=64, num_layers=4),
        Config(name="N64_128x6", num_samples=64, hidden_dim=128, num_layers=6),
        Config(name="N64_192x8", num_samples=64, hidden_dim=192, num_layers=8),
    ]

    a_rows: list[dict] = []
    b_rows: list[dict] = []

    if not args.skip_a:
        for cfg in [a_baseline, a_best]:
            for seed in args.a_seeds:
                run_dir = runs_root / "A" / cfg.name / f"seed_{seed}"
                train_metrics, eval_metrics = train_and_eval(cfg, seed, args, run_dir)
                if args.dry_run:
                    continue

                eff = train_metrics.get("efficiency", {})
                a_rows.append(
                    {
                        "config": cfg.name,
                        "seed": seed,
                        "psnr_mean": eval_metrics["psnr"]["mean"],
                        "ssim_mean": eval_metrics["ssim"]["mean"],
                        "mse_mean": eval_metrics["mse"]["mean"],
                        "train_elapsed_seconds": eff.get("elapsed_seconds"),
                        "train_iterations_per_second": eff.get("iterations_per_second"),
                        "train_peak_gpu_memory_mb": eff.get("peak_gpu_memory_mb"),
                        "run_dir": str(run_dir),
                    }
                )

    if not args.skip_b:
        b_plan: list[tuple[str, Config]] = []
        b_plan.extend(("num_samples", cfg) for cfg in b_num_samples)
        b_plan.extend(("network_size", cfg) for cfg in b_network)

        for group_name, cfg in b_plan:
            run_dir = runs_root / "B" / cfg.name / f"seed_{args.b_seed}"
            train_metrics, eval_metrics = train_and_eval(cfg, args.b_seed, args, run_dir)
            if args.dry_run:
                continue

            bench_path = benches_root / f"{cfg.name}.json"
            bench = benchmark_config(cfg, args, bench_path)

            b_rows.append(
                {
                    "config": cfg.name,
                    "group": group_name,
                    "seed": args.b_seed,
                    "psnr_mean": eval_metrics["psnr"]["mean"],
                    "ssim_mean": eval_metrics["ssim"]["mean"],
                    "mse_mean": eval_metrics["mse"]["mean"],
                    "bench_iterations_per_second": bench.get("iterations_per_second"),
                    "bench_seconds_per_iteration": bench.get("seconds_per_iteration"),
                    "bench_peak_gpu_memory_mb": bench.get("peak_gpu_memory_mb"),
                    "run_dir": str(run_dir),
                }
            )

    if args.dry_run:
        return

    if a_rows:
        write_csv(
            tables_root / "experiment_A_raw.csv",
            a_rows,
            [
                "config",
                "seed",
                "psnr_mean",
                "ssim_mean",
                "mse_mean",
                "train_elapsed_seconds",
                "train_iterations_per_second",
                "train_peak_gpu_memory_mb",
                "run_dir",
            ],
        )

        a_summary: list[dict] = []
        for cfg_name in sorted({row["config"] for row in a_rows}):
            subset = [row for row in a_rows if row["config"] == cfg_name]
            psnr_mean, psnr_std = mean_std([float(r["psnr_mean"]) for r in subset])
            ssim_mean, ssim_std = mean_std([float(r["ssim_mean"]) for r in subset])
            mse_mean, mse_std = mean_std([float(r["mse_mean"]) for r in subset])
            speed_mean, speed_std = mean_std([float(r["train_iterations_per_second"]) for r in subset])
            mem_values = [r["train_peak_gpu_memory_mb"] for r in subset if r["train_peak_gpu_memory_mb"] is not None]
            mem_mean, mem_std = mean_std([float(v) for v in mem_values]) if mem_values else (float("nan"), float("nan"))

            a_summary.append(
                {
                    "config": cfg_name,
                    "num_seeds": len(subset),
                    "psnr_mean": psnr_mean,
                    "psnr_std": psnr_std,
                    "ssim_mean": ssim_mean,
                    "ssim_std": ssim_std,
                    "mse_mean": mse_mean,
                    "mse_std": mse_std,
                    "train_it_per_sec_mean": speed_mean,
                    "train_it_per_sec_std": speed_std,
                    "peak_gpu_mem_mb_mean": mem_mean,
                    "peak_gpu_mem_mb_std": mem_std,
                }
            )

        write_csv(
            tables_root / "experiment_A_summary.csv",
            a_summary,
            [
                "config",
                "num_seeds",
                "psnr_mean",
                "psnr_std",
                "ssim_mean",
                "ssim_std",
                "mse_mean",
                "mse_std",
                "train_it_per_sec_mean",
                "train_it_per_sec_std",
                "peak_gpu_mem_mb_mean",
                "peak_gpu_mem_mb_std",
            ],
        )

    if b_rows:
        write_csv(
            tables_root / "experiment_B_raw.csv",
            b_rows,
            [
                "config",
                "group",
                "seed",
                "psnr_mean",
                "ssim_mean",
                "mse_mean",
                "bench_iterations_per_second",
                "bench_seconds_per_iteration",
                "bench_peak_gpu_memory_mb",
                "run_dir",
            ],
        )

    summary = {
        "dataset_dir": args.dataset_dir,
        "device": args.device,
        "iterations": args.iterations,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "a_seeds": args.a_seeds,
        "b_seed": args.b_seed,
        "experiment_A_rows": len(a_rows),
        "experiment_B_rows": len(b_rows),
        "tables_dir": str(tables_root),
        "runs_dir": str(runs_root),
        "benchmarks_dir": str(benches_root),
    }
    summary_root.mkdir(parents=True, exist_ok=True)
    with (summary_root / "experiment_ab_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
