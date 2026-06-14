"""Plot ablation study results from ablation_summary.json.

Outputs
-------
- ablation_A1_pos_freq.png      : PSNR / SSIM bar charts for position encoding group
- ablation_A2_num_samples.png   : bar charts for ray sampling group
- ablation_A3_network_size.png  : bar charts for network capacity group
- ablation_overview.png         : single 3-column overview (PSNR + SSIM side-by-side)
- ablation_loss_curves_*.png    : loss curve overlay per group (if training curves exist)
- ablation_render_grid_*.png    : render summary grid for best/worst runs per group
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from PIL import Image


# ── colour palette ──────────────────────────────────────────────────────────
PALETTE = ["#4878CF", "#6ACC65", "#D65F5F", "#B47CC7"]
BASELINE_COLOR = "#E8883A"
GRID_BG = "#F5F5F5"

PSNR_LABEL = "PSNR (dB) ↑"
SSIM_LABEL = "SSIM ↑"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Visualise ablation study results.")
    p.add_argument("--summary", default="outputs/ablation/ablation_summary.json")
    p.add_argument("--output-dir", default="outputs/ablation/figures")
    p.add_argument("--dpi", type=int, default=180)
    return p.parse_args()


# ── helpers ──────────────────────────────────────────────────────────────────

def _bar_group(ax: plt.Axes, labels: list[str], values: list[float],
               errors: list[float], ylabel: str, title: str,
               baseline_label: str = "") -> None:
    x = np.arange(len(labels))
    colors = []
    for lbl in labels:
        if "baseline" in lbl.lower():
            colors.append(BASELINE_COLOR)
        else:
            colors.append(PALETTE[len(colors) % len(PALETTE)])

    bars = ax.bar(x, values, yerr=errors, capsize=4, width=0.55,
                  color=colors, edgecolor="white", linewidth=0.8, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(title, fontsize=11, pad=6)
    ax.grid(axis="y", alpha=0.35, zorder=0)
    ax.set_facecolor(GRID_BG)
    # value labels on top of each bar
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + max(errors) * 0.08,
                f"{val:.2f}", ha="center", va="bottom", fontsize=8.5)
    ylo = min(v - e for v, e in zip(values, errors))
    ax.set_ylim(max(0, ylo * 0.97), max(values) * 1.08)


def plot_group(group_name: str, runs: list[dict], output_dir: Path, dpi: int) -> None:
    labels = [r["label"] for r in runs]
    psnrs  = [r["psnr"]     for r in runs]
    ssims  = [r["ssim"]     for r in runs]
    psnr_e = [r.get("psnr_std", 0.0) for r in runs]
    ssim_e = [r.get("ssim_std", 0.0) for r in runs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.suptitle(_group_title(group_name), fontsize=13, y=1.02)

    _bar_group(ax1, labels, psnrs, psnr_e, PSNR_LABEL,
               "Peak Signal-to-Noise Ratio")
    _bar_group(ax2, labels, ssims, ssim_e, SSIM_LABEL,
               "Structural Similarity Index")

    plt.tight_layout()
    path = output_dir / f"ablation_{group_name}.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {path}")


def _group_title(group_name: str) -> str:
    titles = {
        "A1_pos_freq":    "Ablation A1 – Positional Encoding Frequencies ($L_{pos}$)",
        "A2_num_samples": "Ablation A2 – Number of Depth Samples per Ray ($N$)",
        "A3_network_size":"Ablation A3 – Network Capacity (hidden dim × layers)",
    }
    return titles.get(group_name, group_name)


def plot_overview(summary: dict[str, list[dict]], output_dir: Path, dpi: int) -> None:
    groups = [g for g in ["A1_pos_freq", "A2_num_samples", "A3_network_size"] if g in summary]
    if not groups:
        return

    fig = plt.figure(figsize=(14, 4.5 * len(groups)))
    gs = gridspec.GridSpec(len(groups), 2, figure=fig,
                           hspace=0.55, wspace=0.35)

    for row, group_name in enumerate(groups):
        runs   = summary[group_name]
        labels = [r["label"]          for r in runs]
        psnrs  = [r["psnr"]           for r in runs]
        ssims  = [r["ssim"]           for r in runs]
        psnr_e = [r.get("psnr_std", 0.0) for r in runs]
        ssim_e = [r.get("ssim_std", 0.0) for r in runs]

        ax_l = fig.add_subplot(gs[row, 0])
        ax_r = fig.add_subplot(gs[row, 1])
        ax_l.set_title(f"{_group_title(group_name)}\n{PSNR_LABEL}", fontsize=10)
        ax_r.set_title(f"{_group_title(group_name)}\n{SSIM_LABEL}", fontsize=10)
        _bar_group(ax_l, labels, psnrs, psnr_e, "PSNR (dB)", "")
        _bar_group(ax_r, labels, ssims, ssim_e, "SSIM",      "")

    fig.suptitle("Ablation Study Overview – Tiny NeRF Dataset", fontsize=14, y=1.01)
    path = output_dir / "ablation_overview.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {path}")


def plot_loss_curves(group_name: str, runs: list[dict],
                     output_dir: Path, dpi: int) -> None:
    fig, ax = plt.subplots(figsize=(9, 4))
    plotted = 0
    for idx, run in enumerate(runs):
        ckpt_dir = Path(run["run_dir"]) / "checkpoints" / "latest.pt"
        if not ckpt_dir.exists():
            continue
        try:
            import torch
            ckpt = torch.load(str(ckpt_dir), map_location="cpu", weights_only=False)
            losses = ckpt.get("losses", [])
        except Exception:
            continue
        if not losses:
            continue
        color = BASELINE_COLOR if "baseline" in run["label"].lower() else PALETTE[idx % len(PALETTE)]
        ax.plot(losses, label=run["label"], color=color, linewidth=1.3, alpha=0.85)
        plotted += 1

    if plotted == 0:
        plt.close(fig)
        return

    ax.set_xlabel("Iteration", fontsize=10)
    ax.set_ylabel("MSE Loss", fontsize=10)
    ax.set_title(f"Training Loss Curves – {_group_title(group_name)}", fontsize=11)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.3)
    ax.set_facecolor(GRID_BG)
    plt.tight_layout()
    path = output_dir / f"ablation_loss_{group_name}.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {path}")


def plot_render_grid(group_name: str, runs: list[dict],
                     output_dir: Path, dpi: int) -> None:
    """Show render summaries for the lowest-PSNR and highest-PSNR run."""
    sorted_runs = sorted(runs, key=lambda r: r["psnr"])
    selected = []
    seen_dirs: set[str] = set()
    for r in [sorted_runs[0], sorted_runs[-1]]:
        if r["run_dir"] not in seen_dirs:
            selected.append(r)
            seen_dirs.add(r["run_dir"])

    panels: list[tuple[str, np.ndarray]] = []
    for run in selected:
        fig_dir = Path(run["run_dir"]) / "eval" / "figures"
        candidates = sorted(fig_dir.glob("render_summary_*.png")) if fig_dir.exists() else []
        for c in candidates[:1]:
            try:
                img = np.asarray(Image.open(c).convert("RGB")).astype(np.float32) / 255.0
                title = f"{run['label']}\nPSNR={run['psnr']:.2f} dB  SSIM={run['ssim']:.4f}"
                panels.append((title, img))
            except Exception:
                pass

    if not panels:
        return

    fig, axes = plt.subplots(1, len(panels), figsize=(8 * len(panels), 4.5))
    if len(panels) == 1:
        axes = [axes]

    for ax, (title, img) in zip(axes, panels):
        ax.imshow(img)
        ax.set_title(title, fontsize=9, pad=6)
        ax.axis("off")

    fig.suptitle(f"Render Comparison – {_group_title(group_name)}", fontsize=11)
    plt.tight_layout()
    path = output_dir / f"ablation_renders_{group_name}.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {path}")


def plot_psnr_vs_config(summary: dict[str, list[dict]], output_dir: Path, dpi: int) -> None:
    """For groups with numeric x-axis, plot PSNR as a line chart."""
    numeric_axes = {
        "A1_pos_freq":    ("position_frequencies", "Position Encoding Frequencies $L_{pos}$"),
        "A2_num_samples": ("num_samples",           "Depth Samples per Ray $N$"),
    }
    for group_name, (config_key, xlabel) in numeric_axes.items():
        if group_name not in summary:
            continue
        runs = summary[group_name]
        xs = [r["config"].get(config_key, 0) for r in runs]
        psnrs = [r["psnr"] for r in runs]
        ssims = [r["ssim"] for r in runs]
        psnr_e = [r.get("psnr_std", 0.0) for r in runs]
        ssim_e = [r.get("ssim_std", 0.0) for r in runs]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
        ax1.errorbar(xs, psnrs, yerr=psnr_e, marker="o", linewidth=1.8,
                     markersize=7, color=PALETTE[0], capsize=4)
        ax1.set_xlabel(xlabel, fontsize=10)
        ax1.set_ylabel(PSNR_LABEL, fontsize=10)
        ax1.set_title("PSNR vs " + xlabel.split(" ")[0], fontsize=11)
        ax1.grid(alpha=0.3); ax1.set_facecolor(GRID_BG)
        ax1.set_xticks(xs)

        ax2.errorbar(xs, ssims, yerr=ssim_e, marker="s", linewidth=1.8,
                     markersize=7, color=PALETTE[2], capsize=4)
        ax2.set_xlabel(xlabel, fontsize=10)
        ax2.set_ylabel(SSIM_LABEL, fontsize=10)
        ax2.set_title("SSIM vs " + xlabel.split(" ")[0], fontsize=11)
        ax2.grid(alpha=0.3); ax2.set_facecolor(GRID_BG)
        ax2.set_xticks(xs)

        fig.suptitle(_group_title(group_name), fontsize=12)
        plt.tight_layout()
        path = output_dir / f"ablation_curve_{group_name}.png"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        print(f"  → {path}")


def print_latex_table(summary: dict[str, list[dict]]) -> None:
    group_titles = {
        "A1_pos_freq":    "Pos. Enc. Freq. $L_{pos}$",
        "A2_num_samples": "Ray Samples $N$",
        "A3_network_size":"Network Size",
    }
    print("\n" + "=" * 72)
    print("LaTeX-ready table rows")
    print("=" * 72)
    for group_name, title in group_titles.items():
        if group_name not in summary:
            continue
        print(f"\n%% {title}")
        for run in summary[group_name]:
            lbl = run["label"].replace("_", "\\_").replace("(", "\\textit{(").replace(")", ")}")
            print(
                f"  {lbl} & {run['psnr']:.2f} $\\pm$ {run.get('psnr_std', 0.0):.2f}"
                f" & {run['ssim']:.4f} $\\pm$ {run.get('ssim_std', 0.0):.4f} \\\\"
            )


def main() -> None:
    args = parse_args()
    summary_path = Path(args.summary)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not summary_path.exists():
        print(f"[ERROR] summary not found: {summary_path}")
        return

    with summary_path.open("r", encoding="utf-8") as fh:
        summary: dict[str, list[dict]] = json.load(fh)

    print(f"\nPlotting from {summary_path} → {output_dir}")

    for group_name, runs in summary.items():
        if not runs:
            continue
        print(f"\n  Group: {group_name}  ({len(runs)} runs)")
        plot_group(group_name, runs, output_dir, args.dpi)
        plot_loss_curves(group_name, runs, output_dir, args.dpi)
        plot_render_grid(group_name, runs, output_dir, args.dpi)

    plot_overview(summary, output_dir, args.dpi)
    plot_psnr_vs_config(summary, output_dir, args.dpi)
    print_latex_table(summary)
    print(f"\nAll figures written to {output_dir}")


if __name__ == "__main__":
    main()
