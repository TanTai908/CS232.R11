"""
Generate charts from results/results.csv.

Usage:
    python -m experiments.analyze --results results/results.csv --out charts
"""
import argparse, csv
from pathlib import Path
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_metric(rows, metric, ylabel, out_path, higher_is_better=True):
    series = defaultdict(list)
    for r in rows:
        if r["status"] != "ok":
            continue
        key = (r["method"], r["size_label"])
        series[key].append(float(r[metric]))
    if not series:
        return

    labels = sorted({k[1] for k in series},
                    key=lambda s: {"small": 0, "medium": 1, "large": 2}.get(s, 3))
    methods = sorted({k[0] for k in series})

    width = 0.35
    x = range(len(labels))
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, m in enumerate(methods):
        means = []
        for lab in labels:
            vals = series.get((m, lab), [])
            means.append(sum(vals) / len(vals) if vals else 0)
        offsets = [xi + (i - (len(methods) - 1) / 2) * width for xi in x]
        ax.bar(offsets, means, width, label=m)

    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.set_title(f"{ylabel}: standard vs adaptive LSB")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Wrote {out_path}")


def plot_chi_square(rows, out_path):
    series = defaultdict(list)
    for r in rows:
        if r["status"] != "ok":
            continue
        series[("cover", r["size_label"])].append(float(r["chi_square_cover"]))
        series[(r["method"], r["size_label"])].append(float(r["chi_square_stego"]))
    if not series:
        return

    labels = sorted({k[1] for k in series},
                    key=lambda s: {"small": 0, "medium": 1, "large": 2}.get(s, 3))
    groups = sorted({k[0] for k in series})

    fig, ax = plt.subplots(figsize=(9, 5))
    for g in groups:
        means = []
        for lab in labels:
            vals = series.get((g, lab), [])
            means.append(sum(vals) / len(vals) if vals else 0)
        ax.plot(labels, means, marker="o", label=g)
    ax.set_ylabel("Chi-square LSB score (lower = less detectable)")
    ax.set_title("Detectability: cover vs standard vs adaptive stego")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Wrote {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/results.csv")
    ap.add_argument("--out", default="charts")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = load_rows(args.results)

    plot_metric(rows, "psnr", "PSNR (dB)", out / "psnr.png")
    plot_metric(rows, "ssim", "SSIM", out / "ssim.png")
    plot_chi_square(rows, out / "chi_square.png")

    # runtime chart
    fig, ax = plt.subplots(figsize=(8, 5))
    for method in sorted({r["method"] for r in rows if r["status"] == "ok"}):
        times = [float(r["embed_seconds"]) + float(r["extract_seconds"])
                 for r in rows if r["status"] == "ok" and r["method"] == method]
        if times:
            ax.bar(method, sum(times) / len(times))
    ax.set_ylabel("Mean embed+extract time (s)")
    ax.set_title("Runtime comparison")
    fig.tight_layout()
    fig.savefig(out / "runtime.png", dpi=150)
    plt.close(fig)
    print(f"Wrote {out / 'runtime.png'}")


if __name__ == "__main__":
    main()