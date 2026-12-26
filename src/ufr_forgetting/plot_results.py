"""Render sweep CSVs without rerunning training."""

import argparse
import csv
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .regularizers import METHODS


COLORS = dict(zip(METHODS, ("#596475", "#2b65a8", "#a75127", "#267852", "#6e48a1", "#bb3e75", "#166f7b",
                            "#3566a6", "#ac4e38", "#8660a9", "#14795e")))
LABELS = dict(zip(METHODS, ("AdamW, no decay", "Weight decay", "Nuclear norm", "UFO", "ANNA",
                            "ANNA + covariance", "Top-k SAE", "Separate embeddings", "Split MLP",
                            "L1 weight sparsity", "Fully factored")))


def read_rows(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def groups(rows):
    return [(method, reg, group) for method in METHODS for reg in ("False", "True")
            if (group := [r for r in rows if r["method"] == method and r["phase2_reg"] == reg])]


def average(group, key, scale=1):
    return mean(float(row[key]) for row in group) * scale


def label(method, reg):
    return f"{LABELS[method]}{' + Phase 2 reg' if reg == 'True' else ''}"


def save(fig, directory, name):
    fig.savefig(directory / name, dpi=170, facecolor="white")
    plt.close(fig)


def retention_plot(directory, rows, subtitle):
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    for method, reg, group in groups(rows):
        x, y = "phase2_acc_z1_shifted", "phase2_acc_z2"
        ax.scatter([100 * float(r[x]) for r in group], [100 * float(r[y]) for r in group],
                   color=COLORS[method], s=14, alpha=0.25)
        ax.scatter(average(group, x, 100), average(group, y, 100), color=COLORS[method],
                   s=65, marker="D" if reg == "True" else "o", label=label(method, reg))
    ax.set(xlabel="Final shifted rule accuracy (%)", ylabel="Final frozen-head accuracy (%)")
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False, fontsize=9)
    fig.suptitle(f"Retention versus plasticity | {subtitle}")
    save(fig, directory, "retention_vs_plasticity.png")


def curve_plot(directory, curves, subtitle, warmup=0):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), layout="constrained", sharey=True)
    for method, reg, group in groups(curves):
        steps = sorted({int(row["step"]) for row in group})
        points = [[row for row in group if int(row["step"]) == step] for step in steps]
        for ax, key in zip(axes, ("acc_z1", "acc_z2")):
            values = [average(point, key, 100) for point in points]
            spreads = [stdev(float(r[key]) for r in point) * 100 if len(point) > 1 else 0
                       for point in points]
            ax.fill_between(steps, [max(0, y - s) for y, s in zip(values, spreads)],
                            [min(100, y + s) for y, s in zip(values, spreads)],
                            color=COLORS[method], alpha=0.075, linewidth=0)
            ax.plot(steps, values, color=COLORS[method], linestyle="--" if reg == "True" else "-",
                    label=label(method, reg))
    for ax, title in zip(axes, ("Shifted rule", "Frozen head, unchanged rule")):
        ax.set(title=title, xlabel="Phase 2 step")
        if warmup:
            ax.axvspan(0, warmup, color="#8091a4", alpha=0.12, zorder=0)
            ax.axvline(warmup, color="#8091a4", linewidth=0.8, linestyle=":")
    axes[0].set_ylabel("Test accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=8, frameon=False)
    if warmup:
        subtitle += f" | shaded region: head-only steps 0–{warmup}"
    fig.suptitle(f"Learning and forgetting | {subtitle}")
    save(fig, directory, "forgetting_curves.png")


def mechanistic_plot(directory, rows, subtitle):
    series = groups(rows)
    metrics = (
        ("gradient_cosine", "Trunk gradient cosine", 1),
        ("rank_residual", "EQ residual RankMe", 1),
        ("rank_mlp0", "Layer 0 MLP RankMe", 1),
        ("rank_mlp1", "Layer 1 MLP RankMe", 1),
        ("single_factor", "Single-factor units (%)", 100),
        ("polysemantic", "Dual-factor units (%)", 100),
    )
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained", sharey=True)
    axes[0, 0].set_yticks(range(len(series)), [label(method, reg) for method, reg, _ in series])
    axes[0, 0].set_ylim(len(series) - 0.5, -0.5)
    for ax, (key, title, scale) in zip(axes.flat, metrics):
        for index, (method, reg, group) in enumerate(series):
            for phase, offset, marker in (("phase1", 0.17, "o"), ("phase2", -0.17, "D")):
                column = f"{phase}_{key}"
                values = [float(r[column]) * scale for r in group]
                spread = stdev(values) if len(values) > 1 else 0
                ax.errorbar(mean(values), index + offset, xerr=spread,
                            color=COLORS[method], marker=marker, capsize=2,
                            markerfacecolor="white" if phase == "phase1" else COLORS[method])
        ax.set_title(title)
        if key == "gradient_cosine":
            ax.axvline(0, color="#abb2bd", linewidth=1)
        if scale == 100:
            upper = max(5, ax.get_xlim()[1])
            ax.set_xlim(-0.025 * upper, upper)
            ax.set_xticks([tick for tick in ax.get_xticks() if 0 <= tick <= upper])
    fig.suptitle(f"Representation diagnostics | {subtitle}\n"
                 "Open circle = Phase 1, filled diamond = Phase 2, bars = sample SD")
    save(fig, directory, "mechanistic_summary.png")


def plot_all(directory):
    rows, curves = (read_rows(directory / name) for name in ("summary.csv", "curves.csv"))
    seeds = len({row["seed"] for row in rows})
    subtitle = f"{rows[0]['target'].upper()} target, {seeds} seed{'s' if seeds != 1 else ''}"
    if max(int(row["phase2_steps"]) for row in rows) < 1000:
        subtitle += ", smoke run"
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.18, "axes.axisbelow": True})
    warmup = int(rows[0].get("head1_warmup", 0))
    curve_plot(directory, curves, subtitle, warmup)
    if not warmup:
        retention_plot(directory, rows, subtitle)
        mechanistic_plot(directory, rows, subtitle)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    plot_all(parser.parse_args().directory)
