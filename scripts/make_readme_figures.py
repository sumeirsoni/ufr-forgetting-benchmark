"""Build the README figures directly from the archived experiment CSVs."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
ASSETS = ROOT / "assets"
MODULUS = 29
CHANCE = 100 / MODULUS
METHODS = (
    "weight_decay", "nuclear_norm", "ufo", "anna", "anna_cov", "sae_topk",
    "sep_embed", "split_mlp", "l1_sparse", "full_factored",
)
LABELS = dict(zip(METHODS, (
    "Weight decay", "Nuclear norm", "UFO", "ANNA", "ANNA + covariance",
    "Top-k SAE", "Separate embeddings", "Split MLP", "L1 sparsity", "Fully factored",
)))
SLATE, BLUE, GREEN, ORANGE, PURPLE, BROWN, SKY, GRAY = (
    "#41566a", "#35688e", "#18735f", "#a36a18", "#905484", "#9a5039", "#5599ad", "#70747a",
)
FOREGROUND, MUTED, GRID = "#202e3c", "#536372", "#dfe6eb"
PERCENT = FuncFormatter(lambda value, _: f"{value:g}%")


def read_clean(name):
    data = pd.concat([
        pd.read_csv(RESULTS / group / name)
        for group in ("p29_warmup_sae", "p29_structural")
    ], ignore_index=True)
    data = data[~data["phase2_reg"]]
    if name == "summary.csv":
        return data[data["target"].eq("mlp") & data["p"].eq(MODULUS)]
    return data


def save(fig, name):
    fig.savefig(ASSETS / name, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.19)
    plt.close(fig)


def panel_title(ax, letter, title):
    ax.set_title(f"{letter}   {title}", loc="left", pad=20, fontweight="bold", fontsize=12)


def hero_comparison(rows):
    group = rows.groupby("method")
    averages = group[["phase2_acc_z2", "phase2_probe_acc_z2", "phase1_grok_step"]].mean().loc[list(METHODS)]
    counts = group["phase1_grok_step"].agg(["count", "size"]).loc[list(METHODS)]
    fig, (retention, grokking) = plt.subplots(
        1, 2, figsize=(11.5, 5.2), sharey=True, layout="constrained", width_ratios=(1.12, 1),
    )
    y = np.arange(len(METHODS))
    for ax in (retention, grokking):
        ax.axhspan(y[-1] - 0.42, y[-1] + 0.42, color="#e7f2ed", zorder=0)
        ax.grid(axis="x", zorder=0)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    retention.set_yticks(y, [LABELS[method] for method in METHODS])
    retention.set_ylim(len(y) - 0.55, -0.55)
    retention.get_yticklabels()[-1].set(color=GREEN, fontweight="bold")
    retention.set_xscale("symlog", linthresh=15)
    retention.set_xticks([0, CHANCE, 10, 25, 50, 100],
                         ["0%", f"{CHANCE:.2f}%", "10%", "25%", "50%", "100%"])
    retention.set_xlim(0, 110)
    retention.axvline(CHANCE, color=MUTED, lw=1, ls="--", zorder=1)
    retention.scatter(100 * averages["phase2_acc_z2"], y - 0.13, color=BLUE,
                      s=43, label="Frozen head", zorder=3)
    retention.scatter(100 * averages["phase2_probe_acc_z2"], y + 0.13, color=ORANGE,
                      marker="D", s=40, label="Linear probe", zorder=3)
    retention.set_xlabel("Final Factor 2 accuracy\nLinear to 15%, logarithmic above")
    retention.legend(loc="upper right", frameon=False)
    panel_title(retention, "A", "Retention after the shift")

    steps = averages["phase1_grok_step"].to_numpy()
    colors = [GREEN if method == "full_factored" else BLUE if method == "weight_decay"
              else "#a7b8c4" for method in METHODS]
    grokking.barh(y, steps, color=colors, height=0.47, zorder=2)
    for i, (step, count) in enumerate(zip(steps, counts.itertuples(index=False))):
        label = f"{step:,.0f}  ({count.count}/{count.size})" if np.isfinite(step) else f"0/{count.size} passed"
        grokking.annotate(label, (step if np.isfinite(step) else 0, i), xytext=(5, 0),
                          textcoords="offset points", va="center", fontsize=9,
                          fontweight="bold" if METHODS[i] in ("weight_decay", "full_factored") else "normal")
    grokking.set_xlim(0, max(steps) * 1.34)
    grokking.set_xlabel("Mean first qualifying step\nSeeds reaching the gate in parentheses")
    panel_title(grokking, "B", "Phase 1 grokking")
    save(fig, "hero_comparison.png")


def forgetting_curves(rows, warmup):
    styles = (
        ("full_factored", GREEN, "-"), ("weight_decay", BLUE, "-"),
        ("nuclear_norm", ORANGE, "-"), ("ufo", SKY, "--"), ("anna", PURPLE, "-."),
        ("sae_topk", BROWN, "--"), ("split_mlp", SLATE, (0, (5, 2))),
        ("l1_sparse", GRAY, (0, (1, 2))),
    )
    fig, ax = plt.subplots(figsize=(10.3, 4.7), layout="constrained")
    ax.axvspan(0, warmup, color="#eef2f6", zorder=0)
    ax.axvline(warmup, color=MUTED, lw=1, ls="--", zorder=1)
    ax.axhline(CHANCE, color="#a0a9b2", lw=0.8, ls=":", zorder=1)
    for method, color, style in styles:
        curve = rows[rows["method"].eq(method)].groupby("step")["acc_z2"].agg(["mean", "std", "count"])
        if not (curve["count"] == 3).all():
            raise ValueError(f"Expected three seeds per evaluation for {method}")
        avg = 100 * curve["mean"].to_numpy()
        std = 100 * curve["std"].to_numpy()
        time = curve.index.to_numpy()
        ax.fill_between(time, np.clip(avg - std, 0, 100), np.clip(avg + std, 0, 100),
                        color=color, alpha=0.08, linewidth=0)
        ax.plot(time, avg, color=color, ls=style, lw=2.5 if method == "full_factored" else 1.6,
                label=LABELS[method], zorder=4 if method == "full_factored" else 3)
    ax.set(xlim=(0, 1000), ylim=(0, 106), xlabel="Phase 2 step",
           ylabel="Frozen-head Factor 2 accuracy")
    ax.yaxis.set_major_formatter(PERCENT)
    ax.grid(axis="y")
    ax.text(warmup + 9, 88, "Trunk unfreezes", color=MUTED, fontsize=9, va="top")
    fig.legend(loc="outside lower center", ncol=4, frameon=False)
    ax.set_title("Factor 2 after the rule shift", loc="left", fontweight="bold", pad=13)
    save(fig, "forgetting_curves.png")


def rank_collapse():
    rows = pd.read_csv(RESULTS / "p53_initial" / "summary.csv")
    rows = rows[rows["target"].eq("mlp") & rows["p"].eq(53)]
    series = (
        ("sgd_baseline", False, SLATE, "o", "AdamW baseline, no decay"),
        ("weight_decay", False, BLUE, "s", "Weight decay"),
        ("anna", False, ORANGE, "o", "ANNA, Phase 2 regularizer off"),
        ("anna", True, PURPLE, "D", "ANNA, Phase 2 regularizer on"),
    )
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    for method, active, color, marker, label in series:
        group = rows[rows["method"].eq(method) & rows["phase2_reg"].eq(active)]
        x = group["phase1_rank_mlp0"]
        y = 100 * group["phase2_acc_z1_shifted"]
        ax.scatter(x, y, color=color, marker=marker, alpha=0.38, s=30, zorder=2)
        ax.scatter(x.mean(), y.mean(), color=color, marker=marker, s=105, zorder=3, label=label)
        if method == "sgd_baseline" or (method == "anna" and not active):
            offset = (-8, 9) if method == "sgd_baseline" else (9, -2)
            ax.annotate(f"RankMe {x.mean():.1f}", (x.mean(), y.mean()), xytext=offset,
                        textcoords="offset points", color=color, va="bottom",
                        ha="right" if offset[0] < 0 else "left", fontsize=9)
    ax.set(xscale="log", xlim=(1.8, 650), ylim=(24, 104),
           xlabel="Phase 1 Layer 0 RankMe (log scale)",
           ylabel="Final shifted-rule accuracy")
    ax.set_xticks([2, 5, 10, 25, 50, 100, 200, 400], ["2", "5", "10", "25", "50", "100", "200", "400"])
    ax.yaxis.set_major_formatter(PERCENT)
    ax.grid(axis="y")
    ax.legend(loc="lower right", frameon=False)
    ax.set_title("Layer 0 rank collapse at p = 53", loc="left", fontweight="bold", pad=13)
    save(fig, "p53_rank_collapse.png")


def main():
    ASSETS.mkdir(exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "text.color": FOREGROUND,
        "axes.labelcolor": FOREGROUND, "axes.edgecolor": "#a2afbc",
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": GRID, "grid.linewidth": 0.7,
    })
    summary = read_clean("summary.csv")
    hero_comparison(summary)
    warmup, = summary["head1_warmup"].unique()
    forgetting_curves(read_clean("curves.csv"), int(warmup))
    rank_collapse()


if __name__ == "__main__":
    main()
