"""Run the paired sweep and write per-seed tables and figures."""

import argparse
import csv
from pathlib import Path
from statistics import mean, stdev

from .plot_results import plot_all, read_rows
from .models import STRUCTURAL_METHODS
from .regularizers import DENSE_METHODS, METHODS
from .train import DEFAULT_SEEDS, add_options, configure, run_condition, smoke_checks, smoke_sae


REFERENCE_METHODS = ("weight_decay", "nuclear_norm", "ufo", "anna", "sae_topk")


def flatten(args, method, seed, phase1, active, phase2):
    pre, post = phase1["metrics"], phase2["metrics"]
    return {
        "target": args.target,
        "p": args.p,
        "method": method,
        "seed": seed,
        "phase2_reg": active,
        "phase1_steps": phase1["steps"],
        "phase1_grok_step": phase1["grok_step"],
        "phase2_steps": phase2["steps"],
        **({"head1_warmup": args.head1_warmup, "phase2_wd": args.phase2_wd}
           if args.head1_warmup else {}),
        "retention_drop": pre["acc_z2"] - post["acc_z2"],
        **{f"phase1_{key}": value for key, value in pre.items()},
        **{f"phase2_{key if key != 'acc_z1' else 'acc_z1_shifted'}": value
           for key, value in post.items()},
    }


def write_csv(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def markdown_summary(rows, smoke):
    if "phase2_probe_acc_z2" in rows[0]:
        return warmup_summary(rows, smoke)
    lines = [
        "# " + ("Smoke run" if smoke else f"{rows[0]['target'].upper()} sweep"),
        "",
        "| Method | Phase 2 reg | Grokking step (hits) | Phase 1 z1 | Phase 1 z2 | Plasticity | Retention | Trunk grad cosine | Residual RankMe |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def describe(key, group, fmt, scale=1):
        values = [row[key] * scale for row in group]
        spread = f" ± {format(stdev(values), fmt)}" if len(values) > 1 else ""
        return f"{format(mean(values), fmt)}{spread}"

    for method in METHODS:
        for active in (False, True):
            group = [row for row in rows if row["method"] == method and row["phase2_reg"] == active]
            if not group:
                continue
            hits = [row["phase1_grok_step"] for row in group if row["phase1_grok_step"] is not None]
            grok = f"{mean(hits):.0f}" if hits else "n/a"
            cells = [method, "on" if active else "off", f"{grok} ({len(hits)}/{len(group)})",
                     describe("phase1_acc_z1", group, ".1f", 100) + "%",
                     describe("phase1_acc_z2", group, ".1f", 100) + "%",
                     describe("phase2_acc_z1_shifted", group, ".1f", 100) + "%",
                     describe("phase2_acc_z2", group, ".1f", 100) + "%",
                     describe("phase2_gradient_cosine", group, ".3f"),
                     describe("phase2_rank_residual", group, ".1f")]
            lines.append("| " + " | ".join(cells) + " |")
    lines.extend(("", "Values are means ± sample SD across seeds. "
                  "Grokking step is the mean first step of qualifying streaks among hits. "
                  "The CSV includes both phases, both MLP ranks, selectivity fractions, and retention drop."))
    return "\n".join(lines) + "\n"


def warmup_summary(rows, smoke):
    title = "Smoke run" if smoke else f"Clean Phase 2 | p={rows[0]['p']}, {rows[0]['target'].upper()}"
    lines = [
        f"# {title}",
        "",
        "| Method | Phase 1 grokking step (hits) | Final plasticity | Frozen head2 | Linear probe z2 | Phase 1 residual RankMe | Phase 1 layer 1 MLP RankMe |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method in METHODS:
        group = [row for row in rows if row["method"] == method]
        if not group:
            continue
        hits = [row["phase1_grok_step"] for row in group if row["phase1_grok_step"] is not None]
        step = f"{mean(hits):.0f}" if hits else "n/a"
        accuracies = [f"{mean(row[key] for row in group):.1%}" for key in
                      ("phase2_acc_z1_shifted", "phase2_acc_z2", "phase2_probe_acc_z2")]
        ranks = [f"{mean(row[key] for row in group):.1f}" for key in
                 ("phase1_rank_residual", "phase1_rank_mlp1")]
        lines.append("| " + " | ".join([method, f"{step} ({len(hits)}/{len(group)})",
                                         *accuracies, *ranks]) + " |")
    lines.extend(("", "Accuracies and RankMe average all seeds. Grokking step averages the first step "
                  "of each qualifying three-evaluation streak. The probe uses the frozen post-layer-norm "
                  "readout features and trains for 300 steps on the Phase 1 training split."))
    return "\n".join(lines) + "\n"


def structural_summary(rows, reference):
    lines = [
        "# Structural factoring comparison | p=29, MLP",
        "",
        "| Method | Phase 1 grokking step (hits) | Final plasticity | Frozen head2 | Linear probe z2 | Phase 1 trunk gradient cosine |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method in REFERENCE_METHODS + STRUCTURAL_METHODS:
        group = [row for row in (*reference, *rows) if row["method"] == method]
        if not group:
            continue
        hits = [int(row["phase1_grok_step"]) for row in group if row["phase1_grok_step"]]
        step = f"{mean(hits):.0f}" if hits else "n/a"
        accuracies = [f"{mean(float(row[key]) for row in group):.1%}" for key in
                      ("phase2_acc_z1_shifted", "phase2_acc_z2", "phase2_probe_acc_z2")]
        cosine = f"{mean(float(row['phase1_gradient_cosine']) for row in group):+.4f}"
        lines.append("| " + " | ".join([method, f"{step} ({len(hits)}/{len(group)})", *accuracies, cosine]) + " |")
    lines.extend(("", "Accuracy and cosine average all seeds. Grokking step averages the first step "
                  "of each qualifying three-evaluation streak. The dense rows come from the saved clean "
                  "Phase 2 comparison. The CSVs in this directory contain the four new conditions."))
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser)
    parser.add_argument("--methods", nargs="+", choices=METHODS)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--compare-summary", type=Path,
                        help="Include selected dense warmup results from this summary CSV in the Markdown table")
    args = parser.parse_args()
    if args.methods is None:
        args.methods = DENSE_METHODS[1:] if args.head1_warmup else DENSE_METHODS[:-1]
    if args.target != "mlp" and "sae_topk" in args.methods:
        parser.error("sae_topk requires --target mlp")
    if args.seeds is None:
        args.seeds = DEFAULT_SEEDS[:1] if args.smoke else DEFAULT_SEEDS
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.methods)) != len(args.methods):
        parser.error("Methods and seeds must be unique")
    reference = None
    if args.compare_summary:
        if set(args.methods) != set(STRUCTURAL_METHODS) or args.smoke:
            parser.error("--compare-summary requires a full sweep of all four structural conditions")
        reference = [row for row in read_rows(args.compare_summary) if row["method"] in REFERENCE_METHODS]
        expected = {(method, str(seed)) for method in REFERENCE_METHODS for seed in args.seeds}
        keys = {(row["method"], row["seed"]) for row in reference}
        if len(reference) != len(expected) or keys != expected or any(
            row["target"] != args.target or int(row["p"]) != args.p or row["phase2_reg"] != "False"
            or int(row["head1_warmup"]) != args.head1_warmup or float(row["phase2_wd"]) != args.phase2_wd
            for row in reference
        ):
            parser.error("Reference rows must match the methods, seeds, and clean Phase 2 protocol")
    device = configure(args)
    print(f"Running {args.target} on {device}, p={args.p}, smoke={args.smoke}", flush=True)
    if args.smoke:
        smoke_checks(device, args.p)
        if "sae_topk" in args.methods:
            smoke_sae(device)
    rows, curves = [], []
    for seed in args.seeds:
        for method in args.methods:
            phase1, variants = run_condition(args, method, seed, device)
            for active, phase2 in variants.items():
                rows.append(flatten(args, method, seed, phase1, active, phase2))
                curves.extend({"method": method, "seed": seed, "phase2_reg": active, **point}
                              for point in phase2["history"])
            write_csv(args.output / "summary.csv", rows)
            write_csv(args.output / "curves.csv", [
                {"loss": "", "reg_loss": "", **point} for point in curves
            ])
    report = structural_summary(rows, reference) if reference is not None else markdown_summary(rows, args.smoke)
    (args.output / "summary.md").write_text(report)
    print(report, flush=True)
    plot_all(args.output)


if __name__ == "__main__":
    main()
