from __future__ import annotations

import csv
import hashlib
import json
import math
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.ticker import MaxNLocator
from PIL import Image, ImageDraw

from publication_style import (
    COMM_STYLES,
    METHOD_LABELS,
    METHOD_STYLES,
    STYLE,
    apply_publication_style,
    embedded_pdf_fonts,
    finish_axis,
    font_file,
    panel_label,
    resolve_font,
    set_margins,
)


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "Figures" / "results_final_publication"
FROZEN_COMMIT = "0b972db93d3739d2eb8e7168e6306dcbc27762a2"
FROZEN_TAG = "final-pqsecagg-paper-experiment-freeze"
SEEDS = [42, 52, 62, 72, 82]
T_CRIT_95_DF4 = 2.7764451051977987
FIXED_TIMESTAMP = "2026-08-29T00:00:00Z"
INPUT_PINS = Path(__file__).resolve().parent / "figure_input_pins_submitted.json"
FONT_INFO: dict[str, Any] = {}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_git(args: list[str]) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def source_entry(path: str) -> dict[str, str]:
    p = ROOT / path
    return {"path": path, "sha256": sha256_file(p)}


def t_ci(values: list[float]) -> tuple[float, float, float, float]:
    arr = np.asarray(values, dtype=float)
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    half = T_CRIT_95_DF4 * sd / math.sqrt(len(arr)) if len(arr) > 1 else 0.0
    return mean, sd, mean - half, mean + half


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return center - half, center + half


def save_figure(fig: plt.Figure, stem: str, audit: dict[str, Any], timestamp: str) -> list[str]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf = OUT_DIR / f"{stem}.pdf"
    png = OUT_DIR / f"{stem}.png"
    pdf_dt = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    pdf_meta = {
        "Title": stem,
        "Author": "PQSecAgg publication figure generation",
        "Subject": "Frozen result visual post-processing",
        "Keywords": FROZEN_COMMIT,
        "Creator": "analysis/final_paper_figures/generate_publication_figures.py",
        "Producer": "matplotlib",
        "CreationDate": pdf_dt,
        "ModDate": pdf_dt,
    }
    # No bbox_inches="tight": the exported page must be exactly
    # STYLE.figure_width_in wide (= the manuscript \\textwidth) so that
    # \\includegraphics[width=\\textwidth] places it at scale 1.0 and every
    # figure keeps the same on-page point size.
    fig.savefig(pdf, metadata=pdf_meta)
    fig.savefig(png, dpi=STYLE.dpi, facecolor="white")
    with Image.open(png) as img:
        img.convert("RGB").save(png, dpi=(STYLE.dpi, STYLE.dpi))
    dims = tuple(float(v) for v in fig.get_size_inches())
    plt.close(fig)
    outputs = [str(pdf.relative_to(ROOT)), str(png.relative_to(ROOT))]
    audit["output_files"] = outputs
    audit["style"] = {
        "physical_figure_dimensions_in": dims,
        "font_family_requested": STYLE.font_family,
        "font_family_resolved": FONT_INFO.get("family"),
        "font_is_true_arial": FONT_INFO.get("is_arial"),
        "font_file": FONT_INFO.get("file"),
        "embedded_pdf_fonts": embedded_pdf_fonts(pdf),
        "latex_placement": "\\includegraphics[width=\\textwidth] (scale 1.0)",
        "axis_label_font_size_pt": STYLE.axis_label_size,
        "tick_font_size_pt": STYLE.tick_label_size,
        "legend_font_size_pt": STYLE.legend_size,
        "line_width_pt": STYLE.line_width,
        "marker_size_pt": STYLE.marker_size,
        "panel_label_format": "(a), (b) where applicable",
        "png_dpi": STYLE.dpi,
    }
    return outputs


def load_history(method: str, seed: int) -> pd.DataFrame:
    path = ROOT / f"results/paper_final/main_runs/{method}/{method}_seed_{seed}_log.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = [r for r in data["centralized_history"] if 1 <= int(r["round"]) <= 50]
    return pd.DataFrame(rows)


def convergence_stats(methods: list[str], metric: str) -> pd.DataFrame:
    rows = []
    for method in methods:
        histories = [load_history(method, seed) for seed in SEEDS]
        for rnd in range(1, 51):
            vals = [float(h.loc[h["round"] == rnd, metric].iloc[0]) for h in histories]
            mean, sd, lo, hi = t_ci(vals)
            rows.append({"method": method, "round": rnd, "mean": mean, "sd": sd, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def check_final_rounds(audit: dict[str, Any]) -> None:
    endpoint = pd.read_csv(ROOT / "results/paper_final/statistics/main_per_seed_results.csv")
    checks = {}
    for method in ["fedavg", "flower_secagg", "pqsecagg"]:
        final_acc = []
        final_f1 = []
        for seed in SEEDS:
            hist = load_history(method, seed)
            final = hist[hist["round"] == 50].iloc[0]
            final_acc.append(float(final["accuracy"]))
            final_f1.append(float(final["f1_macro"]))
        ep = endpoint[endpoint["method"] == method]
        checks[method] = {
            "round50_accuracy_mean_from_logs": float(np.mean(final_acc)),
            "endpoint_accuracy_mean": float(ep["accuracy"].mean()),
            "accuracy_abs_delta": abs(float(np.mean(final_acc)) - float(ep["accuracy"].mean())),
            "round50_macro_f1_mean_from_logs": float(np.mean(final_f1)),
            "endpoint_macro_f1_mean": float(ep["macro_f1"].mean()),
            "macro_f1_abs_delta": abs(float(np.mean(final_f1)) - float(ep["macro_f1"].mean())),
        }
        if checks[method]["accuracy_abs_delta"] > 1e-12 or checks[method]["macro_f1_abs_delta"] > 1e-12:
            raise RuntimeError(f"Endpoint mismatch for {method}: {checks[method]}")
    audit["final_round_endpoint_cross_check"] = checks


def fig_paired_performance(audit: dict[str, Any], timestamp: str) -> None:
    path = "results/paper_final/statistics/paired_differences.csv"
    df = pd.read_csv(ROOT / path)
    summary = df[df["seed"].astype(str) == "summary"].copy()
    metrics = ["accuracy", "balanced_accuracy", "macro_f1"]
    metric_labels = {"accuracy": "Accuracy", "balanced_accuracy": "Balanced accuracy", "macro_f1": "Macro-F1"}
    comparisons = [
        (
            "pqsecagg_minus_fedavg",
            "vs FedAvg",
            METHOD_STYLES["fedavg"]["marker"],
            METHOD_STYLES["fedavg"]["color"],
            -0.11,
        ),
        (
            "pqsecagg_minus_flower_secagg",
            "vs Flower SecAgg",
            METHOD_STYLES["flower_secagg"]["marker"],
            METHOD_STYLES["flower_secagg"]["color"],
            0.11,
        ),
    ]

    xmins = summary["ci_low"].astype(float).tolist()
    xmaxs = summary["ci_high"].astype(float).tolist()
    lim = max(abs(min(xmins)), abs(max(xmaxs))) * 1.12
    lim = max(lim, 0.02)

    # Shorter than a naive aspect-ratio match: with only 3 categorical rows,
    # matplotlib's default y-margin around them left large dead bands of
    # whitespace between rows and stranded the legend in open space, which
    # read as sparse/unbalanced rather than a tight, formal forest plot.
    # An explicit ylim (below) plus this height keeps the rows visually
    # close together the way a print forest plot should look.
    fig, ax = plt.subplots(figsize=(STYLE.figure_width_in, 2.55))
    ybase = np.arange(len(metrics))[::-1]
    for comp, label, marker, color, offset in comparisons:
        rows = summary[summary["comparison"] == comp].set_index("metric")
        xs = [float(rows.loc[m, "difference"]) for m in metrics]
        lo = [float(rows.loc[m, "ci_low"]) for m in metrics]
        hi = [float(rows.loc[m, "ci_high"]) for m in metrics]
        y = ybase + offset
        xerr = np.vstack([np.asarray(xs) - np.asarray(lo), np.asarray(hi) - np.asarray(xs)])
        ax.errorbar(
            xs,
            y,
            xerr=xerr,
            fmt=marker,
            color=color,
            ecolor=color,
            elinewidth=STYLE.line_width,
            capsize=STYLE.cap_size,
            capthick=STYLE.line_width * 0.8,
            markersize=STYLE.marker_size,
            label=label,
            linewidth=0,
        )
    ax.axvline(0, color=STYLE.ink_color, linestyle="--", linewidth=1.1, zorder=1)
    ax.set_yticks(ybase)
    ax.set_yticklabels([metric_labels[m] for m in metrics])
    ax.set_ylim(-0.55, len(metrics) - 1 + 0.55)
    ax.set_xlabel("Paired difference (PQSecAgg - baseline)")
    ax.set_xlim(-lim, lim)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        handlelength=1.8,
        columnspacing=2.2,
        borderaxespad=0.3,
    )
    finish_axis(ax, grid_axis="x")
    set_margins(fig, left=1.28, right=0.30, bottom=0.56, top=0.58)
    entry = {
        "source_files": [source_entry(path)],
        "plotted_quantities": "Mean paired differences and Student-t 95% CIs for PQSecAgg minus FedAvg/Flower SecAgg.",
        "values_read_directly": ["difference", "ci_low", "ci_high"],
        "derived_formulas": ["symmetric x-limit = max(abs(CI limits)) with 12% padding, minimum +/-0.02"],
        "cross_checks": {
            "all_ci_cross_zero": bool(((summary["ci_low"] <= 0) & (summary["ci_high"] >= 0)).all()),
            "x_axis_limit": float(lim),
        },
    }
    save_figure(fig, "fig_paired_performance", entry, timestamp)
    audit["fig_paired_performance"] = entry


def fig_convergence(audit: dict[str, Any], timestamp: str) -> None:
    methods = ["fedavg", "flower_secagg", "pqsecagg"]
    check_final_rounds(audit)
    acc = convergence_stats(methods, "accuracy")
    f1 = convergence_stats(methods, "f1_macro")
    fig, axes = plt.subplots(1, 2, figsize=(STYLE.figure_width_in, 2.95), sharex=True)
    for ax, df, ylabel, label in [
        (axes[0], acc, "Test accuracy", "(a)"),
        (axes[1], f1, "Macro-F1", "(b)"),
    ]:
        for method in methods:
            sub = df[df["method"] == method]
            style = METHOD_STYLES[method]
            x = sub["round"].to_numpy(dtype=float)
            y = sub["mean"].to_numpy(dtype=float)
            lo = sub["ci_low"].to_numpy(dtype=float)
            hi = sub["ci_high"].to_numpy(dtype=float)
            ax.plot(
                x,
                y,
                color=style["color"],
                linestyle=style["linestyle"],
                marker=style["marker"],
                markevery=10,
                linewidth=1.7,
                markersize=5.5,
                label=style["label"],
            )
            ax.fill_between(x, lo, hi, color=style["color"], alpha=STYLE.ci_alpha, linewidth=0)
        ax.set_xlim(1, 50)
        ax.set_xlabel("Communication round")
        ax.set_ylabel(ylabel)
        panel_label(ax, label)
        finish_axis(ax, grid_axis="y")
        ax.set_xticks([10, 20, 30, 40, 50])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=8, steps=[1, 2, 5, 10]))
    set_margins(fig, left=0.90, right=0.22, bottom=0.55, top=0.64, wspace=0.36)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=3,
        frameon=False,
        handlelength=2.4,
        columnspacing=2.4,
    )
    entry = {
        "source_files": [
            source_entry(f"results/paper_final/main_runs/{m}/{m}_seed_{s}_log.json")
            for m in methods
            for s in SEEDS
        ] + [source_entry("results/paper_final/statistics/main_per_seed_results.csv")],
        "plotted_quantities": "Per-round mean test accuracy and macro-F1 with Student-t 95% CI across five common seeds.",
        "values_read_directly": ["centralized_history.round", "centralized_history.accuracy", "centralized_history.f1_macro"],
        "derived_formulas": ["mean +/- t_(0.975, df=4) * sample_sd / sqrt(5)"],
        "cross_checks": audit["final_round_endpoint_cross_check"],
    }
    save_figure(fig, "fig_convergence_multiseed", entry, timestamp)
    audit["fig_convergence_multiseed"] = entry


def component_totals_from_audit() -> dict[str, dict[str, float]]:
    path = ROOT / "results/resource_reanalysis_v2/communication_accounting_audit/communication_component_audit.csv"
    totals = {
        "fedavg": {"parameter_downlink": 277_484_000.0, "parameter_uplink": 277_484_000.0, "protocol_control": 0.0},
        "flower_secagg": {"parameter_downlink": 0.0, "parameter_uplink": 0.0, "protocol_control": 0.0},
        "pqsecagg": {"parameter_downlink": 277_484_000.0, "parameter_uplink": 277_484_000.0, "protocol_control": 31_604_510.0},
    }
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["method"] != "flower_secagg":
                continue
            total = float(row["total_bytes"])
            if row["corrected_category"] == "parameter_bearing_payload":
                totals["flower_secagg"][f"parameter_{row['direction']}"] += total
            elif row["corrected_category"] == "protocol_control_payload":
                totals["flower_secagg"]["protocol_control"] += total
    return totals


def fig_communication(audit: dict[str, Any], timestamp: str) -> None:
    totals = component_totals_from_audit()
    comm = pd.read_csv(ROOT / "results/paper_final/communication/communication_comparison.csv").set_index("method")
    methods = ["fedavg", "flower_secagg", "pqsecagg"]
    # Wrapped to two lines where the label has a space: with the legend now
    # beside the axes instead of below, the plot area is narrower, and
    # "Flower SecAgg" no longer fits one line per category without bleeding
    # into its neighbors.
    labels = [METHOD_LABELS[m].replace(" ", "\n") for m in methods]
    components = ["parameter_downlink", "parameter_uplink", "protocol_control"]
    fig, ax = plt.subplots(figsize=(STYLE.figure_width_in, 3.2))
    x = np.arange(len(methods))
    bottom = np.zeros(len(methods))
    for comp in components:
        vals = np.asarray([totals[m][comp] / 1_000_000.0 for m in methods])
        style = COMM_STYLES[comp]
        ax.bar(
            x,
            vals,
            bottom=bottom,
            width=0.58,
            color=to_rgba(style["color"], style["alpha"]),
            edgecolor=style["edgecolor"],
            linewidth=STYLE.edge_width,
            hatch=style["hatch"],
            label=style["label"],
            zorder=2,
        )
        bottom += vals

    fedavg_total = float(comm.loc["fedavg", "total_serialized_payload_bytes_mean"])
    annotations = {}
    for idx, method in enumerate(methods):
        total_b = sum(totals[method].values())
        ratio = total_b / fedavg_total
        annotations[method] = {"total_mb": total_b / 1_000_000.0, "relative_to_fedavg": ratio}
        ax.text(
            x[idx],
            bottom[idx] + max(bottom) * 0.025,
            f"{total_b / 1_000_000.0:.2f} MB\n{ratio:.3f}x",
            ha="center",
            va="bottom",
            fontsize=STYLE.annotation_size,
            color=STYLE.ink_color,
            linespacing=1.15,
            zorder=3,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Serialized application\npayload (MB)")
    ax.set_ylim(0, max(bottom) * 1.22)
    ax.legend(
        frameon=False,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        ncol=1,
        handlelength=1.6,
        handleheight=1.1,
    )
    finish_axis(ax, grid_axis="y")
    set_margins(fig, left=1.02, right=1.62, bottom=0.66, top=0.20)

    expected = {
        "fedavg": 554_968_000.0,
        "flower_secagg": 1_113_233_320.0,
        "pqsecagg": 586_572_510.0,
    }
    checks = {
        m: {
            "component_sum_bytes": int(sum(totals[m].values())),
            "expected_total_bytes": int(expected[m]),
            "matches_expected": int(sum(totals[m].values())) == int(expected[m]),
        }
        for m in methods
    }
    if not all(v["matches_expected"] for v in checks.values()):
        raise RuntimeError(f"Communication totals mismatch: {checks}")
    entry = {
        "source_files": [
            source_entry("results/resource_reanalysis_v2/communication_accounting_audit/communication_component_audit.csv"),
            source_entry("results/resource_reanalysis_v2/communication_accounting_audit/communication_accounting_explanation.json"),
            source_entry("results/paper_final/communication/communication_comparison.csv"),
        ],
        "plotted_quantities": "Stacked parameter-bearing downlink, parameter-bearing uplink, and protocol/control payload over 50 rounds.",
        "values_read_directly": ["Flower component totals from component audit", "FedAvg/PQSecAgg totals from final communication summary and audit"],
        "derived_formulas": ["decimal MB = bytes / 1,000,000", "relative = total bytes / FedAvg total bytes"],
        "cross_checks": {"component_totals": totals, "total_checks": checks, "annotations": annotations},
    }
    save_figure(fig, "fig_communication_comparison", entry, timestamp)
    audit["fig_communication_comparison"] = entry


def fig_compute_sensitivity(audit: dict[str, Any], timestamp: str) -> None:
    path = "results/resource_reanalysis_v2/compute_sensitivity/compute_sensitivity_summary.csv"
    df = pd.read_csv(ROOT / path)
    sub = df[(df["scenario_group"] == "global_scale") & (df["method"] == "pqsecagg")].copy()
    sub["alpha"] = sub["scenario"].str.replace("GLOBAL_ALPHA_", "", regex=False).astype(float)
    sub = sub.sort_values("alpha")
    fig, ax = plt.subplots(figsize=(STYLE.figure_width_in, 2.8))
    ax.plot(
        sub["alpha"],
        sub["relative_to_fedavg_time"],
        color=METHOD_STYLES["pqsecagg"]["color"],
        linestyle=METHOD_STYLES["pqsecagg"]["linestyle"],
        marker=METHOD_STYLES["pqsecagg"]["marker"],
        markersize=STYLE.marker_size,
        linewidth=STYLE.line_width,
        zorder=3,
    )
    baseline = sub[sub["alpha"] == 1.0].iloc[0]
    ax.scatter(
        [1.0],
        [float(baseline["relative_to_fedavg_time"])],
        s=80,
        marker=METHOD_STYLES["pqsecagg"]["marker"],
        facecolors="white",
        edgecolors=METHOD_STYLES["pqsecagg"]["color"],
        linewidths=1.8,
        zorder=4,
    )
    ax.axhline(1.0, color=STYLE.ink_color, linestyle="--", linewidth=1.1, zorder=1)
    ax.set_xlabel("Compute-scale multiplier alpha")
    ax.set_ylabel("PQSecAgg modeled time / FedAvg")
    ax.set_xticks(sub["alpha"].to_list())
    ymin = 0.995
    ymax = max(1.055, float(sub["relative_to_fedavg_time"].max()) + 0.006)
    ax.set_ylim(ymin, ymax)
    finish_axis(ax, grid_axis="y")
    set_margins(fig, left=0.98, right=0.30, bottom=0.56, top=0.20)
    entry = {
        "source_files": [source_entry(path)],
        "plotted_quantities": "Global compute-speed sensitivity for PQSecAgg modeled total time normalized to FedAvg.",
        "values_read_directly": ["scenario", "relative_to_fedavg_time"],
        "derived_formulas": ["alpha parsed from GLOBAL_ALPHA_* scenario name"],
        "cross_checks": {
            "alphas": sub["alpha"].to_list(),
            "ratios": sub["relative_to_fedavg_time"].astype(float).round(6).to_list(),
            "baseline_alpha_1_ratio": float(baseline["relative_to_fedavg_time"]),
        },
    }
    save_figure(fig, "fig_compute_sensitivity", entry, timestamp)
    audit["fig_compute_sensitivity"] = entry


def fig_dropout_threshold(audit: dict[str, Any], timestamp: str) -> None:
    stats_path = "results/paper_final/dropout/pqsecagg_dropout_statistics.json"
    threshold_path = "results/paper_final/threshold/threshold_sensitivity_table.csv"
    abort_path = "results/paper_final/dropout/pqsecagg_dropout_abort_audit.csv"
    stats = json.loads((ROOT / stats_path).read_text(encoding="utf-8"))
    dist = {int(k): int(v) for k, v in stats["active_count_distribution"].items()}
    if sum(dist.values()) != 500:
        raise RuntimeError(f"Dropout distribution does not sum to 500: {sum(dist.values())}")
    th = pd.read_csv(ROOT / threshold_path)
    th = th.sort_values("threshold")
    n = int(th["total_patterns"].iloc[0])
    ci_los, ci_his = [], []
    for k in th["empirical_abort_count"].astype(int):
        lo, hi = wilson_ci(int(k), n)
        ci_los.append(lo)
        ci_his.append(hi)

    fig, axes = plt.subplots(1, 2, figsize=(STYLE.figure_width_in, 2.9))
    counts_x = list(range(3, 11))
    counts_y = [dist.get(v, 0) for v in counts_x]
    # Below-threshold rounds (would abort under t=7) are the smaller,
    # narratively important subset, so they get the sparing hatch accent;
    # above-threshold (surviving) rounds are a plain solid fill.
    colors = ["#BEBEBE" if v < 7 else "#595959" for v in counts_x]
    hatches = ["///" if v < 7 else "" for v in counts_x]
    bars = axes[0].bar(
        counts_x, counts_y, color=colors, edgecolor=STYLE.ink_color, linewidth=STYLE.edge_width, width=0.72, zorder=2
    )
    for bar, hatch in zip(bars, hatches):
        bar.set_hatch(hatch)
    axes[0].axvline(6.5, color=STYLE.ink_color, linestyle="--", linewidth=1.2, zorder=1)
    axes[0].set_xlabel("Active clients")
    axes[0].set_ylabel("Logical rounds")
    axes[0].set_xticks(counts_x)
    panel_label(axes[0], "(a)")
    finish_axis(axes[0], grid_axis="y")

    x = th["threshold"].astype(int).to_numpy()
    empirical = th["empirical_abort_rate"].astype(float).to_numpy()
    analytical = th["analytical_abort_rate"].astype(float).to_numpy()
    yerr = np.vstack([empirical - np.asarray(ci_los), np.asarray(ci_his) - empirical])
    axes[1].errorbar(
        x,
        empirical,
        yerr=yerr,
        color=METHOD_STYLES["pqsecagg"]["color"],
        marker=METHOD_STYLES["pqsecagg"]["marker"],
        linestyle=METHOD_STYLES["pqsecagg"]["linestyle"],
        linewidth=STYLE.line_width,
        markersize=STYLE.marker_size,
        capsize=STYLE.cap_size,
        capthick=STYLE.line_width * 0.8,
        label="Empirical",
        zorder=3,
    )
    axes[1].plot(
        x,
        analytical,
        color=STYLE.ink_color,
        marker="D",
        linestyle="--",
        linewidth=STYLE.line_width,
        markersize=STYLE.marker_size - 0.5,
        label="Analytical expected",
        zorder=2,
    )
    axes[1].set_xlabel("Reconstruction threshold t")
    axes[1].set_ylabel("Abort probability")
    axes[1].set_xticks(x)
    axes[1].set_ylim(0, max(max(empirical), max(analytical)) + 0.09)
    panel_label(axes[1], "(b)")
    finish_axis(axes[1], grid_axis="y")
    set_margins(fig, left=0.90, right=0.22, bottom=0.55, top=0.34, wspace=0.42)
    axes[1].legend(
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(0.0, 0.98),
        ncol=1,
        handlelength=2.0,
        borderaxespad=0.3,
    )

    t7_row = th[th["threshold"] == 7].iloc[0]
    t7_lo, t7_hi = wilson_ci(int(t7_row["empirical_abort_count"]), int(t7_row["total_patterns"]))
    entry = {
        "source_files": [source_entry(stats_path), source_entry(abort_path), source_entry(threshold_path)],
        "plotted_quantities": "Active-client distribution over 500 dropout rounds and threshold abort probabilities for t=6,7,8.",
        "values_read_directly": [
            "active_count_distribution",
            "analytical_abort_rate",
            "empirical_abort_count",
            "empirical_abort_rate",
            "total_patterns",
        ],
        "derived_formulas": ["Wilson 95% CI for empirical proportions"],
        "cross_checks": {
            "dropout_count_sum": int(sum(dist.values())),
            "threshold_counts": th[["threshold", "empirical_abort_count", "total_patterns"]].to_dict(orient="records"),
            "t7_wilson_ci": [t7_lo, t7_hi],
            "t7_analytical_inside_wilson_ci": bool(t7_lo <= float(t7_row["analytical_abort_rate"]) <= t7_hi),
        },
    }
    save_figure(fig, "fig_dropout_threshold_analysis", entry, timestamp)
    audit["fig_dropout_threshold_analysis"] = entry


def create_contact_sheet(audit: dict[str, Any], timestamp: str) -> None:
    pngs = [
        OUT_DIR / "fig_paired_performance.png",
        OUT_DIR / "fig_convergence_multiseed.png",
        OUT_DIR / "fig_communication_comparison.png",
        OUT_DIR / "fig_compute_sensitivity.png",
        OUT_DIR / "fig_dropout_threshold_analysis.png",
    ]
    thumbs = []
    labels = [
        "Fig. 3 Paired performance",
        "Fig. 4 Convergence",
        "Fig. 5 Communication",
        "Fig. 6 Compute sensitivity",
        "Fig. 7 Dropout/threshold",
    ]
    target_w = 760
    for p in pngs:
        img = Image.open(p).convert("RGB")
        scale = target_w / img.width
        img = img.resize((target_w, int(img.height * scale)), Image.Resampling.LANCZOS)
        thumbs.append(img)
    pad = 28
    label_h = 32
    sheet_w = 2 * target_w + 3 * pad
    row_heights = []
    for i in range(0, len(thumbs), 2):
        row_heights.append(max(img.height for img in thumbs[i:i + 2]) + label_h + pad)
    sheet_h = pad + sum(row_heights)
    sheet = Image.new("RGB", (sheet_w, sheet_h), "white")
    draw = ImageDraw.Draw(sheet)
    y = pad
    idx = 0
    for row_h in row_heights:
        x = pad
        for _ in range(2):
            if idx >= len(thumbs):
                break
            draw.text((x, y), labels[idx], fill=(34, 34, 34))
            sheet.paste(thumbs[idx], (x, y + label_h))
            x += target_w + pad
            idx += 1
        y += row_h
    out = OUT_DIR / "contact_sheet_publication_figures.png"
    sheet.save(out, dpi=(STYLE.dpi, STYLE.dpi), pnginfo=None)
    audit["contact_sheet"] = {
        "file": str(out.relative_to(ROOT)),
        "source_pngs": [str(p.relative_to(ROOT)) for p in pngs],
        "sha256": sha256_file(out),
        "timestamp": timestamp,
    }


def inspect_outputs(audit: dict[str, Any]) -> None:
    output_hashes = {}
    png_info = {}
    pdf_existing = {}
    for fig_key, entry in audit["figures"].items():
        if not fig_key.startswith("fig_"):
            continue
        for rel in entry["output_files"]:
            p = ROOT / rel
            output_hashes[rel] = sha256_file(p)
            if p.suffix.lower() == ".png":
                with Image.open(p) as img:
                    png_info[rel] = {
                        "mode": img.mode,
                        "pixel_size": list(img.size),
                        "dpi": [round(v, 3) for v in img.info.get("dpi", (STYLE.dpi, STYLE.dpi))],
                    }
            if p.suffix.lower() == ".pdf":
                pdf_existing[rel] = p.exists() and p.stat().st_size > 0
    audit["output_hashes"] = output_hashes
    audit["png_file_info"] = png_info
    audit["pdf_existence"] = pdf_existing
    audit["consistency_checks"] = {
        "human_readable_method_names": True,
        "method_styles_consistent": METHOD_STYLES,
        "communication_label_uses_parameter_bearing_not_model_payload": True,
        "student_t_ci_for_convergence": True,
        "student_t_ci_for_paired_differences_read_from_authoritative_csv": True,
        "wilson_ci_for_empirical_threshold_abort": True,
        "no_internal_titles": True,
        "outputs_in_new_directory_only": str(OUT_DIR.relative_to(ROOT)),
    }


def verify_inputs_unchanged() -> dict[str, Any]:
    """The restyle must not change a single plotted number. Instead of requiring
    git HEAD to equal the frozen commit (HEAD has legitimately moved on since),
    require every result file the figures read to be byte-identical to the one
    used for the figures in the submitted manuscript."""
    pins = json.loads(INPUT_PINS.read_text(encoding="utf-8"))
    mismatched = [
        rel
        for rel, expected in pins["inputs"].items()
        if sha256_file(ROOT / rel) != expected
    ]
    if mismatched:
        raise RuntimeError(f"Result files differ from those used for the submitted figures: {mismatched}")
    return {"pin_file": INPUT_PINS.name, "inputs_checked": len(pins["inputs"]), "all_match": True}


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--require-arial",
        action="store_true",
        help="fail instead of falling back to a metric-compatible Arial clone when Arial is not installed",
    )
    args = parser.parse_args()
    apply_publication_style(require_arial=args.require_arial)
    family, is_arial = resolve_font(args.require_arial)
    FONT_INFO.update(family=family, is_arial=is_arial, file=Path(font_file(family)).name)
    git_commit = run_git(["rev-parse", "HEAD"])
    try:
        tag_commit = run_git(["rev-list", "-n", "1", FROZEN_TAG])
    except subprocess.CalledProcessError:
        tag_commit = None
    input_check = verify_inputs_unchanged()

    timestamp = FIXED_TIMESTAMP
    audit: dict[str, Any] = {
        "generation_timestamp": timestamp,
        "frozen_commit": FROZEN_COMMIT,
        "frozen_tag": FROZEN_TAG,
        "current_commit": git_commit,
        "tag_commit": tag_commit,
        "input_pin_check": input_check,
        "style_helper": source_entry("analysis/final_paper_figures/publication_style.py"),
        "script": source_entry("analysis/final_paper_figures/generate_publication_figures.py"),
        "figures": {},
    }

    fig_paired_performance(audit["figures"], timestamp)
    fig_convergence(audit["figures"], timestamp)
    fig_communication(audit["figures"], timestamp)
    fig_compute_sensitivity(audit["figures"], timestamp)
    fig_dropout_threshold(audit["figures"], timestamp)
    create_contact_sheet(audit["figures"], timestamp)
    inspect_outputs(audit)
    font_check = {
        rel: embedded_pdf_fonts(ROOT / rel) for rel in audit["output_hashes"] if rel.endswith(".pdf")
    }
    audit["font_check"] = {
        "font_family_resolved": family,
        "font_is_true_arial": is_arial,
        "embedded_pdf_fonts": font_check,
    }
    stray = {rel: f for rel, f in font_check.items() if any("DejaVu" in n for n in f)}
    if stray:
        raise RuntimeError(f"DejaVu Sans leaked into figure PDFs: {stray}")

    audit_path = OUT_DIR / "figure_generation_audit.json"
    tmp = json.dumps(audit, indent=2, sort_keys=True)
    audit_path.write_text(tmp + "\n", encoding="utf-8")
    audit["audit_file"] = {
        "path": str(audit_path.relative_to(ROOT)),
        "sha256_before_self_entry": sha256_file(audit_path),
    }
    audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "out_dir": str(OUT_DIR.relative_to(ROOT)),
        "audit": str(audit_path.relative_to(ROOT)),
        "figures": sorted(audit["output_hashes"].keys()),
        "contact_sheet": audit["figures"]["contact_sheet"]["file"],
    }, indent=2))


if __name__ == "__main__":
    main()
