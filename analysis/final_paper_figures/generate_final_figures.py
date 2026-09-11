from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "Figures/results_final"
FROZEN_COMMIT = "0b972db93d3739d2eb8e7168e6306dcbc27762a2"
FROZEN_TAG = "final-pqsecagg-paper-experiment-freeze"
SEEDS = [42, 52, 62, 72, 82]
T_CRIT_95_DF4 = 2.7764451051977987

METHOD_LABELS = {
    "fedavg": "FedAvg",
    "fedprox": "FedProx",
    "scaffold": "SCAFFOLD",
    "fedmedian": "FedMedian",
    "flower_secagg": "Flower SecAgg",
    "pqsecagg": "PQSecAgg",
}

COLORS = {
    "fedavg": "#0072B2",
    "fedprox": "#CC79A7",
    "scaffold": "#009E73",
    "fedmedian": "#D55E00",
    "flower_secagg": "#E69F00",
    "pqsecagg": "#000000",
    "model": "#56B4E9",
    "param_downlink": "#56B4E9",
    "param_uplink": "#009E73",
    "protocol": "#E69F00",
    "empirical": "#0072B2",
    "analytical": "#D55E00",
}
LINESTYLES = {
    "fedavg": "-",
    "flower_secagg": "--",
    "pqsecagg": "-.",
    "fedprox": ":",
    "scaffold": (0, (3, 1, 1, 1)),
    "fedmedian": (0, (5, 2)),
}
MARKERS = {
    "fedavg": "o",
    "flower_secagg": "s",
    "pqsecagg": "^",
    "fedprox": "D",
    "scaffold": "v",
    "fedmedian": "P",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_out_dir() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)


def source_entry(path: str) -> dict[str, str]:
    p = ROOT / path
    return {"path": path, "sha256": sha256_file(p)}


def save_figure(fig: plt.Figure, stem: str, timestamp: str) -> list[str]:
    outputs = []
    pdf = OUT_DIR / f"{stem}.pdf"
    png = OUT_DIR / f"{stem}.png"
    pdf_dt = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    metadata = {
        "Title": stem,
        "Author": "PQSecAgg final figure generation",
        "Subject": "Frozen result post-processing",
        "Keywords": FROZEN_COMMIT,
        "Creator": "analysis/final_paper_figures/generate_final_figures.py",
        "Producer": "matplotlib",
        "CreationDate": pdf_dt,
        "ModDate": pdf_dt,
    }
    fig.savefig(pdf, bbox_inches="tight", metadata=metadata)
    fig.savefig(png, dpi=360, bbox_inches="tight", metadata={"Software": "matplotlib", "Creation Time": timestamp})
    plt.close(fig)
    outputs.extend([str(pdf.relative_to(ROOT)), str(png.relative_to(ROOT))])
    return outputs


def t_ci(values: list[float]) -> tuple[float, float, float, float]:
    arr = np.asarray(values, dtype=float)
    mu = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    half = T_CRIT_95_DF4 * sd / math.sqrt(len(arr)) if len(arr) > 1 else 0.0
    return mu, sd, mu - half, mu + half


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return center - half, center + half


def load_main_endpoint() -> pd.DataFrame:
    return pd.read_csv(ROOT / "results/paper_final/statistics/main_per_seed_results.csv")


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
            mu, sd, lo, hi = t_ci(vals)
            rows.append({"method": method, "round": rnd, "mean": mu, "sd": sd, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def check_final_rounds(audit: dict[str, Any]) -> None:
    endpoint = load_main_endpoint()
    methods = ["fedavg", "flower_secagg", "pqsecagg"]
    checks = {}
    for method in methods:
        final_acc = []
        final_f1 = []
        for seed in SEEDS:
            hist = load_history(method, seed)
            final = hist[hist["round"] == 50].iloc[0]
            final_acc.append(float(final["accuracy"]))
            final_f1.append(float(final["f1_macro"]))
        ep = endpoint[endpoint["method"] == method]
        acc_mean = float(ep["accuracy"].mean())
        f1_mean = float(ep["macro_f1"].mean())
        checks[method] = {
            "round50_accuracy_mean_from_logs": float(np.mean(final_acc)),
            "endpoint_accuracy_mean": acc_mean,
            "accuracy_abs_delta": abs(float(np.mean(final_acc)) - acc_mean),
            "round50_macro_f1_mean_from_logs": float(np.mean(final_f1)),
            "endpoint_macro_f1_mean": f1_mean,
            "macro_f1_abs_delta": abs(float(np.mean(final_f1)) - f1_mean),
        }
        if checks[method]["accuracy_abs_delta"] > 1e-12 or checks[method]["macro_f1_abs_delta"] > 1e-12:
            raise RuntimeError(f"Final-round endpoint mismatch for {method}: {checks[method]}")
    audit["final_round_endpoint_cross_check"] = checks


def fig_convergence(timestamp: str, audit: dict[str, Any]) -> list[str]:
    methods = ["fedavg", "flower_secagg", "pqsecagg"]
    acc = convergence_stats(methods, "accuracy")
    f1 = convergence_stats(methods, "f1_macro")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharex=True)
    for ax, df, ylabel, panel in [
        (axes[0], acc, "Test accuracy", "(a)"),
        (axes[1], f1, "Macro-F1", "(b)"),
    ]:
        for method in methods:
            sub = df[df["method"] == method]
            x = sub["round"].to_numpy(dtype=float)
            y = sub["mean"].to_numpy(dtype=float)
            lo = sub["ci_low"].to_numpy(dtype=float)
            hi = sub["ci_high"].to_numpy(dtype=float)
            ax.plot(
                x,
                y,
                label=METHOD_LABELS[method],
                color=COLORS[method],
                linestyle=LINESTYLES[method],
                marker=MARKERS[method],
                markevery=10,
                linewidth=1.6,
                markersize=4,
            )
            ax.fill_between(x, lo, hi, color=COLORS[method], alpha=0.13, linewidth=0)
        ax.set_xlabel("Communication round")
        ax.set_ylabel(ylabel)
        ax.set_xlim(1, 50)
        ax.grid(axis="y", alpha=0.18, linewidth=0.6)
        ax.text(0.02, 0.95, panel, transform=ax.transAxes, va="top", ha="left", fontsize=9)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout(w_pad=1.6)
    outputs = save_figure(fig, "fig_convergence_multiseed", timestamp)
    audit["fig_convergence_multiseed"] = {
        "files": outputs,
        "source_files": [
            source_entry(f"results/paper_final/main_runs/{m}/{m}_seed_{s}_log.json")
            for m in methods
            for s in SEEDS
        ] + [source_entry("results/paper_final/statistics/main_per_seed_results.csv")],
        "plotted_quantities": "Per-round test accuracy and macro-F1 means with Student-t 95% CI across five seeds.",
        "values": "read from centralized_history in frozen run logs",
        "derived_formulas": "mean +/- t_(0.975, df=4) * sample_sd / sqrt(5)",
        "consistency_checks": audit["final_round_endpoint_cross_check"],
    }
    return outputs


def fig_loss_supp(timestamp: str, audit: dict[str, Any]) -> list[str]:
    methods = ["fedavg", "flower_secagg", "pqsecagg"]
    loss = convergence_stats(methods, "test_loss")
    fig, ax = plt.subplots(figsize=(3.45, 2.7))
    for method in methods:
        sub = loss[loss["method"] == method]
        x = sub["round"].to_numpy(dtype=float)
        ax.plot(x, sub["mean"], label=METHOD_LABELS[method], color=COLORS[method], linestyle=LINESTYLES[method], linewidth=1.5)
        ax.fill_between(x, sub["ci_low"], sub["ci_high"], color=COLORS[method], alpha=0.13, linewidth=0)
    ax.set_xlabel("Communication round")
    ax.set_ylabel("Test loss")
    ax.set_xlim(1, 50)
    ax.grid(axis="y", alpha=0.18, linewidth=0.6)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    outputs = save_figure(fig, "supp_fig_loss_convergence", timestamp)
    audit["supp_fig_loss_convergence"] = {
        "files": outputs,
        "source_files": [
            source_entry(f"results/paper_final/main_runs/{m}/{m}_seed_{s}_log.json")
            for m in methods
            for s in SEEDS
        ],
        "plotted_quantities": "Per-round test loss means with Student-t 95% CI across five seeds.",
        "values": "read from centralized_history in frozen run logs",
        "derived_formulas": "mean +/- t_(0.975, df=4) * sample_sd / sqrt(5)",
        "consistency_checks": "supplementary figure only",
    }
    return outputs


def fig_paired(timestamp: str, audit: dict[str, Any]) -> list[str]:
    df = pd.read_csv(ROOT / "results/paper_final/statistics/paired_differences.csv")
    summary = df[df["seed"].astype(str) == "summary"].copy()
    metrics = [("accuracy", "Accuracy"), ("balanced_accuracy", "Balanced accuracy"), ("macro_f1", "Macro-F1")]
    comps = [("pqsecagg_minus_fedavg", "vs FedAvg", COLORS["fedavg"]), ("pqsecagg_minus_flower_secagg", "vs Flower SecAgg", COLORS["flower_secagg"])]
    fig, ax = plt.subplots(figsize=(4.2, 2.85))
    y_positions = []
    labels = []
    y = 0
    checks = {}
    for metric, label in metrics:
        for offset, (comp, comp_label, color) in zip([0.18, -0.18], comps):
            row = summary[(summary["comparison"] == comp) & (summary["metric"] == metric)].iloc[0]
            diff = float(row["difference"])
            lo = float(row["ci_low"])
            hi = float(row["ci_high"])
            yy = y + offset
            ax.errorbar(diff, yy, xerr=[[diff - lo], [hi - diff]], fmt="o", color=color, ecolor=color, capsize=3, markersize=4, label=comp_label if metric == "accuracy" else None)
            checks[f"{comp}:{metric}"] = {"difference": diff, "ci_low": lo, "ci_high": hi, "crosses_zero": lo <= 0 <= hi}
        y_positions.append(y)
        labels.append(label)
        y += 1
    ax.axvline(0, color="0.25", linewidth=1.0)
    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Paired difference")
    ax.grid(axis="x", alpha=0.18, linewidth=0.6)
    ax.legend(
        frameon=False,
        fontsize=7.5,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        handlelength=1.5,
    )
    fig.tight_layout()
    if not all(v["crosses_zero"] for v in checks.values()):
        raise RuntimeError(f"Expected paired confidence intervals to cross zero, got {checks}")
    outputs = save_figure(fig, "fig_paired_performance", timestamp)
    audit["fig_paired_performance"] = {
        "files": outputs,
        "source_files": [source_entry("results/paper_final/statistics/paired_differences.csv")],
        "plotted_quantities": "Mean paired differences and Student-t 95% CIs for accuracy, balanced accuracy, macro-F1.",
        "values": "read from paired_differences.csv summary rows",
        "derived_formulas": "none in plotting script; CI values are authoritative CSV fields",
        "consistency_checks": checks,
    }
    return outputs


def fig_communication(timestamp: str, audit: dict[str, Any]) -> list[str]:
    df = pd.read_csv(ROOT / "results/paper_final/communication/communication_comparison.csv")
    components = pd.read_csv(ROOT / "results/resource_reanalysis_v2/communication_accounting_audit/communication_component_audit.csv")
    methods = ["fedavg", "flower_secagg", "pqsecagg"]
    sub = df.set_index("method").loc[methods]
    downlink_bytes: list[float] = []
    uplink_bytes: list[float] = []
    protocol_bytes: list[float] = []
    for method in methods:
        rows = components[components["method"] == method]
        param_rows = rows[rows["corrected_category"] == "parameter_bearing_payload"]
        protocol_rows = rows[rows["corrected_category"] == "protocol_control_payload"]
        down = int(param_rows[param_rows["direction"] == "downlink"]["total_bytes"].sum())
        up = int(param_rows[param_rows["direction"] == "uplink"]["total_bytes"].sum())
        both = int(param_rows[param_rows["direction"] == "bidirectional"]["total_bytes"].sum())
        if both:
            down += both // 2
            up += both - both // 2
        downlink_bytes.append(float(down))
        uplink_bytes.append(float(up))
        protocol_total = float(protocol_rows["total_bytes"].sum())
        if protocol_total == 0.0:
            protocol_total = float(sub.loc[method, "protocol_bytes_mean"])
        protocol_bytes.append(protocol_total)
    downlink_mb = np.array(downlink_bytes, dtype=float) / 1_000_000.0
    uplink_mb = np.array(uplink_bytes, dtype=float) / 1_000_000.0
    proto_mb = np.array(protocol_bytes, dtype=float) / 1_000_000.0
    total_mb = sub["total_serialized_payload_bytes_mean"].to_numpy(dtype=float) / 1_000_000.0
    ratios = sub["overhead_vs_fedavg_mean_ratio"].to_numpy(dtype=float)
    if not np.allclose(downlink_mb + uplink_mb + proto_mb, total_mb):
        raise RuntimeError("Communication component sum mismatch")
    fig, ax = plt.subplots(figsize=(4.2, 3.05))
    x = np.arange(len(methods))
    ax.bar(x, downlink_mb, color=COLORS["param_downlink"], label="Parameter-bearing downlink", edgecolor="0.2", linewidth=0.4)
    ax.bar(x, uplink_mb, bottom=downlink_mb, color=COLORS["param_uplink"], label="Parameter-bearing uplink", edgecolor="0.2", linewidth=0.4, hatch="\\\\")
    ax.bar(x, proto_mb, bottom=downlink_mb + uplink_mb, color=COLORS["protocol"], label="Protocol/control payload", edgecolor="0.2", linewidth=0.4, hatch="//")
    for i, (total, ratio) in enumerate(zip(total_mb, ratios)):
        ax.text(i, total + max(total_mb) * 0.025, f"{total:.1f} MB\n{ratio:.3f}x", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_LABELS[m] for m in methods], rotation=18, ha="right")
    ax.set_ylabel("Serialized application payload (MB)")
    ax.set_ylim(0, max(total_mb) * 1.22)
    ax.grid(axis="y", alpha=0.18, linewidth=0.6)
    ax.legend(
        frameon=False,
        fontsize=7.2,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        ncol=1,
        handlelength=1.5,
    )
    fig.tight_layout()
    outputs = save_figure(fig, "fig_communication_comparison", timestamp)
    audit["fig_communication_comparison"] = {
        "files": outputs,
        "source_files": [
            source_entry("results/paper_final/communication/communication_comparison.csv"),
            source_entry("results/resource_reanalysis_v2/communication_accounting_audit/communication_component_audit.csv"),
            source_entry("results/resource_reanalysis_v2/communication_accounting_audit/communication_accounting_explanation.json"),
        ],
        "plotted_quantities": "Stacked parameter-bearing downlink, parameter-bearing uplink, and protocol/control serialized application payload bytes.",
        "values": "totals read from communication_comparison.csv; component split read from communication_component_audit.csv",
        "derived_formulas": "decimal MB = bytes / 1,000,000; total = parameter-bearing downlink + parameter-bearing uplink + protocol/control; relative total = total / FedAvg total; bidirectional FedAvg/PQSecAgg parameter-bearing payload is split evenly into downlink and uplink",
        "consistency_checks": {
            m: {
                "parameter_bearing_downlink_bytes": float(downlink_bytes[i]),
                "parameter_bearing_uplink_bytes": float(uplink_bytes[i]),
                "protocol_bytes": float(sub.loc[m, "protocol_bytes_mean"]),
                "total_bytes": float(sub.loc[m, "total_serialized_payload_bytes_mean"]),
                "components_sum_to_total": bool(math.isclose(float(downlink_bytes[i] + uplink_bytes[i] + protocol_bytes[i]), float(sub.loc[m, "total_serialized_payload_bytes_mean"]))),
            }
            for i, m in enumerate(methods)
        },
    }
    return outputs


def fig_compute_sensitivity(timestamp: str, audit: dict[str, Any]) -> list[str]:
    df = pd.read_csv(ROOT / "results/resource_reanalysis_v2/compute_sensitivity/compute_sensitivity_conclusion_stability.csv")
    global_rows = df[df["scenario"].str.startswith("GLOBAL_ALPHA")].copy()
    global_rows["alpha"] = global_rows["scenario"].str.extract(r"([0-9]+\.[0-9]+)$").astype(float)
    global_rows = global_rows.sort_values("alpha")
    x = global_rows["alpha"].to_numpy(dtype=float)
    y = global_rows["pq_vs_fedavg_time_ratio"].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(3.45, 2.65))
    ax.plot(x, y, color=COLORS["pqsecagg"], marker="o", linewidth=1.6, markersize=4)
    ax.axhline(1.0, color="0.35", linewidth=0.9, linestyle=":")
    baseline = global_rows[global_rows["alpha"] == 1.0].iloc[0]
    ax.scatter([1.0], [float(baseline["pq_vs_fedavg_time_ratio"])], s=55, facecolors="white", edgecolors=COLORS["pqsecagg"], linewidths=1.2, zorder=3)
    ax.set_xlabel("Compute-scale multiplier alpha")
    ax.set_ylabel("PQSecAgg modeled time / FedAvg")
    ax.set_xlim(0.45, 2.05)
    ax.set_ylim(0.99, max(1.08, float(np.max(y)) + 0.01))
    ax.set_xticks(x)
    ax.grid(axis="y", alpha=0.18, linewidth=0.6)
    fig.tight_layout()
    outputs = save_figure(fig, "fig_compute_sensitivity", timestamp)
    audit["fig_compute_sensitivity"] = {
        "files": outputs,
        "source_files": [
            source_entry("results/resource_reanalysis_v2/compute_sensitivity/compute_sensitivity_summary.csv"),
            source_entry("results/resource_reanalysis_v2/compute_sensitivity/compute_sensitivity_conclusion_stability.csv"),
            source_entry("results/resource_reanalysis_v2/compute_sensitivity/compute_sensitivity_methodology.json"),
        ],
        "plotted_quantities": "PQSecAgg modeled total time divided by FedAvg modeled total time under global compute-speed scaling.",
        "values": "read from compute_sensitivity_conclusion_stability.csv",
        "derived_formulas": "ratio is authoritative CSV field produced by deterministic resource reanalysis",
        "consistency_checks": dict(zip(global_rows["scenario"], y)),
    }
    return outputs


def fig_dropout_threshold(timestamp: str, audit: dict[str, Any]) -> list[str]:
    stats_path = ROOT / "results/paper_final/dropout/pqsecagg_dropout_statistics.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    dist = {int(k): int(v) for k, v in stats["active_count_distribution"].items()}
    xs = list(range(3, 11))
    counts = [dist.get(x, 0) for x in xs]
    if sum(counts) != 500:
        raise RuntimeError(f"Dropout count sum mismatch: {sum(counts)}")
    threshold = pd.read_csv(ROOT / "results/paper_final/threshold/threshold_sensitivity_table.csv")
    n = int(threshold["total_patterns"].iloc[0])
    emp = threshold["empirical_abort_rate"].to_numpy(dtype=float)
    analytical = threshold["analytical_abort_rate"].to_numpy(dtype=float)
    t_values = threshold["threshold"].to_numpy(dtype=int)
    ci = np.asarray([wilson_ci(int(k), n) for k in threshold["empirical_abort_count"]])
    if not (ci[t_values.tolist().index(7), 0] <= 0.1344971776 <= ci[t_values.tolist().index(7), 1]):
        raise RuntimeError("Analytical t=7 probability not inside Wilson CI")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.05))
    colors = ["#999999" if x < 7 else "#0072B2" for x in xs]
    hatches = ["//" if x < 7 else "" for x in xs]
    bars = axes[0].bar(xs, counts, color=colors, edgecolor="0.2", linewidth=0.4)
    for bar, hatch in zip(bars, hatches):
        bar.set_hatch(hatch)
    axes[0].axvline(6.5, color="0.15", linestyle="--", linewidth=1.0)
    axes[0].text(6.45, max(counts) * 0.95, "t = 7", ha="right", va="top", fontsize=8)
    axes[0].set_xlabel("Active clients")
    axes[0].set_ylabel("Logical rounds")
    axes[0].set_xticks(xs)
    axes[0].grid(axis="y", alpha=0.18, linewidth=0.6)
    axes[0].text(0.02, 0.95, "(a)", transform=axes[0].transAxes, va="top", ha="left", fontsize=9)

    axes[1].errorbar(t_values - 0.04, emp, yerr=[emp - ci[:, 0], ci[:, 1] - emp], fmt="o-", color=COLORS["empirical"], capsize=3, linewidth=1.5, markersize=4, label="Empirical")
    axes[1].plot(t_values + 0.04, analytical, "s--", color=COLORS["analytical"], linewidth=1.5, markersize=4, label="Analytical expected")
    axes[1].set_xlabel("Reconstruction threshold t")
    axes[1].set_ylabel("Abort probability")
    axes[1].set_xticks(t_values)
    axes[1].set_ylim(0, max(ci[:, 1].max(), analytical.max()) * 1.18)
    axes[1].grid(axis="y", alpha=0.18, linewidth=0.6)
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].text(0.02, 0.95, "(b)", transform=axes[1].transAxes, va="top", ha="left", fontsize=9)
    fig.tight_layout(w_pad=1.7)
    outputs = save_figure(fig, "fig_dropout_threshold_analysis", timestamp)
    audit["fig_dropout_threshold_analysis"] = {
        "files": outputs,
        "source_files": [
            source_entry("results/paper_final/dropout/pqsecagg_dropout_statistics.json"),
            source_entry("results/paper_final/dropout/pqsecagg_dropout_abort_audit.csv"),
            source_entry("results/paper_final/threshold/threshold_sensitivity_table.csv"),
        ],
        "plotted_quantities": "Active-client distribution over 500 rounds and empirical/analytical threshold abort probabilities.",
        "values": "read from dropout statistics JSON and threshold sensitivity CSV",
        "derived_formulas": "Wilson 95% CI for empirical proportions; no CI for deterministic analytical probabilities",
        "consistency_checks": {
            "active_count_sum": sum(counts),
            "active_count_distribution": dist,
            "t7_wilson_ci": [float(ci[t_values.tolist().index(7), 0]), float(ci[t_values.tolist().index(7), 1])],
            "t7_analytical_inside_ci": True,
            "threshold_counts": threshold.to_dict(orient="records"),
        },
    }
    return outputs


def write_captions() -> str:
    text = r"""\caption{Multi-seed convergence over 50 communication rounds for FedAvg, Flower SecAgg, and PQSecAgg using five common seeds. Curves show the mean across seeds and shaded bands show Student-\(t\) 95\% confidence intervals. Panel (a) reports test accuracy and panel (b) reports macro-F1.}

\caption{Paired predictive-performance differences for PQSecAgg relative to FedAvg and Flower SecAgg over five common seeds. Points show mean paired differences and horizontal intervals show 95\% confidence intervals; the vertical line marks zero difference.}

\caption{Serialized application payload over 50 communication rounds for FedAvg, Flower SecAgg, and PQSecAgg. Parameter-bearing traffic is separated into server-to-client downlink and client-to-server uplink traffic, while secure-aggregation protocol/control traffic is shown separately. Lower-level Flower, Ray, and transport framing are excluded.}

\caption{Compute-profile sensitivity for the analytical resource model. The relative compute coefficients for all device tiers are jointly scaled by multiplier \(\alpha\), while communication bytes, bandwidths, powers, predictive results, and protocol behavior are held fixed. The plotted value is PQSecAgg modeled total time normalized by FedAvg; \(\alpha=1\) is the frozen baseline scenario.}

\caption{PQSecAgg dropout and threshold analysis over 500 logical rounds from 10 deterministic dropout seeds. Panel (a) shows the active-client distribution with production threshold \(t=7\); rounds with fewer than seven active clients abort by threshold. Panel (b) compares empirical abort probabilities with deterministic analytical expectations for \(t \in \{6,7,8\}\), with Wilson 95\% intervals shown for empirical proportions.}

\caption{Supplementary loss convergence over 50 communication rounds for FedAvg, Flower SecAgg, and PQSecAgg using five common seeds. Curves show the mean across seeds and shaded bands show Student-\(t\) 95\% confidence intervals.}
"""
    path = OUT_DIR / "figure_captions.tex"
    path.write_text(text, encoding="utf-8")
    return str(path.relative_to(ROOT))


def write_snippets() -> str:
    text = r"""\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{Figures/results_final/fig_convergence_multiseed.pdf}
  \caption{Multi-seed convergence over 50 communication rounds for FedAvg, Flower SecAgg, and PQSecAgg using five common seeds. Curves show the mean across seeds and shaded bands show Student-\(t\) 95\% confidence intervals. Panel (a) reports test accuracy and panel (b) reports macro-F1.}
  \label{fig:convergence-multiseed}
\end{figure*}

\begin{figure}[t]
  \centering
  \includegraphics[width=\columnwidth]{Figures/results_final/fig_paired_performance.pdf}
  \caption{Paired predictive-performance differences for PQSecAgg relative to FedAvg and Flower SecAgg over five common seeds. Points show mean paired differences and horizontal intervals show 95\% confidence intervals; the vertical line marks zero difference.}
  \label{fig:paired-performance}
\end{figure}

\begin{figure}[t]
  \centering
  \includegraphics[width=\columnwidth]{Figures/results_final/fig_communication_comparison.pdf}
  \caption{Serialized application payload over 50 communication rounds for FedAvg, Flower SecAgg, and PQSecAgg. Parameter-bearing traffic is separated into server-to-client downlink and client-to-server uplink traffic, while secure-aggregation protocol/control traffic is shown separately. Lower-level Flower, Ray, and transport framing are excluded.}
  \label{fig:communication-comparison}
\end{figure}

\begin{figure}[t]
  \centering
  \includegraphics[width=\columnwidth]{Figures/results_final/fig_compute_sensitivity.pdf}
  \caption{Compute-profile sensitivity for the analytical resource model. The relative compute coefficients for all device tiers are jointly scaled by multiplier \(\alpha\), while communication bytes, bandwidths, powers, predictive results, and protocol behavior are held fixed. The plotted value is PQSecAgg modeled total time normalized by FedAvg; \(\alpha=1\) is the frozen baseline scenario.}
  \label{fig:compute-sensitivity}
\end{figure}

\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{Figures/results_final/fig_dropout_threshold_analysis.pdf}
  \caption{PQSecAgg dropout and threshold analysis over 500 logical rounds from 10 deterministic dropout seeds. Panel (a) shows the active-client distribution with production threshold \(t=7\); rounds with fewer than seven active clients abort by threshold. Panel (b) compares empirical abort probabilities with deterministic analytical expectations for \(t \in \{6,7,8\}\), with Wilson 95\% intervals shown for empirical proportions.}
  \label{fig:dropout-threshold}
\end{figure*}
"""
    path = OUT_DIR / "figure_latex_snippets.tex"
    path.write_text(text, encoding="utf-8")
    return str(path.relative_to(ROOT))


def write_audit(audit: dict[str, Any], timestamp: str) -> None:
    outputs = sorted(
        str(p.relative_to(ROOT))
        for p in OUT_DIR.iterdir()
        if p.is_file() and p.name != "figure_generation_audit.json"
    )
    audit["figure_generation"] = {
        "frozen_commit": FROZEN_COMMIT,
        "frozen_tag": FROZEN_TAG,
        "generation_timestamp_utc": timestamp,
        "script": "analysis/final_paper_figures/generate_final_figures.py",
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "dpi_png": 360,
        "statistical_formulas": {
            "student_t_95_ci": "mean +/- t_(0.975, df=4) * sample_sd / sqrt(5)",
            "wilson_95_ci": "standard Wilson score interval with z=1.959963984540054",
            "communication_mb": "decimal MB = bytes / 1,000,000",
        },
        "figure_dimensions_inches": {
            "fig_convergence_multiseed": [7.2, 3.1],
            "fig_paired_performance": [4.2, 2.85],
            "fig_communication_comparison": [4.2, 3.05],
            "fig_compute_sensitivity": [3.45, 2.65],
            "fig_dropout_threshold_analysis": [7.2, 3.05],
            "supp_fig_loss_convergence": [3.45, 2.7],
        },
        "output_hashes": {path: sha256_file(ROOT / path) for path in outputs},
        "reviewer_coverage": {
            "repeated_run_reliability": "fig_convergence_multiseed uses five common seeds and Student-t 95% CI.",
            "statistical_comparison": "fig_paired_performance shows paired differences and 95% CIs.",
            "secure_aggregation_baseline": "Flower SecAgg appears in convergence and communication figures.",
            "communication_overhead": "fig_communication_comparison uses stacked parameter-bearing downlink/uplink and protocol/control payloads only.",
            "resource_assumption_sensitivity": "fig_compute_sensitivity shows normalized dependence on compute coefficients.",
            "client_dropout_robustness": "fig_dropout_threshold_analysis uses all 500 logical rounds.",
            "threshold_behavior": "fig_dropout_threshold_analysis shows empirical and analytical rates for t=6,7,8.",
        },
    }
    (OUT_DIR / "figure_generation_audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timestamp", default=None)
    args = parser.parse_args()
    timestamp = args.timestamp or datetime.now(timezone.utc).isoformat(timespec="seconds")
    ensure_out_dir()

    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    audit: dict[str, Any] = {}
    check_final_rounds(audit)
    fig_convergence(timestamp, audit)
    fig_paired(timestamp, audit)
    fig_communication(timestamp, audit)
    fig_compute_sensitivity(timestamp, audit)
    fig_dropout_threshold(timestamp, audit)
    fig_loss_supp(timestamp, audit)
    captions = write_captions()
    snippets = write_snippets()
    audit["latex_files"] = {
        "captions": {"path": captions, "sha256": sha256_file(ROOT / captions)},
        "snippets": {"path": snippets, "sha256": sha256_file(ROOT / snippets)},
    }
    write_audit(audit, timestamp)


if __name__ == "__main__":
    main()
