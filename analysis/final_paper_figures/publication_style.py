from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt


METHOD_LABELS = {
    "fedavg": "FedAvg",
    "flower_secagg": "Flower SecAgg",
    "pqsecagg": "PQSecAgg",
}


# Okabe-Ito-derived, colorblind-safe triad. Chosen so the three hues remain
# separable by luminance alone when desaturated to grayscale (fedavg is
# near-black/dark, flower_secagg is a mid-value vermillion, pqsecagg is a
# darker blue) -- verified by converting rendered PNGs to grayscale.
# Line/marker redundancy is kept alongside color so the encoding survives
# black-and-white printing even if hue reproduction fails entirely.
METHOD_STYLES = {
    "fedavg": {
        "color": "#1A1A1A",
        "linestyle": "-",
        "marker": "o",
        "label": METHOD_LABELS["fedavg"],
    },
    "flower_secagg": {
        "color": "#D55E00",
        "linestyle": "--",
        "marker": "s",
        "label": METHOD_LABELS["flower_secagg"],
    },
    "pqsecagg": {
        "color": "#0072B2",
        "linestyle": "-",
        "marker": "^",
        "label": METHOD_LABELS["pqsecagg"],
    },
}


# Communication stack components are identity-of-*traffic-type*, not
# identity-of-method, so they intentionally use their own small palette
# rather than reusing METHOD_STYLES colors. The two parameter-bearing
# components share one neutral hue and are distinguished by fill alpha
# alone (solid fills, boundary stays legible from the alpha step); hatching
# is reserved as a sparing accent on the protocol/control segment only,
# since that is the single component that carries the security-relevant
# story (post-quantum key-agreement overhead) rather than raw model bytes.
COMM_STYLES = {
    "parameter_downlink": {
        "color": "#595959",
        "alpha": 0.45,
        "edgecolor": "#1A1A1A",
        "hatch": "",
        "label": "Downlink (params.)",
    },
    "parameter_uplink": {
        "color": "#595959",
        "alpha": 0.80,
        "edgecolor": "#1A1A1A",
        "hatch": "",
        "label": "Uplink (params.)",
    },
    "protocol_control": {
        "color": METHOD_STYLES["pqsecagg"]["color"],
        "alpha": 1.0,
        "edgecolor": "#1A1A1A",
        "hatch": "///",
        "label": "Protocol/control",
    },
}


# Preferred font matches the Computer Modern family used by the LaTeX body
# text so figures read as part of the same document rather than pasted-in
# matplotlib defaults, with a clean degrade path if it is not installed on
# the rendering machine. matplotlib silently falls through this list (with
# a findfont warning) rather than ever hard-failing, and DejaVu Sans is
# listed only as the terminal safety net -- it is never the intended target.
FONT_PRIMARY = "Latin Modern Sans"
FONT_FALLBACKS = ("TeX Gyre Heros", "Liberation Sans", "DejaVu Sans")
FONT_STACK = (FONT_PRIMARY, *FONT_FALLBACKS)

INK = "#1A1A1A"


@dataclass(frozen=True)
class FigureStyle:
    font_family: str = FONT_PRIMARY
    font_fallback_chain: tuple[str, ...] = FONT_STACK
    axis_label_size: float = 9.5
    tick_label_size: float = 8.5
    legend_size: float = 8.5
    panel_label_size: float = 9.5
    annotation_size: float = 8.5
    line_width: float = 1.5
    marker_size: float = 4.5
    spine_width: float = 0.7
    grid_width: float = 0.5
    grid_color: str = "#E0E0E0"
    ink_color: str = INK
    ci_alpha: float = 0.16
    dpi: int = 600


STYLE = FigureStyle()


def apply_publication_style() -> FigureStyle:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": list(STYLE.font_fallback_chain),
            "font.size": STYLE.tick_label_size,
            "axes.labelsize": STYLE.axis_label_size,
            "axes.labelcolor": STYLE.ink_color,
            "xtick.labelsize": STYLE.tick_label_size,
            "ytick.labelsize": STYLE.tick_label_size,
            "xtick.color": STYLE.ink_color,
            "ytick.color": STYLE.ink_color,
            "legend.fontsize": STYLE.legend_size,
            "axes.linewidth": STYLE.spine_width,
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.edgecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.titlelocation": "left",
            "hatch.linewidth": 0.6,
        }
    )
    return STYLE


def finish_axis(ax, *, grid_axis: str | None = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(STYLE.spine_width)
        ax.spines[side].set_color(STYLE.ink_color)
    ax.tick_params(width=STYLE.spine_width, length=3.0, color=STYLE.ink_color)
    if grid_axis:
        ax.grid(
            axis=grid_axis,
            color=STYLE.grid_color,
            linewidth=STYLE.grid_width,
            alpha=1.0,
            zorder=0,
        )
        ax.set_axisbelow(True)


def panel_label(ax, label: str) -> None:
    ax.text(
        0.015,
        0.985,
        label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=STYLE.panel_label_size,
        fontweight="normal",
        color=STYLE.ink_color,
    )


def side_legend(fig, ax_or_axes, *, x: float = 1.0, **kwargs) -> None:
    """Place a shared legend to the right of the plot area(s), out of data
    space and off the top/bottom margins.

    Collects handles/labels from one axis (or the first of several with any),
    so a single legend can represent styles shared across multi-panel
    figures instead of repeating (and risking overlap) inside each panel.
    """
    axes = ax_or_axes if hasattr(ax_or_axes, "__len__") else [ax_or_axes]
    handles, labels = [], []
    for ax in axes:
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            break
    fig.legend(
        handles,
        labels,
        loc="center left",
        bbox_to_anchor=(x, 0.5),
        ncol=1,
        frameon=False,
        handlelength=1.4,
        **kwargs,
    )
