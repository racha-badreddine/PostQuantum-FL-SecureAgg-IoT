from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager as fm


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


# ---------------------------------------------------------------------------
# Typeface
# ---------------------------------------------------------------------------
# The manuscript's workflow figures and table text are set in Arial, so every
# data figure must be too. Arial is the only intended target.
#
# Why this is strict now: the earlier style listed "Latin Modern Sans" first
# and let matplotlib silently fall through to DejaVu Sans when it was not
# installed. That is exactly how DejaVu Sans ended up embedded in the
# submitted PDF. `resolve_font()` therefore never falls through silently:
#   * Arial found                -> used.
#   * Arial missing              -> raises if require_arial=True, otherwise
#                                   falls back to a *metric-identical* Arial
#                                   clone (Liberation Sans / Arimo) with a loud
#                                   warning, and the audit JSON records which
#                                   font was actually embedded.
#   * nothing suitable installed -> raises. DejaVu Sans is never used.
FONT_PRIMARY = "Arial"
FONT_METRIC_CLONES = ("Liberation Sans", "Arimo")


def _family_available(name: str) -> bool:
    return any(f.name == name for f in fm.fontManager.ttflist)


def resolve_font(require_arial: bool = False) -> tuple[str, bool]:
    """Return (family_name, is_true_arial)."""
    if _family_available(FONT_PRIMARY):
        return FONT_PRIMARY, True
    if require_arial:
        raise RuntimeError(
            "Arial is not installed on this machine (required for the manuscript "
            "figures). Install Arial or run this script on a machine that has it."
        )
    for clone in FONT_METRIC_CLONES:
        if _family_available(clone):
            warnings.warn(
                f"Arial not found; using metric-compatible '{clone}' instead. "
                "Layout is identical, but the PDF will embed this font, NOT Arial. "
                "Re-run on a machine with Arial for the final submission files.",
                stacklevel=2,
            )
            return clone, False
    raise RuntimeError("Neither Arial nor a metric-compatible clone (Liberation Sans / Arimo) is installed.")


def font_file(family: str) -> str:
    return fm.findfont(fm.FontProperties(family=family), fallback_to_default=False)


def embedded_pdf_fonts(pdf_path: Path) -> list[str]:
    """Names of the fonts embedded in a matplotlib-written PDF (fonttype 42)."""
    raw = Path(pdf_path).read_bytes()
    names = {m.group(1).decode("latin-1") for m in re.finditer(rb"/FontName\s*/[A-Z]{6}\+([^\s/>\]]+)", raw)}
    return sorted(names)


INK = "#1A1A1A"

# Physical width of every data figure. This equals the manuscript's \textwidth
# (measured from the submitted PDF: text column 166.1 pt -> 560.9 pt = 394.8 pt
# = 5.48 in). Every figure PDF is exported at EXACTLY this width, with no tight
# bounding-box crop, so that \includegraphics[width=\textwidth] is a 1:1 placement.
# A 1:1 placement is what guarantees the same point size on every figure; the
# inconsistent text sizes in the submitted PDF came from figures drawn at
# 3.5-7 in and then scaled by different factors in LaTeX.
FIGURE_WIDTH_IN = 5.48


@dataclass(frozen=True)
class FigureStyle:
    font_family: str = FONT_PRIMARY
    axis_label_size: float = 10.0
    tick_label_size: float = 9.0
    legend_size: float = 9.0
    panel_label_size: float = 10.5
    annotation_size: float = 9.0
    line_width: float = 2.0
    marker_size: float = 6.5
    spine_width: float = 0.9
    tick_length: float = 3.8
    grid_width: float = 0.6
    grid_color: str = "#DADADA"
    ink_color: str = INK
    ci_alpha: float = 0.16
    edge_width: float = 0.9
    cap_size: float = 3.5
    dpi: int = 600
    figure_width_in: float = FIGURE_WIDTH_IN


STYLE = FigureStyle()


def apply_publication_style(require_arial: bool = False) -> FigureStyle:
    family, _ = resolve_font(require_arial)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [family],
            "font.size": STYLE.tick_label_size,
            "axes.labelsize": STYLE.axis_label_size,
            "axes.labelcolor": STYLE.ink_color,
            "axes.labelpad": 4.0,
            "xtick.labelsize": STYLE.tick_label_size,
            "ytick.labelsize": STYLE.tick_label_size,
            "xtick.color": STYLE.ink_color,
            "ytick.color": STYLE.ink_color,
            "xtick.major.pad": 3.0,
            "ytick.major.pad": 3.0,
            "legend.fontsize": STYLE.legend_size,
            "axes.linewidth": STYLE.spine_width,
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.edgecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "mathtext.fontset": "custom",
            "mathtext.rm": family,
            "mathtext.it": f"{family}:italic",
            "mathtext.bf": f"{family}:bold",
            "axes.unicode_minus": True,
            "axes.titlelocation": "left",
            "hatch.linewidth": 0.8,
        }
    )
    return STYLE


def set_margins(fig, *, left: float, right: float, bottom: float, top: float, **kwargs) -> None:
    """Place the axes block using absolute margins in inches, so the layout is
    deterministic and the exported figure keeps its exact physical size."""
    w, h = fig.get_size_inches()
    fig.subplots_adjust(
        left=left / w,
        right=1.0 - right / w,
        bottom=bottom / h,
        top=1.0 - top / h,
        **kwargs,
    )


def finish_axis(ax, *, grid_axis: str | None = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(STYLE.spine_width)
        ax.spines[side].set_color(STYLE.ink_color)
    ax.tick_params(width=STYLE.spine_width, length=STYLE.tick_length, color=STYLE.ink_color)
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
        0.0,
        1.0,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=STYLE.panel_label_size,
        fontweight="bold",
        color=STYLE.ink_color,
    )
