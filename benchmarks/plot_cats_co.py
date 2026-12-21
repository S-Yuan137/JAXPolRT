"""Plot M23 integrated CO contrast and its signed change at a common aperture."""

from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import numpy as np

from .cats_co_metrics import area_average


# 1 MJy sr^-1 km s^-1 = 1e-17 W m^-2 Hz^-1 sr^-1 m s^-1.
_UNIT = r"MJy sr$^{-1}$ km s$^{-1}$"


def save_figure(w_before, w_after, output, *, before_label, after_label, line=1, pixels_per_side=None):
    """Display each signed LOS with the projected world coordinates in pixel units."""
    n = pixels_per_side
    if n is None:
        n = min(np.shape(w_before)[-1], np.shape(w_after)[-1])
    before, after = (area_average(w, n)[:, line] for w in (w_before, w_after))
    change = (after - before) * 1e17
    value = after * 1e17
    limit = np.max(np.abs(change))
    figure = Figure(figsize=(11, 7.6), layout="constrained")
    FigureCanvasAgg(figure)
    figure.suptitle(f"CO({line + 1}–{line})    /    {before_label}  →  {after_label}", fontsize=16)
    axes = figure.subplots(2, 3)
    for col, (los, x, y) in enumerate(("xyz", "yzx", "zxy")):
        axes[0, col].set_title(f"LOS −{los}", fontsize=13)
        for ax in axes[:, col]:
            ax.set_xlabel(f"+{x} pixel")
            ax.set_ylabel(f"+{y} pixel")
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        image = axes[0, col].imshow(
            value[col].T, origin="lower", interpolation="nearest", cmap="viridis",
            vmin=value.min(), vmax=value.max(),
        )
        delta = axes[1, col].imshow(
            change[col].T, origin="lower", interpolation="nearest", cmap="RdBu_r",
            vmin=-limit, vmax=limit,
        )
    figure.colorbar(image, ax=axes[0], label=f"W after  [{_UNIT}]", shrink=0.9)
    figure.colorbar(delta, ax=axes[1], label=f"W after − W before  [{_UNIT}]", shrink=0.9)
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)


def save_spatial_budget(report, output):
    """Signed increments share one normalization and response pixel per view and line."""
    fig = Figure(figsize=(10.5, 6.8), dpi=155)
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2, sharex=True, sharey="row")
    fig.subplots_adjust(top=.82, bottom=.12, left=.09, right=.98, wspace=.08, hspace=.13)
    fig.suptitle("CO spatial refinement    |    8³ → 16³ cells, 16 directions", fontsize=15, y=.977)
    terms = (
        ("split_same_gas", "Re-solve unchanged gas", "#3766a4"),
        ("direct_gas", "Direct gas effect", "#cc672b"),
        ("excitation_feedback", "Excitation feedback", "#008578"),
    )
    x = np.arange(6)
    for col, model in enumerate(("cats", "smooth")):
        data = report["nonlocal"][model]["4x4"]["16"]["budget"]
        axes[0, col].set_title(("CATS", "Smooth cloud")[col], weight="bold", fontsize=12)
        for row, metric in enumerate(("mean_percent", "response_percent_at_total_peak")):
            ax = axes[row, col]
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#e1e6eb", linewidth=.7)
            ax.axhline(0, color="#4a5663", linewidth=.85)
            ax.axvline(2.5, color="#a0a8b3", linestyle=":", linewidth=1)
            for i, (term, label, color) in enumerate(terms):
                values = np.array(data[term][metric]).T.ravel()
                ax.bar(x + .24 * (i - 1), values, .22, color=color, label=label)
            total = np.array(data["total"][metric]).T.ravel()
            ax.scatter(x, total, marker="D", s=33, facecolors="#151d2c", edgecolors="white",
                       linewidths=.7, label="Total", zorder=4)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.tick_params(length=0, pad=6)
            ax.yaxis.set_major_locator(MaxNLocator(6))
            ax.set_xticks(x, ["−x", "−y", "−z"] * 2)
            ax.margins(y=.12)
        for i, line in enumerate(("CO(1–0)", "CO(2–1)")):
            axes[1, col].text(.25 + .5 * i, -.22, line, transform=axes[1, col].transAxes, ha="center")
    axes[0, 0].set_ylabel("Change in mean W (%)")
    axes[1, 0].set_ylabel("Change in dW/ds at\npeak difference (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="upper center", bbox_to_anchor=(.5, .933), frameon=False)
    fig.savefig(output)
