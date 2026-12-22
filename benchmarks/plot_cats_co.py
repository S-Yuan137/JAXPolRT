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


def save_p0(report, output):
    """Show the sensitivity to the chosen comparison mesh alongside measured cost."""
    fig = Figure(figsize=(11, 5.8), dpi=160)
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 3, sharex="col")
    fig.subplots_adjust(top=.78, bottom=.1, left=.18, right=.96, wspace=.18, hspace=.32)
    fig.suptitle("CO spatial controls    |    Four methods on the same gas", fontsize=15, y=.98)
    y = np.arange(4)[::-1]
    methods = ("central", "quadrature", "surface", "combined")
    labels = ("Central", "Four chords", "Surface", "Both")
    colors = ["#777982", "#136d9a", "#ae5427", "#087664"]
    for row, (model, title) in enumerate((("cats", "CATS"), ("smooth", "Smooth"))):
        data = report["models"][model]
        for col, (metric, name) in enumerate((("max_mean_relative", "Mean W discrepancy (%)"),
                                              ("max_response_relative", "Response discrepancy (%)"),
                                              (None, "Forward + JVP (s)"))):
            ax = axes[row, col]
            if metric:
                for i, key in enumerate(("relative_to_ref10", "relative_to_ref8")):
                    values = [100 * data[key][method][metric] for method in methods]
                    if i == 0:
                        ax.barh(y, values, height=.45, color=colors)
                    else:
                        ax.scatter(values, y, marker="|", linewidths=2, s=175, color="#151e2d", zorder=3)
                ax.set_xlim(left=0)
            else:
                times = [data["cases"][method]["forward_jvp"]["median_s"] for method in methods]
                ax.barh(y, times, height=.45, color=colors)
                for pos, time in zip(y, times):
                    ax.text(time + max(times)*.03, pos, f"{time:.2f}", va="center", fontsize=9)
                ax.set_xlim(0, max(ax.get_xlim()[1], 1.28*max(times)))
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#dce3ec", lw=.7)
            ax.xaxis.set_major_locator(MaxNLocator(5))
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.tick_params(length=0, pad=4)
            ax.set_yticks(y, labels if col == 0 else [""] * len(y))
            if row == 0:
                ax.set_title(name, fontsize=11, pad=11)
        axes[row, 0].set_ylabel(title, labelpad=13, weight="bold", fontsize=12)
    fig.text(.5, .882, "Bars compare with 10³ graded cells. Black ticks compare with 8³. "
             "Timing uses synchronized warm calls.", ha="center", color="#46566c", fontsize=10)
    fig.savefig(output)


def save_layers(report, output):
    """Separate small consecutive changes from agreement with the graded mesh."""
    fig = Figure(figsize=(11, 6.5), dpi=155)
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 3, sharey="row")
    fig.subplots_adjust(top=.79, bottom=.13, left=.105, right=.98, wspace=.12, hspace=.27)
    fig.suptitle("CO surface refinement    |    Changes relative to M23 limits", y=.97, fontsize=15)
    limits = report["targets"]
    series = (("mean", "Mean W", "#137366", "o"), ("bright_p95", "Bright P95", "#2164ad", "s"),
              ("response", "Abundance response", "#bf5227", "^"))
    for row, (cloud, name) in enumerate((("cats", "CATS"), ("smooth", "Smooth"))):
        data = report["models"][cloud]
        reference = [x for key in ("skin_first", "middle_first") for x in data[key]["steps"][-2:]]
        changes = []
        for col, (items, labels, title) in enumerate((
            (reference, ["10→S", "S→14", "10→M", "M→14"], "Graded steps  ·  8 chords"),
            (data["adaptive"]["steps"], ["6→8", "8→10", "10→12", "12→14", "14→16"], "Optical steps  ·  4 chords"),
            (data["relative_to_ref14"][:6], ["6", "8", "10", "12", "14", "16"], "Optical vs graded 14³"),
        )):
            ax = axes[row, col]
            x = np.arange(len(items))
            ax.axhspan(1e-6, 1, color="#edf5f2")
            ax.axhline(1, color="#51657b", lw=1.1, ls="--")
            for i, (key, label, color, marker) in enumerate(series):
                y = [d[f"max_{key}_relative"] / limits[key] for d in items]
                changes.extend(y)
                ax.plot(x + .17 * (i - 1), y, marker=marker, ms=6, ls="none", color=color,
                        label=f"{label} / {100 * limits[key]:.0f}%")
            ax.set_yscale("log")
            ax.set_xticks(x, labels, fontsize=9)
            ax.set_xlim(-.5, len(items) - .5)
            if col == 0:
                ax.axvline(1.5, color="#c5d3de", lw=1)
                ax.set_ylabel(name + "\nChange / limit")
            if not row:
                ax.set_title(title, pad=10, fontsize=11)
            ax.grid(axis="y", color="#bdcbd6", lw=.5, alpha=.7)
            ax.spines[["top", "right"]].set_visible(False)
        axes[row, 0].set_ylim(min(.5, min(changes) / 1.5), max(2., max(changes) * 1.45))
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(.5, .915))
    fig.text(.5, .033, "S and M are 12³ grids with a new cut at 1/128 and 1/16 respectively.  "
             "Shading marks changes below each limit.", ha="center", fontsize=10, color="#46566c")
    fig.savefig(output)
