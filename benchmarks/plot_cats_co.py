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
