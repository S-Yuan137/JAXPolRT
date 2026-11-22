"""Static diagnostics for the three-dimensional Gaussian dust cylinder."""

from pathlib import Path

from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patheffects import Normal, Stroke
import numpy as np


_JAX_COLOR = "#ad4f12"
_REFERENCE_COLOR = "#285173"
_BRIGHTNESS_FRACTION = 0.01
_X_LABEL = r"$x/r_0$"
_Y_LABEL = r"$y/r_0$"
_INTENSITY_LABEL = r"$I/I_\mathrm{peak,RADMC}$"


def _reference_indices(available):
    offsets = np.linspace(0, available.size - 1, min(available.size, 13), dtype=int)
    return available[offsets]


def _draw_cut(axis, x, model, reference, sampled, label, style="-", marker="o"):
    axis.plot(x, model, color=_JAX_COLOR, linewidth=2, linestyle=style, label=f"JAXPolRT {label}")
    axis.plot(
        x[sampled], reference[sampled], color=_REFERENCE_COLOR, linewidth=0,
        marker=marker, markersize=5, markeredgewidth=1.2, markerfacecolor="none",
        label=f"RADMC-3D {label}",
    )


def save_gaussian_cylinder_figure(path, jax_image, radmc_image, cell_size_over_radius):
    """Plot matched SI Stokes images in (x, y, IQUV) layout, with +Q along x.

    The intensity shares the RADMC-3D peak scale. Both polarization images
    use the same brightness mask, and the cuts cross a central y pixel.
    """
    path = Path(path)
    images = np.stack((jax_image, radmc_image))
    if images.ndim != 4 or images.shape[-1] != 4 or not np.isfinite(images).all():
        raise ValueError("expected finite matched (nx, ny, 4) Stokes images")
    if not np.isfinite(cell_size_over_radius) or cell_size_over_radius <= 0:
        raise ValueError("cell_size_over_radius must be positive and finite")

    intensity = images[..., 0]
    peak = intensity[1].max()
    if peak <= 0:
        raise ValueError("the reference image must have a positive peak intensity")
    normalized = intensity / peak
    mask = (normalized >= _BRIGHTNESS_FRACTION).all(axis=0)
    polarization = np.divide(
        100.0 * images[..., 1:3], intensity[..., None],
        out=np.full_like(images[..., 1:3], np.nan, dtype=float), where=mask[None, ..., None],
    )
    q_limit = max(np.max(np.abs(polarization[:, mask, 0]), initial=0), 1e-3)

    nx, ny = intensity.shape[1:]
    x_extent = nx * cell_size_over_radius / 2
    y_extent = ny * cell_size_over_radius / 2
    extent = (-x_extent, x_extent, -y_extent, y_extent)
    x = (np.arange(nx) + 0.5) * cell_size_over_radius - x_extent
    row = (ny - 1) // 2
    cut_y = (row + 0.5) * cell_size_over_radius - y_extent
    cut_location = rf"$y/r_0={cut_y:+.3f}$"

    with rc_context({"font.size": 10, "axes.titleweight": "bold"}):
        figure = Figure(figsize=(12.4, 7.9), layout="constrained", facecolor="white")
        FigureCanvasAgg(figure)
        layout = figure.add_gridspec(3, 3, height_ratios=(1, 1, 0.07), width_ratios=(1, 1, 1.25))
        figure.suptitle("Gaussian dust cylinder · thermal emission and scattered light", fontsize=16)

        for i, (values, title, bar_label, colormap, limits) in enumerate((
            (normalized, "I", _INTENSITY_LABEL, "viridis", (min(0.0, normalized.min()), normalized.max())),
            (polarization[..., 0], "Q/I", r"$Q/I$ (%)", "RdBu_r", (-q_limit, q_limit)),
        )):
            maps = [figure.add_subplot(layout[i, j]) for j in range(2)]
            for axis, image, solver in zip(maps, values, ("JAXPolRT", "RADMC-3D"), strict=True):
                mapped = axis.imshow(
                    np.ma.masked_invalid(image.T), extent=extent, origin="lower", interpolation="nearest",
                    cmap=colormap, vmin=limits[0], vmax=limits[1],
                )
                axis.set_facecolor("#ebedf0")
                axis.set_title(f"{solver} · {title}")
                axis.set_xlabel(_X_LABEL)
                axis.axhline(
                    cut_y, color="white", linewidth=0.8, linestyle=":",
                    path_effects=[Stroke(linewidth=1.7, foreground="#3b4650"), Normal()],
                )
            maps[0].set_ylabel(_Y_LABEL)
            maps[1].tick_params(labelleft=False)
            figure.colorbar(mapped, ax=maps, label=bar_label, shrink=0.84)

        intensity_axis = figure.add_subplot(layout[0, 2])
        _draw_cut(
            intensity_axis, x, normalized[0, :, row], normalized[1, :, row],
            _reference_indices(np.arange(nx)), "I",
        )
        intensity_axis.set_title(f"Intensity cut at {cut_location}")
        intensity_axis.set_ylabel(_INTENSITY_LABEL)
        intensity_axis.legend(frameon=False, fontsize=9)

        polarization_axis = figure.add_subplot(layout[1, 2])
        sampled = _reference_indices(np.flatnonzero(mask[:, row]))
        for index, component, style, marker in ((0, "Q/I", "-", "o"), (1, "U/I", "--", "s")):
            _draw_cut(
                polarization_axis, x, polarization[0, :, row, index], polarization[1, :, row, index],
                sampled, component, style, marker,
            )
        polarization_axis.set_title(f"Polarization cut at {cut_location}")
        polarization_axis.set_ylabel("Signed polarization (%)")
        polarization_axis.axhline(0, color="#818b94", linewidth=0.8, zorder=0)
        polarization_axis.legend(
            frameon=False, fontsize=8, ncols=2, loc="upper center", bbox_to_anchor=(0.5, -0.18),
        )

        for axis in (intensity_axis, polarization_axis):
            axis.set_xlabel(_X_LABEL)
            axis.set_xlim(-x_extent, x_extent)
            axis.grid(color="#778691", alpha=0.22, linewidth=0.6)

        caption = figure.add_subplot(layout[2, :])
        caption.set_axis_off()
        caption.text(
            0.5, 0.45,
            f"Polarization is shown where both intensities are at least {_BRIGHTNESS_FRACTION:.0%} "
            "of the RADMC-3D peak. Dotted lines mark the cuts.",
            ha="center", va="center", fontsize=9, color="#425260",
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=170)
