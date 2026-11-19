"""Static diagnostics for the CATS polarized-transfer prototype."""

from pathlib import Path

from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np


_TO_MJY_SR = 1.0e20
_INTENSITY_UNIT = r"MJy sr$^{-1}$"
_REFERENCE_COLOR = "#285173"
_JAX_COLOR = "#bc470a"


def _map_colorbar(figure, ax, image, label):
    divider = make_axes_locatable(ax)
    colorbar_axis = divider.append_axes("right", size="4%", pad=0.09)
    return figure.colorbar(image, cax=colorbar_axis, label=label)


def _plot_dust(figure, layout, wavelength_um, jax_map, radmc_map):
    jax_map = _TO_MJY_SR * jax_map[..., :3]
    reference = _TO_MJY_SR * radmc_map[..., :3]
    reference_peaks = np.max(np.abs(reference), axis=(0, 1))
    residual = np.full_like(reference, np.nan)
    np.divide(
        reference - jax_map, reference_peaks, out=residual, where=reference_peaks > 0
    )

    polarization_limit = np.max(np.abs(jax_map[..., 1:])) or 1.0
    residual_limit = np.max(np.abs(residual[np.isfinite(residual)]), initial=0.0) or 1.0
    residual_power = int(np.floor(np.log10(residual_limit)))
    residual_label = "Fraction of reference peak"
    if abs(residual_power) > 2:
        residual_scale = 10.0**residual_power
        residual /= residual_scale
        residual_limit /= residual_scale
        residual_label += rf" ($\times 10^{{{residual_power}}}$)"

    for index, component in enumerate("IQU"):
        ax = figure.add_subplot(layout[0, index])
        if index == 0:
            cmap = "viridis"
            lower = min(0.0, jax_map[..., 0].min())
            upper = np.max(np.abs(jax_map[..., 0])) or 1.0
        else:
            cmap = "RdBu_r"
            lower, upper = -polarization_limit, polarization_limit
        mapped = ax.imshow(
            jax_map[..., index].T,
            origin="lower",
            interpolation="nearest",
            cmap=cmap,
            vmin=lower,
            vmax=upper,
        )
        ax.set_title(f"JAX dust {component} · {wavelength_um:g} µm")
        ax.tick_params(labelbottom=False, labelleft=index == 0)
        if index == 0:
            ax.set_ylabel("y cell")
        _map_colorbar(figure, ax, mapped, _INTENSITY_UNIT)

        ax = figure.add_subplot(layout[1, index], sharex=ax)
        mapped = ax.imshow(
            residual[..., index].T,
            origin="lower",
            interpolation="nearest",
            cmap="RdBu_r",
            vmin=-residual_limit,
            vmax=residual_limit,
        )
        ax.set_title(f"{component} · RADMC-3D − JAX")
        ax.set_xlabel("x cell")
        ax.tick_params(labelleft=index == 0)
        if index == 0:
            ax.set_ylabel("y cell")
        if reference_peaks[index] == 0:
            ax.text(
                0.5, 0.5, "Reference peak is zero", ha="center", va="center",
                transform=ax.transAxes,
            )
        _map_colorbar(figure, ax, mapped, residual_label)


def _plot_zeeman(figure, layout, velocity_kms, jax_cube, reference_cube):
    peak_location = np.unravel_index(
        np.argmax(np.abs(reference_cube[..., 3])), reference_cube.shape[:-1]
    )
    _, x, y = peak_location
    for column, (index, component) in enumerate(((0, "I"), (3, "V"))):
        ax = figure.add_subplot(layout[2, column])
        if index == 3:
            ax.axhline(0, color="#8b9299", linewidth=0.8, zorder=0)
        for cube, color, style, width, label in (
            (reference_cube, _REFERENCE_COLOR, "-", 2.4, "Reference"),
            (jax_cube, _JAX_COLOR, "--", 1.6, "JAX"),
        ):
            ax.plot(
                velocity_kms, _TO_MJY_SR * cube[:, x, y, index],
                color=color, linestyle=style, linewidth=width, label=label,
            )
        ax.set_title(f"Zeeman {component} · peak |V| pixel ({x}, {y})")
        ax.set_xlabel(r"Receding velocity (km s$^{-1}$)")
        ax.set_ylabel(f"{component} ({_INTENSITY_UNIT})")
        ax.grid(alpha=0.23, linewidth=0.6)
        if index == 0:
            ax.legend(frameon=False, fontsize=9)


def _plot_identifiability(figure, layout, inference):
    dust = np.asarray(inference["dust_only_singular_values"])
    joint = np.asarray(inference["joint_singular_values"])
    scale = joint.max(initial=0.0) or 1.0
    values = np.concatenate((dust, joint)) / scale
    positive = values[values > 0]
    linear_threshold = np.clip(positive.min(initial=0.1) / 2, 1.0e-5, 0.05)
    ax = figure.add_subplot(layout[2, 2])
    for singular, label, color, marker in (
        (dust, "Dust only", _REFERENCE_COLOR, "o"),
        (joint, "Dust + Zeeman", _JAX_COLOR, "s"),
    ):
        ax.plot(
            np.arange(1, singular.size + 1), singular / scale,
            color=color, linewidth=1.6, marker=marker, label=label,
        )
    ax.set_yscale("symlog", linthresh=linear_threshold)
    ax.set_ylim(-0.16 * linear_threshold, 1.4 * values.max(initial=1.0))
    ax.set_xticks(np.arange(1, max(dust.size, joint.size) + 1))
    ax.set_title("Local identifiability")
    ax.set_xlabel("Singular-value index")
    ax.set_ylabel("Relative singular value")
    ax.grid(axis="y", alpha=0.23, linewidth=0.6)
    ax.legend(frameon=False, fontsize=9)

    footer = figure.add_subplot(layout[3, :])
    footer.set_axis_off()
    truth, estimate = inference["truth"], inference["recovered"]
    footer.text(
        0.5, 0.5,
        "Recovered (truth)     "
        f"Density scale {estimate['density_scale']:.5f} ({truth['density_scale']:.5f})     "
        f"Sky angle {estimate['sky_angle_deg']:.5f}° ({truth['sky_angle_deg']:.5f}°)     "
        f"Field-strength scale {estimate['field_scale']:.5f} ({truth['field_scale']:.5f})",
        ha="center", va="center",
    )


def save_diagnostics(
    path, wavelengths_um, dust_jax, dust_radmc, velocity_kms, zeeman_jax,
    zeeman_reference, results,
):
    """Save maps, cross-code residuals, a line spectrum and inference diagnostics."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wavelengths_um = np.asarray(wavelengths_um)
    band = np.argmin(np.abs(wavelengths_um - 450.0))

    with rc_context({"font.size": 10, "axes.titleweight": "bold"}):
        figure = Figure(figsize=(13.3, 10.0), layout="constrained", facecolor="white")
        FigureCanvasAgg(figure)
        figure.get_layout_engine().set(rect=(0, 0, 0.95, 1))
        layout = figure.add_gridspec(4, 3, height_ratios=(1.0, 1.0, 0.88, 0.12))
        figure.suptitle("JAXPolRT polarization diagnostics on a CATS MHD snapshot", fontsize=17)
        _plot_dust(
            figure, layout, wavelengths_um[band],
            np.asarray(dust_jax)[band], np.asarray(dust_radmc)[band],
        )
        _plot_zeeman(
            figure, layout, np.asarray(velocity_kms),
            np.asarray(zeeman_jax), np.asarray(zeeman_reference),
        )
        _plot_identifiability(figure, layout, results["inference"])
        figure.savefig(path, dpi=170)
