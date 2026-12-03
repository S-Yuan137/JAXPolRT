"""Static diagnostics for the finite-depth CATS Zeeman example."""

from pathlib import Path

from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
import numpy as np


_TO_MJY_SR = 1e20
_VELOCITY_LABEL = r"Receding velocity (km s$^{-1}$)"
_INTENSITY_LABEL = r"$\Delta I$ (MJy sr$^{-1}$)"
_DEPTH_STYLES = (("#3c6898", "--"), ("#af5510", "-."), ("#17796e", "-"))
_REVERSE = ("#874475", ":")
_NEUTRAL = "#4b5966"


def _reference_points(color, marker="o"):
    return {
        "color": color, "linestyle": "none", "marker": marker,
        "markerfacecolor": "none", "markeredgewidth": 1.2, "markersize": 5.5,
    }


def _sample_channels(intensity, stagger):
    active = np.flatnonzero(np.abs(intensity) > 0.015 * np.max(np.abs(intensity)))
    if active.size == 0:
        active = np.arange(intensity.size)
    stride = max(1, int(np.ceil(active.size / 11)))
    return active[stagger % stride::stride]


def _peak_normalized_error(model, reference):
    error = np.max(np.abs(model - reference), axis=-1)
    peak = np.max(np.abs(reference), axis=-1)
    zero_peak_error = np.where(error == 0, 0.0, np.inf)
    ratios = np.divide(error, peak, out=zero_peak_error, where=peak > 0)
    return np.max(ratios)


def save_zeeman_depth_figure(
    path,
    velocity_kms,
    optical_depths,
    spectra,
    thin_thick,
    reversed_thick,
    ray,
    slab_velocity_kms,
    slab_forward,
    slab_reversed,
    *,
    reference_spectra,
    slab_reference,
    slab_reversed_reference,
):
    """Save CATS depth, layer-order and analytic cold-screen line diagnostics.

    Spectra use continuum-subtracted SI Stokes intensities. Optical depths
    are peak cube depths, while spectra are the selected CATS ray. The CATS
    reference uses SciPy DOP853, and both slab orders use exact circular modes.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    spectra = np.asarray(spectra)
    reference_spectra = np.asarray(reference_spectra)
    velocity_kms = np.asarray(velocity_kms)
    slab_velocity_kms = np.asarray(slab_velocity_kms)
    optical_depths = np.asarray(optical_depths)
    order = np.argsort(optical_depths)
    peak_i = np.max(np.abs(reference_spectra[..., 0]), axis=1)
    intensity_scale = np.where(peak_i > 0, peak_i, 1.0)

    with rc_context({"font.size": 10, "axes.titleweight": "bold"}):
        figure = Figure(figsize=(11.6, 7.5), layout="constrained", facecolor="white")
        FigureCanvasAgg(figure)
        axes = figure.subplots(2, 2)
        figure.suptitle(
            f"Finite-depth Zeeman transfer · CATS ray (x={ray[0]}, y={ray[1]})",
            fontsize=16,
        )

        for stagger, (case, (color, linestyle)) in enumerate(zip(order, _DEPTH_STYLES, strict=True)):
            curve = spectra[case] / intensity_scale[case]
            reference = reference_spectra[case] / intensity_scale[case]
            sampled = _sample_channels(reference[:, 0], stagger)
            style = {"color": color, "linestyle": linestyle, "linewidth": 2.0}
            label = f"{optical_depths[case]:.3g}"
            axes[0, 0].plot(velocity_kms, curve[:, 0], label=label, **style)
            axes[0, 1].plot(velocity_kms, 100.0 * curve[:, 3], **style)
            axes[0, 0].plot(velocity_kms[sampled], reference[sampled, 0], **_reference_points(color))
            axes[0, 1].plot(
                velocity_kms[sampled], 100.0 * reference[sampled, 3], **_reference_points(color),
            )

        axes[0, 0].set_title("Line intensity across optical depths")
        axes[0, 0].set_ylabel(r"$\Delta I$ / peak reference $|\Delta I|$")
        axes[0, 0].legend(title=r"Peak cube $\tau_I$", frameon=False)
        axes[0, 1].set_title("Circular polarization across optical depths")
        axes[0, 1].set_ylabel(r"$\Delta V$ (% of peak reference $|\Delta I|$)")
        axes[0, 1].axhline(0, color="#818b94", linewidth=0.8, zorder=0)
        axes[0, 1].legend(
            handles=[
                Line2D([], [], color=_NEUTRAL, linewidth=2, label="JAXPolRT"),
                Line2D([], [], label="SciPy DOP853", **_reference_points(_NEUTRAL)),
            ], loc="upper right", frameon=False,
        )
        intensity_error = _peak_normalized_error(spectra[..., 0], reference_spectra[..., 0])
        circular_error = _peak_normalized_error(spectra[..., 3], reference_spectra[..., 3])
        axes[0, 1].text(
            0.97, 0.05,
            f"Peak-normalized max difference\nI  {intensity_error:.2e}     V  {circular_error:.2e}",
            ha="right", va="bottom", fontsize=9, color=_NEUTRAL, transform=axes[0, 1].transAxes,
        )

        thick = order[-1]
        for curve, color, linestyle, label in (
            (spectra[thick], *_DEPTH_STYLES[-1], "JAXPolRT finite depth"),
            (thin_thick, _NEUTRAL, "--", "Linear thin approximation"),
            (reversed_thick, *_REVERSE, "Reversed layers"),
        ):
            axes[1, 0].plot(
                velocity_kms,
                _TO_MJY_SR * np.asarray(curve)[:, 0],
                color=color,
                linestyle=linestyle,
                linewidth=2.0,
                label=label,
            )
        thick_reference = reference_spectra[thick, :, 0]
        sampled = _sample_channels(thick_reference, 2)
        axes[1, 0].plot(
            velocity_kms[sampled], _TO_MJY_SR * thick_reference[sampled],
            label="SciPy DOP853", **_reference_points(_DEPTH_STYLES[-1][0]),
        )
        axes[1, 0].set_title(rf"Attenuation and layer order at peak $\tau_I={optical_depths[thick]:.3g}$")
        axes[1, 0].legend(frameon=False)

        for stagger, (curve, reference, color, linestyle, label) in enumerate((
            (slab_forward, slab_reference, *_DEPTH_STYLES[-1], "Cold foreground"),
            (slab_reversed, slab_reversed_reference, *_REVERSE, "Warm foreground"),
        )):
            axes[1, 1].plot(
                slab_velocity_kms,
                _TO_MJY_SR * np.asarray(curve)[:, 0],
                color=color,
                linestyle=linestyle,
                linewidth=2.0,
                label=label,
            )
            reference = np.asarray(reference)[:, 0]
            sampled = _sample_channels(reference, stagger)
            axes[1, 1].plot(
                slab_velocity_kms[sampled], _TO_MJY_SR * reference[sampled],
                **_reference_points(color, marker="s"),
            )
        axes[1, 1].set_title("Two-layer slab self-absorption")
        slab_lines = axes[1, 1].get_legend_handles_labels()[0]
        axes[1, 1].legend(
            handles=[
                *slab_lines,
                Line2D([], [], label="Analytic circular modes", **_reference_points(_NEUTRAL, marker="s")),
            ],
            frameon=False,
        )

        for panel in axes.flat:
            panel.set_xlabel(_VELOCITY_LABEL)
            panel.grid(color="#778691", alpha=0.2, linewidth=0.6)
        for panel in axes[1]:
            panel.set_ylabel(_INTENSITY_LABEL)

        figure.savefig(path, dpi=170)
