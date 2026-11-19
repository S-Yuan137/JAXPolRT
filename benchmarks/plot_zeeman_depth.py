"""Static diagnostics for the finite-depth CATS Zeeman example."""

from pathlib import Path

from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np


_TO_MJY_SR = 1e20
_VELOCITY_LABEL = r"Receding velocity (km s$^{-1}$)"
_INTENSITY_LABEL = r"$\Delta I$ (MJy sr$^{-1}$)"
_DEPTH_STYLES = (("#3c6898", "--"), ("#af5510", "-."), ("#17796e", "-"))
_REVERSE = ("#874475", ":")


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
):
    """Save CATS depth, layer-order and analytic cold-screen line diagnostics.

    Spectra use continuum-subtracted SI Stokes intensities. Optical depths
    are peak cube depths, while spectra are the selected CATS ray.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    spectra = np.asarray(spectra)
    optical_depths = np.asarray(optical_depths)
    order = np.argsort(optical_depths)
    peak_i = np.max(np.abs(spectra[..., 0]), axis=1)
    intensity_scale = np.where(peak_i > 0, peak_i, 1.0)

    with rc_context({"font.size": 10, "axes.titleweight": "bold"}):
        figure = Figure(figsize=(11.6, 7.5), layout="constrained", facecolor="white")
        FigureCanvasAgg(figure)
        axes = figure.subplots(2, 2)
        figure.suptitle(
            f"Finite-depth Zeeman transfer · CATS ray (x={ray[0]}, y={ray[1]})",
            fontsize=16,
        )

        for case, (color, linestyle) in zip(order, _DEPTH_STYLES, strict=True):
            curve = spectra[case] / intensity_scale[case]
            style = {"color": color, "linestyle": linestyle, "linewidth": 2.0}
            label = f"{optical_depths[case]:.3g}"
            axes[0, 0].plot(velocity_kms, curve[:, 0], label=label, **style)
            axes[0, 1].plot(velocity_kms, 100.0 * curve[:, 3], **style)

        axes[0, 0].set_title("Line intensity across optical depths")
        axes[0, 0].set_ylabel(r"$\Delta I$ / peak $|\Delta I|$")
        axes[0, 0].legend(title=r"Peak cube $\tau_I$", frameon=False)
        axes[0, 1].set_title("Circular polarization across optical depths")
        axes[0, 1].set_ylabel(r"$\Delta V$ (% of peak $|\Delta I|$)")
        axes[0, 1].axhline(0, color="#818b94", linewidth=0.8, zorder=0)

        thick = order[-1]
        for curve, color, linestyle, label in (
            (spectra[thick], *_DEPTH_STYLES[-1], "Finite-depth transfer"),
            (thin_thick, "#4b5966", "--", "Linear thin approximation"),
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
        axes[1, 0].set_title(rf"Attenuation and layer order at peak $\tau_I={optical_depths[thick]:.3g}$")
        axes[1, 0].legend(frameon=False)

        for curve, color, linestyle, label in (
            (slab_forward, *_DEPTH_STYLES[-1], "Cold foreground"),
            (slab_reversed, *_REVERSE, "Warm foreground"),
        ):
            axes[1, 1].plot(
                slab_velocity_kms,
                _TO_MJY_SR * np.asarray(curve)[:, 0],
                color=color,
                linestyle=linestyle,
                linewidth=2.0,
                label=label,
            )
        axes[1, 1].set_title("Two-layer slab self-absorption")
        axes[1, 1].legend(frameon=False)

        for panel in axes.flat:
            panel.set_xlabel(_VELOCITY_LABEL)
            panel.grid(color="#778691", alpha=0.2, linewidth=0.6)
        for panel in axes[1]:
            panel.set_ylabel(_INTENSITY_LABEL)

        figure.savefig(path, dpi=170)
