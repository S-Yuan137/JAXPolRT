"""CO spectra, integrated line ratios and optical depths for the CATS benchmark."""

from pathlib import Path

from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patheffects import Normal, Stroke
import numpy as np


_LIGHT_SPEED = 299_792_458.0
_BOLTZMANN = 1.380649e-23
_MODEL_COLOR = "#156c76"
_REFERENCE_COLOR = "#173544"
_LTE_COLOR = "#ab4c24"
_LINES = (r"CO $J=1\to0$", r"CO $J=2\to1$")


def _representative_ray(reference):
    integrated_strength = np.sum(np.abs(reference), axis=1)
    median = np.median(integrated_strength, axis=(1, 2), keepdims=True)
    peak = integrated_strength.max(axis=(1, 2), keepdims=True)
    deviation = np.divide(
        integrated_strength - median, peak,
        out=np.zeros_like(integrated_strength), where=peak > 0,
    )
    distance = np.sum(deviation**2, axis=0)
    return np.unravel_index(distance.argmin(), distance.shape)


def _plot_profile(axis, velocity, model, reference, lte):
    axis.axhline(0, color="#63707a", alpha=0.7, linewidth=0.8, zorder=0)
    axis.plot(velocity, lte, color=_LTE_COLOR, linestyle="--", linewidth=1.7)
    axis.plot(velocity, model, color=_MODEL_COLOR, linewidth=1.9)
    active = np.flatnonzero(np.abs(reference) >= 0.015 * np.max(np.abs(reference)))
    positions = np.linspace(0, active.size - 1, min(12, active.size), dtype=int)
    samples = active[positions]
    axis.plot(
        velocity[samples], reference[samples], color=_REFERENCE_COLOR, linestyle="none",
        marker="o", markerfacecolor="none", markeredgewidth=1.05, markersize=4.7,
    )
    axis.set_ylabel(r"$\Delta T_\mathrm{B}$ (K, RJ)")
    axis.grid(color="#657782", alpha=0.25, linewidth=0.55)


def _plot_map(axis, values, x, y, *, cmap, vmin, vmax):
    image = axis.imshow(
        values.T, origin="lower", interpolation="nearest", cmap=cmap, vmin=vmin, vmax=vmax,
    )
    marker, = axis.plot(x, y, "wo", fillstyle="none", markersize=5.5, markeredgewidth=1.25)
    marker.set_path_effects([Stroke(linewidth=2.4, foreground="#162332"), Normal()])
    axis.set_ylabel("y pixel")
    return image


def save_co_nonlte_figure(
    path, velocity_m_s, rest_hz, spectra, reference, lte_spectra, integrated_ratio, lte_ratio, depth,
):
    """Save both CO lines at one representative ray and compare the sky maps.

    Spectra and cumulative optical depths have shape (2, nfreq, nx, ny).
    The spectra are background-subtracted SI specific intensities. Positive
    velocity in m/s is toward the observer. The ratio maps are integrated
    Rayleigh–Jeans brightness ratios W(2–1)/W(1–0), with invalid pixels as NaN.
    """
    velocity = np.asarray(velocity_m_s, dtype=float)
    rest = np.asarray(rest_hz)
    model, reference, lte = map(np.asarray, (spectra, reference, lte_spectra))
    peak_tau = np.asarray(depth).max(axis=1)
    x, y = _representative_ray(reference)
    frequency = rest[:, None] * (1 + velocity[None, :] / _LIGHT_SPEED)
    to_rj = _LIGHT_SPEED**2 / (2 * _BOLTZMANN * frequency**2)
    ratio_maps = np.ma.masked_invalid(np.stack((integrated_ratio, lte_ratio)))
    finite_ratios = ratio_maps.compressed()
    ratio_min, ratio_max = (finite_ratios.min(), finite_ratios.max()) if finite_ratios.size else (0, 1)
    tau_max = float(max(peak_tau.max(), 0)) or 1.0

    with rc_context({"font.size": 10, "axes.titleweight": "bold"}):
        figure = Figure(figsize=(13.0, 7.3), layout="constrained", facecolor="white")
        FigureCanvasAgg(figure)
        layout = figure.add_gridspec(3, 3, height_ratios=(0.12, 1, 1), width_ratios=(1.35, 1, 1))
        figure.suptitle("CO excitation and finite-depth transfer in the CATS crop", fontsize=15)
        key = figure.add_subplot(layout[0, :])
        key.set_axis_off()
        key.legend(
            handles=[
                Line2D([], [], color=_MODEL_COLOR, label="JAXPolRT non-LTE"),
                Line2D([], [], color=_REFERENCE_COLOR, linestyle="none", marker="o",
                       markerfacecolor="none", label="Independent non-LTE reference"),
                Line2D([], [], color=_LTE_COLOR, linestyle="--", label="LTE excitation"),
            ],
            loc="center", ncols=3, frameon=False, fontsize=9,
        )

        profile_axes, ratio_axes, tau_axes = [], [], []
        for i, line in enumerate(_LINES):
            profile = figure.add_subplot(layout[i + 1, 0])
            ratio_axis = figure.add_subplot(layout[i + 1, 1])
            tau_axis = figure.add_subplot(layout[i + 1, 2])
            profile_axes.append(profile)
            ratio_axes.append(ratio_axis)
            tau_axes.append(tau_axis)

            _plot_profile(
                profile, velocity / 1e3, model[i, :, x, y] * to_rj[i],
                reference[i, :, x, y] * to_rj[i], lte[i, :, x, y] * to_rj[i],
            )
            profile.set_title(f"{line} · ray ({x}, {y})")
            ratio_image = _plot_map(
                ratio_axis, ratio_maps[i], x, y, cmap="viridis", vmin=ratio_min, vmax=ratio_max,
            )
            tau_image = _plot_map(tau_axis, peak_tau[i], x, y, cmap="magma", vmin=0, vmax=tau_max)
            ratio_axis.set_title(("Non-LTE line ratio", "LTE line ratio")[i])
            tau_axis.set_title(rf"{line} · peak $\tau_I$")

        for axes in (profile_axes, ratio_axes, tau_axes):
            axes[0].tick_params(axis="x", labelbottom=False)
        profile_axes[-1].set_xlabel(r"LOS velocity toward observer (km s$^{-1}$)")
        ratio_axes[-1].set_xlabel("x pixel")
        tau_axes[-1].set_xlabel("x pixel")
        figure.colorbar(ratio_image, ax=ratio_axes, shrink=0.88, label=r"$W_{2\to1}/W_{1\to0}$")
        figure.colorbar(tau_image, ax=tau_axes, shrink=0.88, label=r"$\max_v\tau_I$")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, format="png", dpi=175)
