"""Static image, spectrum and visibility diagnostics for the CATS observation."""

from pathlib import Path

from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patheffects import Normal, Stroke
import numpy as np


_TO_MJY_PER_SR = 1e20
_INTENSITY_COLOR = "#b15214"
_CIRCULAR_COLOR = "#007c76"
_REFERENCE_COLOR = "#285173"
_AXIS_COLOR = "#75828c"
_VELOCITY_LABEL = r"Receding velocity (km s$^{-1}$)"


def _reference_indices(profile):
    amplitude = np.abs(profile)
    active = np.flatnonzero(amplitude >= 0.02 * amplitude.max())
    return active[np.linspace(0, active.size - 1, min(active.size, 11), dtype=int)]


def _peak_normalized_error(model, reference):
    peak = np.max(np.abs(reference))
    difference = np.max(np.abs(model - reference))
    if peak > 0:
        return difference / peak
    return 0.0 if difference == 0 else np.inf


def _map(axis, data, title, pixel, cmap, vmin, vmax):
    image = axis.imshow(data.T, origin="lower", interpolation="nearest", cmap=cmap, vmin=vmin, vmax=vmax)
    axis.set_title(title)
    axis.set_xlabel("x pixel")
    marker, = axis.plot(
        *pixel, color="white", marker="o", markerfacecolor="none", markersize=6, markeredgewidth=1.3,
    )
    marker.set_path_effects([Stroke(linewidth=2.7, foreground="#203039"), Normal()])
    return image


def _spectrum(axis, component, velocity, channel, model, reference, color):
    model, reference = _TO_MJY_PER_SR * model, _TO_MJY_PER_SR * reference
    indices = _reference_indices(reference)
    axis.plot(velocity, model, color=color, linewidth=2, label="JAXPolRT")
    axis.plot(
        velocity[indices], reference[indices], color=_REFERENCE_COLOR, linestyle="none",
        marker="o", markersize=5, markeredgewidth=1.2, markerfacecolor="none", label="Reference",
    )
    axis.axvline(velocity[channel], color=_AXIS_COLOR, linewidth=0.9, linestyle=":", zorder=0)
    axis.set_title(f"Stokes {component} at marked pixel")
    axis.set_xlabel(_VELOCITY_LABEL)
    axis.set_ylabel(rf"{component} (MJy sr$^{{-1}}$)")
    axis.legend(frameon=False, fontsize=8)


def _visibility_panel(axis, uv_distance, model, reference):
    amplitudes = np.abs(np.stack((model, reference)))
    for component, name, color, marker in ((0, "I", _INTENSITY_COLOR, "o"), (1, "V", _CIRCULAR_COLOR, "s")):
        axis.plot(
            uv_distance, amplitudes[0, :, component], color=color, linestyle="none",
            marker=marker, markersize=2.7, label=f"JAXPolRT {name}",
        )
        axis.plot(
            uv_distance, amplitudes[1, :, component], color=color, linestyle="none",
            marker=marker, markersize=5.5, markeredgewidth=1.15, markerfacecolor="none", label=f"Reference {name}",
        )
    positive = amplitudes[amplitudes > 0]
    if positive.size and positive.max() > 20 * positive.min():
        axis.set_yscale("symlog", linthresh=max(positive.min() / 2, positive.max() * 1e-9))
    axis.set_title("Mid-channel visibility amplitudes")
    axis.set_xlabel(r"Projected uv distance (k$\lambda$)")
    axis.set_ylabel("Amplitude (Jy)")
    axis.legend(loc="lower left", frameon=False, fontsize=8)


def save_observation_figure(
    path, velocity_kms, native_i, observed_cube, reference_cube, uv_distance_klambda,
    visibility_jy, reference_visibility_jy,
):
    """Save matched native/observed Stokes maps, spectra and sampled visibilities.

    The native intensity map corresponds to the middle observed channel.
    Images and line spectra arrive in SI, and the complex visibilities in Jy.
    """
    path = Path(path)
    velocity = np.asarray(velocity_kms)
    native_i = np.asarray(native_i)
    model, reference = np.asarray(observed_cube), np.asarray(reference_cube)
    uv_distance = np.asarray(uv_distance_klambda)
    vis, ref_vis = np.asarray(visibility_jy), np.asarray(reference_visibility_jy)
    channel = velocity.size // 2

    circular = np.abs(reference[..., 3])
    peak_signal = circular if circular.any() else np.abs(reference[..., 0])
    _, x, y = np.unravel_index(np.argmax(peak_signal), peak_signal.shape)
    pixel = (x, y)
    intensities = _TO_MJY_PER_SR * np.stack((native_i, model[channel, ..., 0]))
    lower_i = min(0.0, intensities.min())
    upper_i = max(0.0, intensities.max())
    midpoint_v = _TO_MJY_PER_SR * model[channel, ..., 3]
    v_limit = np.max(np.abs(midpoint_v)) or 1.0
    complex_errors = [_peak_normalized_error(vis[..., i], ref_vis[..., i]) for i in (0, 3)]

    with rc_context({"font.size": 10, "axes.titleweight": "bold"}):
        figure = Figure(figsize=(12.7, 7.6), layout="constrained", facecolor="white")
        FigureCanvasAgg(figure)
        layout = figure.add_gridspec(3, 3, height_ratios=(1, 1, 0.085))
        figure.suptitle("CATS finite-depth Zeeman observation", fontsize=16)
        maps = [figure.add_subplot(layout[0, index]) for index in range(3)]
        _map(maps[0], intensities[0], "Native I", pixel, "viridis", lower_i, upper_i)
        observed_i = _map(maps[1], intensities[1], "Observed I", pixel, "viridis", lower_i, upper_i)
        observed_v = _map(maps[2], midpoint_v, "Observed V", pixel, "RdBu_r", -v_limit, v_limit)
        maps[0].set_ylabel("y pixel")
        for axis in maps[1:]:
            axis.tick_params(labelleft=False)
        figure.colorbar(observed_i, ax=maps[:2], label=r"I (MJy sr$^{-1}$)", shrink=0.84)
        figure.colorbar(observed_v, ax=maps[2], label=r"V (MJy sr$^{-1}$)", shrink=0.84)

        spectrum_i = figure.add_subplot(layout[1, 0])
        spectrum_v = figure.add_subplot(layout[1, 1], sharex=spectrum_i)
        visibility = figure.add_subplot(layout[1, 2])
        _spectrum(spectrum_i, "I", velocity, channel, model[:, x, y, 0], reference[:, x, y, 0], _INTENSITY_COLOR)
        _spectrum(spectrum_v, "V", velocity, channel, model[:, x, y, 3], reference[:, x, y, 3], _CIRCULAR_COLOR)
        spectrum_v.axhline(0, color=_AXIS_COLOR, linewidth=0.8, zorder=0)
        _visibility_panel(visibility, uv_distance, vis[channel][:, [0, 3]], ref_vis[channel][:, [0, 3]])
        for axis in (spectrum_i, spectrum_v, visibility):
            axis.grid(color=_AXIS_COLOR, alpha=0.22, linewidth=0.6)

        caption = figure.add_subplot(layout[2, :])
        caption.set_axis_off()
        caption.text(
            0.5, 0.45,
            rf"Map and visibility channel $v_r={velocity[channel]:+.3f}$ km s$^{{-1}}$"
            f"   ·   Max peak-normalized complex errors over the band  I {complex_errors[0]:.2e}  /  V {complex_errors[1]:.2e}",
            ha="center", va="center", fontsize=9, color="#3c4d5b",
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=170)
