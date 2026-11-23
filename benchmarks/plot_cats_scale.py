"""Compare molecular and dust observables for three views of the CATS cloud."""

from pathlib import Path

from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patheffects import Normal, Stroke
from matplotlib.ticker import MaxNLocator
import numpy as np


_LIGHT_SPEED = 299_792_458.0
_BOLTZMANN = 1.380649e-23
_CO_COLORS = ("#34627f", "#ae532d")
_OH_COLOR = "#156771"
_VIEWS = (("x", "y", "z"), ("y", "z", "x"), ("z", "x", "y"))


def _brightness_conversion(frequencies, velocity, n_lines):
    frequency = np.asarray(frequencies, dtype=float)
    if frequency.shape == (() if n_lines == 1 else (n_lines,)):
        frequency = frequency[..., None] * (1 + velocity / _LIGHT_SPEED)
    expected = velocity.shape if n_lines == 1 else (n_lines, velocity.size)
    if frequency.shape != expected or np.any(frequency <= 0):
        raise ValueError("expected positive channel frequencies or one rest frequency per transition")
    return _LIGHT_SPEED**2 / (2 * _BOLTZMANN * frequency[..., None, None]**2)


def _limits(values):
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 0.0, 1.0
    lower, upper = finite.min(), finite.max()
    return lower, upper if lower < upper else lower + 1.0


def _sample_indices(profile):
    threshold = 0.02 * np.max(np.abs(profile))
    active = np.flatnonzero(np.abs(profile) >= threshold)
    positions = np.linspace(0, active.size - 1, min(11, active.size), dtype=int)
    return active[positions]


def _profile(axis, velocity, model, reference, color):
    axis.plot(velocity, model, color=color, linewidth=1.6)
    if reference is not None:
        samples = _sample_indices(reference)
        axis.plot(
            velocity[samples], reference[samples], color=color, linestyle="none",
            marker="o", markerfacecolor="none", markeredgewidth=1.0, markersize=4.0,
        )


def _format_profile(axis):
    axis.axhline(0, color="#6d7d83", alpha=0.55, linewidth=0.7, zorder=0)
    axis.grid(color="#6d7d83", alpha=0.23, linewidth=0.5)
    axis.yaxis.set_major_locator(MaxNLocator(nbins=5))


def _plot_map(axis, values, ray, *, cmap, limits):
    image = axis.imshow(
        values.T, origin="lower", interpolation="nearest", cmap=cmap, vmin=limits[0], vmax=limits[1],
    )
    mark, = axis.plot(*ray, "wo", markerfacecolor="none", markersize=5, markeredgewidth=1.1)
    mark.set_path_effects([Stroke(linewidth=2.2, foreground="#21343d"), Normal()])
    axis.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    axis.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    return image


def save_cats_scale_figure(
    path, velocity_m_s, co_frequencies_hz, oh_frequencies_hz, co, dust, oh,
    *, co_reference=None, oh_reference=None, polarized_sample_step=8,
):
    """Save comparable maps and spectra across +x, +y and +z views.

    Input CO and OH line observables are background-subtracted SI intensities.
    The dust Stokes cube is ordered 450 then 850 µm. Velocity increases toward
    the observer. The OH reference samples rays at the specified stride in
    both sky coordinates. The signed OH first moment uses the centroid of
    the absolute line intensity as its velocity origin.
    """
    velocity = np.asarray(velocity_m_s, dtype=float)
    co, dust, oh = map(np.asarray, (co, dust, oh))
    if velocity.ndim != 1 or velocity.size < 2 or np.any(np.diff(velocity) <= 0):
        raise ValueError("velocity_m_s must be an increasing vector with at least two entries")
    nx, ny = co.shape[-2:]
    if (
        co.shape != (3, 2, velocity.size, nx, ny) or dust.shape != (3, 2, nx, ny, 4)
        or oh.shape != (3, velocity.size, nx, ny, 4)
    ):
        raise ValueError("expected three views of CO, dust and OH on the same sky grid")
    if co_reference is not None and np.shape(co_reference) != co.shape:
        raise ValueError("co_reference must match the full CO model cube")
    if polarized_sample_step < 1:
        raise ValueError("polarized_sample_step must be positive")
    sample_step = polarized_sample_step if oh_reference is not None else 1
    if oh_reference is not None and np.shape(oh_reference) != oh[:, :, ::sample_step, ::sample_step, :].shape:
        raise ValueError("oh_reference must have the sky grid sampled at polarized_sample_step")

    co_rj = _brightness_conversion(co_frequencies_hz, velocity, n_lines=2)
    oh_rj = _brightness_conversion(oh_frequencies_hz, velocity, n_lines=1)
    km_s = velocity / 1e3
    co_brightness = co * co_rj
    co_integral = np.trapezoid(co_brightness, x=km_s, axis=2)
    significant_co = np.abs(co_integral[:, 0]) > np.max(np.abs(co_integral[:, 0])) * 1e-6
    co_ratio = np.divide(
        co_integral[:, 1], co_integral[:, 0],
        out=np.full_like(co_integral[:, 0], np.nan), where=significant_co,
    )
    dust_i, dust_q, dust_u, _ = np.moveaxis(dust[:, 1], -1, 0)
    dust_fraction = np.divide(
        100 * np.hypot(dust_q, dust_u), dust_i, out=np.full_like(dust_i, np.nan), where=dust_i > 0,
    )

    oh_brightness_i = np.abs(oh[..., 0] * oh_rj)
    oh_brightness_v = oh[..., 3] * oh_rj * 1e3
    oh_integral = np.trapezoid(oh_brightness_i, x=km_s, axis=1)
    velocity_grid = km_s[None, :, None, None]
    centroid = np.divide(
        np.trapezoid(oh_brightness_i * velocity_grid, x=km_s, axis=1), oh_integral,
        out=np.zeros_like(oh_integral), where=oh_integral > 0,
    )
    v_moment = np.trapezoid(
        oh_brightness_v * (velocity_grid - centroid[:, None]), x=km_s, axis=1,
    )
    v_depth = np.max(np.abs(v_moment)) or 1.0
    v_peak = np.max(np.abs(oh_brightness_v)) or 1.0
    sampled_peak = np.max(np.abs(oh_brightness_v[:, :, ::sample_step, ::sample_step]), axis=1)
    if oh_reference is not None:
        oh_reference_v = np.asarray(oh_reference)[..., 3] * oh_rj * 1e3
        v_peak = max(v_peak, np.max(np.abs(oh_reference_v)))
    else:
        oh_reference_v = None
    co_reference_brightness = None if co_reference is None else np.asarray(co_reference) * co_rj

    maps = (
        (co_ratio, "viridis", _limits(co_ratio), "CO integrated line ratio\n" r"$W_{2\to1}/W_{1\to0}$"),
        (dust_fraction, "cividis", _limits(dust_fraction), "Dust 850 µm\nLinear polarization (%)"),
        (v_moment, "RdBu_r", (-v_depth, v_depth), "OH 1667 MHz Stokes V moment\n[mK (km/s)²]"),
    )
    co_min, co_max = _limits(co_brightness)
    co_padding = 0.04 * (co_max - co_min)
    with rc_context({"font.size": 9.5, "axes.titleweight": "bold"}):
        figure = Figure(figsize=(13.2, 10.6), layout="constrained", facecolor="white")
        FigureCanvasAgg(figure)
        layout = figure.add_gridspec(
            6, 4, height_ratios=(0.15, 1, 1, 1, 0.065, 0.76), width_ratios=(1, 1, 1, 1.38),
        )
        figure.suptitle("Molecular and dust observables across the CATS cloud", fontsize=16)
        guide = figure.add_subplot(layout[0, :])
        guide.set_axis_off()
        key = [
            Line2D([], [], color=_OH_COLOR, linewidth=1.6, label="JAXPolRT OH"),
            Line2D([], [], color=_CO_COLORS[0], linewidth=1.6, label=r"JAXPolRT CO $1\to0$"),
            Line2D([], [], color=_CO_COLORS[1], linewidth=1.6, label=r"JAXPolRT CO $2\to1$"),
        ]
        if oh_reference is not None or co_reference is not None:
            key.append(Line2D(
                [], [], color="#263d48", linestyle="none", marker="o", markerfacecolor="none",
                label="Independent reference",
            ))
        guide.legend(handles=key, loc="center", frameon=False, ncols=len(key))
        co_layout = layout[-1, :].subgridspec(1, 3)
        for index, (view, x_axis, y_axis) in enumerate(_VIEWS):
            plane = sampled_peak[index]
            margin = int(min(plane.shape) > 2)
            candidate = plane[margin:plane.shape[0] - margin, margin:plane.shape[1] - margin]
            target = np.percentile(candidate, 75)
            distance = np.abs(candidate - target)
            i, j = (int(pixel) + margin for pixel in np.unravel_index(np.argmin(distance), candidate.shape))
            ray = (i * sample_step, j * sample_step)
            x, y = ray
            for column, (data, cmap, limits, title) in enumerate(maps):
                axis = figure.add_subplot(layout[index + 1, column])
                image = _plot_map(axis, data[index], ray, cmap=cmap, limits=limits)
                if index == 0:
                    axis.set_title(title)
                axis.set_xlabel(f"{x_axis} pixel")
                if column == 0:
                    axis.set_ylabel(f"+{view} view · {y_axis} pixel")
                else:
                    axis.tick_params(labelleft=False)
                if index == len(_VIEWS) - 1:
                    colorbar_axis = figure.add_subplot(layout[-2, column])
                    figure.colorbar(image, cax=colorbar_axis, orientation="horizontal")
            polarization = figure.add_subplot(layout[index + 1, 3])
            oh_profile = None if oh_reference_v is None else oh_reference_v[index, :, i, j]
            _profile(polarization, km_s, oh_brightness_v[index, :, x, y], oh_profile, _OH_COLOR)
            _format_profile(polarization)
            polarization.set_title(f"OH Stokes V · +{view} ray {ray}")
            polarization.set_ylim(-1.1 * v_peak, 1.1 * v_peak)
            polarization.set_ylabel(r"$T_{\mathrm{B},V}$ (mK, RJ)")
            if index == len(_VIEWS) - 1:
                polarization.set_xlabel(r"Velocity toward observer (km s$^{-1}$)")
            else:
                polarization.tick_params(labelbottom=False)

            co_axis = figure.add_subplot(co_layout[0, index])
            for line, color in enumerate(_CO_COLORS):
                co_profile = None if co_reference_brightness is None else co_reference_brightness[index, line, :, x, y]
                _profile(co_axis, km_s, co_brightness[index, line, :, x, y], co_profile, color)
            _format_profile(co_axis)
            co_axis.set_title(f"CO spectra · +{view} ray {ray}")
            co_axis.set_xlabel(r"Velocity toward observer (km s$^{-1}$)")
            co_axis.set_ylim(co_min - co_padding, co_max + co_padding)
            if index == 0:
                co_axis.set_ylabel(r"$\Delta T_\mathrm{B}$ (K, RJ)")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, format="png", dpi=160)
