"""Background-subtracted Stokes spectra and optical depth for the OH benchmark."""

from pathlib import Path

from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patheffects import Normal, Stroke
import numpy as np


_LIGHT_SPEED = 299792458.0
_BOLTZMANN = 1.380649e-23
_BACKGROUNDS = (("#a34322", "-", "o"), ("#176283", "--", "s"))


def _sample_reference(profile, offset):
    indices = np.flatnonzero(np.abs(profile) >= 0.015 * np.max(np.abs(profile)))
    if indices.size <= 12:
        return indices
    positions = np.linspace(0, indices.size - 2, 12, dtype=int) + offset
    return indices[positions]


def _spectrum(axis, velocity, model, reference):
    for case, (color, linestyle, marker) in enumerate(_BACKGROUNDS):
        samples = _sample_reference(reference[case], case)
        axis.plot(velocity, model[case], color=color, linestyle=linestyle, linewidth=1.8)
        axis.plot(
            velocity[samples], reference[case, samples], color=color, linestyle="none",
            marker=marker, markerfacecolor="none", markeredgewidth=1.1, markersize=4.7,
        )
    axis.axhline(0, color="#6b747b", alpha=0.65, linewidth=0.8, zorder=0)
    axis.grid(color="#657782", alpha=0.25, linewidth=0.55)


def save_oh_figure(path, velocity_m_s, stokes, reference, tau, background_temperatures_k, rest_frequencies_hz):
    """Save both transitions for the same CATS ray and two incident backgrounds.

    Stokes cubes have shape (2, 2, nfreq, nx, ny, 4) in background-subtracted
    SI specific intensity. The frequency coordinates follow a common velocity
    axis in m/s, positive towards the observer. The scalar optical-depth cube
    has shape (2, nfreq, nx, ny).
    """
    velocity = np.asarray(velocity_m_s)
    frequency = np.asarray(rest_frequencies_hz)
    model, reference = np.asarray(stokes), np.asarray(reference)
    peak_tau = np.asarray(tau).max(axis=1)

    # Give each transition the same influence in selecting one common ray.
    circular = np.abs(reference[..., 3]).max(axis=(1, 2))
    line_peaks = circular.max(axis=(1, 2), keepdims=True)
    relative = np.divide(circular, line_peaks, out=np.zeros_like(circular), where=line_peaks > 0)
    informative = relative.sum(axis=0) if line_peaks.any() else peak_tau.sum(axis=0)
    x, y = np.unravel_index(np.argmax(informative), informative.shape)

    channel_frequency = frequency[:, None] * (1 + velocity[None, :] / _LIGHT_SPEED)
    to_rj = (_LIGHT_SPEED**2 / (2 * _BOLTZMANN * channel_frequency**2))[:, None, :, None]
    model = model[:, :, :, x, y, :] * to_rj
    reference = reference[:, :, :, x, y, :] * to_rj
    max_circular = np.max(np.abs(reference[..., 3]))
    v_scale, v_unit = (1e6, "µK") if max_circular < 1e-3 else (1e3, "mK")

    with rc_context({"font.size": 10, "axes.titleweight": "bold"}):
        figure = Figure(figsize=(12.0, 7.2), layout="constrained", facecolor="white")
        FigureCanvasAgg(figure)
        layout = figure.add_gridspec(3, 3, height_ratios=(0.14, 1, 1), width_ratios=(1, 1, 0.81))
        figure.suptitle("OH emission and absorption through the CATS molecular-cloud crop", fontsize=15)
        key = figure.add_subplot(layout[0, :])
        key.set_axis_off()
        handles = []
        for temperature, (color, linestyle, marker) in zip(background_temperatures_k, _BACKGROUNDS, strict=True):
            handles.append(Line2D([], [], color=color, linestyle=linestyle, label=f"JAXPolRT · {temperature:g} K"))
            handles.append(Line2D(
                [], [], color=color, linestyle="none", marker=marker, markerfacecolor="none",
                label=f"Independent reference · {temperature:g} K",
            ))
        key.legend(handles=handles, loc="center", ncols=4, frameon=False, fontsize=9, title="Incident background")

        maps = []
        vmax = float(peak_tau.max()) or 1.0
        for line, rest in enumerate(frequency):
            intensity = figure.add_subplot(layout[line + 1, 0])
            polarization = figure.add_subplot(layout[line + 1, 1], sharex=intensity)
            optical_depth = figure.add_subplot(layout[line + 1, 2])
            maps.append(optical_depth)
            _spectrum(intensity, velocity / 1e3, model[line, ..., 0], reference[line, ..., 0])
            _spectrum(polarization, velocity / 1e3, v_scale * model[line, ..., 3], v_scale * reference[line, ..., 3])
            intensity.set_title(f"{rest / 1e6:.3f} MHz · Stokes I")
            polarization.set_title(f"{rest / 1e6:.3f} MHz · Stokes V")
            intensity.set_ylabel(r"$\Delta T_{\mathrm{B},I}$ (K, RJ)")
            polarization.set_ylabel(rf"$T_{{\mathrm{{B}},V}}$ ({v_unit}, RJ)")
            for panel in (intensity, polarization):
                if line == 0:
                    panel.tick_params(axis="x", labelbottom=False)
                else:
                    panel.set_xlabel(r"LOS velocity toward observer (km s$^{-1}$)")

            image = optical_depth.imshow(
                peak_tau[line].T, origin="lower", interpolation="nearest", cmap="magma", vmin=0, vmax=vmax,
            )
            marker, = optical_depth.plot(x, y, "wo", markerfacecolor="none", markersize=6, markeredgewidth=1.3)
            marker.set_path_effects([Stroke(linewidth=2.5, foreground="#162332"), Normal()])
            optical_depth.set_title(rf"Peak $\tau_I$ · ray ({x}, {y})")
            optical_depth.set_ylabel("y pixel")
            if line == 0:
                optical_depth.tick_params(axis="x", labelbottom=False)
            else:
                optical_depth.set_xlabel("x pixel")
        figure.colorbar(image, ax=maps, shrink=0.88, label=r"$\max_v\tau_I$")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, format="png", dpi=175)
