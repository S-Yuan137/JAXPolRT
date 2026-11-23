"""Diagnostic spectra for blended CN Zeeman lines."""

from pathlib import Path

from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
import numpy as np


_CN_REFERENCE_HZ = 113.490985e9
_TO_RJ_K = 299_792_458.0**2 / (2 * 1.380649e-23 * _CN_REFERENCE_HZ**2)
_MODEL_COLOR = "#126978"
_REFERENCE_COLOR = "#183a4a"
_NO_DISPERSION_COLOR = "#a24927"
_POLARIZATION_COLORS = ("#196f8a", "#9a4424", "#795cb0")
_VELOCITY_LABEL = r"Velocity toward observer (km s$^{-1}$)"


def _diagnostic_units(values):
    peak = float(np.max(np.abs(values)))
    if peak < 1e-3:
        return 1e6, "µK"
    if peak < 0.1:
        return 1e3, "mK"
    return 1.0, "K"


def _axis_style(axis):
    axis.axhline(0, color="#667681", linewidth=0.75, alpha=0.75, zorder=0)
    axis.grid(color="#657782", alpha=0.24, linewidth=0.6)


def save_anomalous_figure(
    path, velocity_kms, full, reference, no_dispersion, line1_only, line2_only, boundary, overlap_velocity_kms,
):
    """Plot the central overlap window and the effect of transfer approximations.

    Inputs are absolute IQUV spectra in SI with shape (channel, 4). The
    supplied velocity grid can span separated windows. The panels show
    contrasts relative to the incident Stokes vector and use Rayleigh–Jeans
    brightness at the CN reference frequency.
    """
    velocity = np.asarray(velocity_kms, dtype=float)
    spectra = tuple(np.asarray(values, dtype=float) for values in (
        full, reference, no_dispersion, line1_only, line2_only,
    ))
    if velocity.ndim != 1 or any(values.shape != (velocity.size, 4) for values in spectra):
        raise ValueError("expected one velocity vector and matching (channel, 4) Stokes spectra")
    incident = np.broadcast_to(np.asarray(boundary, dtype=float), spectra[0].shape)
    window = np.abs(velocity - overlap_velocity_kms) <= 1.1
    if np.count_nonzero(window) < 2:
        raise ValueError("the diagnostic needs two or more channels near the overlap velocity")
    velocity = velocity[window]
    model, truth, zero_rho, alone1, alone2 = (
        (values[window] - incident[window]) * _TO_RJ_K for values in spectra
    )
    dispersion_change = model - zero_rho
    blend_change = model[:, 0] - alone1[:, 0] - alone2[:, 0]
    samples = np.linspace(0, velocity.size - 1, min(14, velocity.size), dtype=int)

    with rc_context({"font.size": 10, "axes.titleweight": "bold"}):
        figure = Figure(figsize=(11.1, 8.6), layout="constrained", facecolor="white")
        FigureCanvasAgg(figure)
        figure.suptitle("Overlapping CN Zeeman lines", fontsize=16)
        layout = figure.add_gridspec(4, 2, height_ratios=(0.15, 1, 1, 0.88))
        key = figure.add_subplot(layout[0, :])
        key.set_axis_off()
        key.legend(
            handles=[
                Line2D([], [], color=_MODEL_COLOR, label="JAXPolRT"),
                Line2D([], [], color=_REFERENCE_COLOR, linestyle="none", marker="o",
                       markerfacecolor="none", label="Independent reference"),
                Line2D([], [], color=_NO_DISPERSION_COLOR, linestyle="--", label="Zero magneto-optical terms"),
            ],
            loc="center", ncols=3, frameon=False, fontsize=9,
        )
        for component, stokes in enumerate("IQUV"):
            axis = figure.add_subplot(layout[1 + component // 2, component % 2])
            factor, unit = _diagnostic_units(
                np.stack((model[:, component], truth[:, component], zero_rho[:, component])),
            )
            axis.plot(velocity, factor * zero_rho[:, component], color=_NO_DISPERSION_COLOR,
                      linestyle="--", linewidth=1.55)
            axis.plot(velocity, factor * model[:, component], color=_MODEL_COLOR, linewidth=1.85)
            axis.plot(
                velocity[samples], factor * truth[samples, component], color=_REFERENCE_COLOR,
                linestyle="none", marker="o", markerfacecolor="none", markeredgewidth=1.05, markersize=4.3,
            )
            axis.set_title(f"Stokes {stokes}")
            axis.set_ylabel(rf"$\Delta T_{{\mathrm{{B}},{stokes}}}$ ({unit}, RJ)")
            axis.tick_params(axis="x", labelbottom=False)
            _axis_style(axis)

        blending = figure.add_subplot(layout[3, 0])
        factor, unit = _diagnostic_units(blend_change)
        blending.plot(velocity, factor * blend_change, color=_MODEL_COLOR, linewidth=1.8)
        blending.set_title("Joint transfer minus sum of line contrasts")
        blending.set_ylabel(rf"Stokes I difference ({unit}, RJ)")
        _axis_style(blending)

        dispersion = figure.add_subplot(layout[3, 1])
        factor, unit = _diagnostic_units(dispersion_change[:, 1:])
        for component, (color, stokes) in enumerate(zip(_POLARIZATION_COLORS, "QUV", strict=True), start=1):
            dispersion.plot(velocity, factor * dispersion_change[:, component], color=color, linewidth=1.5, label=stokes)
        dispersion.set_title("Effect of magneto-optical terms")
        dispersion.set_ylabel(f"Polarized difference ({unit}, RJ)")
        dispersion.legend(loc="best", ncols=3, frameon=False, fontsize=8)
        _axis_style(dispersion)
        for axis in (blending, dispersion):
            axis.set_xlabel(_VELOCITY_LABEL)

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, format="png", dpi=170)
