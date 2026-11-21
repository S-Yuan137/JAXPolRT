"""Static diagnostic for the plane-parallel Rayleigh scattering benchmark."""

from pathlib import Path

from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import StrMethodFormatter
import numpy as np


_BLUE = "#285173"
_ORANGE = "#bc470a"


def _linear_polarization_percent(stokes):
    intensity, q = stokes.T
    return np.divide(
        100 * q, intensity, out=np.full(intensity.shape, np.nan), where=intensity != 0
    )


def save_rayleigh_slab_figure(path, mu, model, reference, layers, errors):
    """Plot both emergent faces and depth convergence against the reference.

    Negative mu emerges at the lower boundary and positive mu at the upper
    boundary. The final axes of model, reference and errors are ordered I,Q.
    The intensity inputs share their normalization. Errors are maximum
    absolute differences divided by the respective reference peak.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mu = np.asarray(mu, dtype=float)
    order = np.argsort(mu)
    mu = mu[order]
    model = np.asarray(model, dtype=float)[order]
    reference = np.asarray(reference, dtype=float)[order]
    split = np.searchsorted(mu, 0)
    model_mu = np.insert(mu, split, np.nan)
    sampled_sides = [
        indices[np.linspace(0, indices.size - 1, min(indices.size, 7), dtype=int)]
        for indices in (np.flatnonzero(mu < 0), np.flatnonzero(mu > 0))
    ]
    sampled = np.concatenate(sampled_sides)
    layers = np.asarray(layers)
    layer_order = np.argsort(layers)
    layers = layers[layer_order]
    errors = np.asarray(errors)[layer_order]

    with rc_context({"font.size": 10, "axes.titleweight": "semibold"}):
        figure = Figure(figsize=(12.4, 4.4), layout="constrained", facecolor="white")
        FigureCanvasAgg(figure)
        intensity_ax, polarization_ax, convergence_ax = figure.subplots(1, 3)
        figure.suptitle("Polarized Rayleigh transfer in a plane-parallel slab", fontsize=16)

        comparisons = (
            (intensity_ax, model[:, 0], reference[:, 0]),
            (
                polarization_ax, _linear_polarization_percent(model),
                _linear_polarization_percent(reference),
            ),
        )
        for ax, values, expected in comparisons:
            ax.plot(
                model_mu, np.insert(values, split, np.nan), color=_ORANGE,
                linewidth=2.0, label="JAXPolRT",
            )
            ax.plot(
                mu[sampled], expected[sampled], color=_BLUE, linestyle="none", marker="o",
                markerfacecolor="none", markeredgewidth=1.1, markersize=5,
                label="Analytic reference",
            )

        angle_ax = (intensity_ax, polarization_ax)
        intensity_ax.set_title("Emergent intensity")
        intensity_ax.set_ylabel(r"Normalized Stokes $I$")
        intensity_ax.legend(frameon=False)
        polarization_ax.set_title("Emergent linear polarization")
        polarization_ax.set_ylabel(r"$Q/I$ (%)")
        polarization_ax.axhline(0, color="#818b94", linewidth=0.8, zorder=0)
        for ax in angle_ax:
            ax.set_xlabel(r"Direction cosine $\mu$ (− lower face, + upper face)")
            ax.axvline(0, linestyle=":", color="#818b94", linewidth=0.8, zorder=0)
            ax.set_xlim(-1.025, 1.025)
            ax.set_xticks(np.linspace(-1, 1, 5))

        for values, label, color, marker in (
            (errors[:, 0], r"Stokes $I$", _BLUE, "o"),
            (errors[:, 1], r"Stokes $Q$", _ORANGE, "s"),
        ):
            convergence_ax.plot(layers, values, color=color, marker=marker, label=label)
        convergence_ax.set_title("Depth convergence")
        convergence_ax.set_xlabel("Number of depth cells")
        convergence_ax.set_ylabel("Peak-normalized max error")
        convergence_ax.set_xscale("log", base=2)
        if np.all(errors > 0):
            convergence_ax.set_yscale("log")
        else:
            threshold = errors[errors > 0].min(initial=1e-2) / 2
            convergence_ax.set_yscale("symlog", linthresh=threshold)
        convergence_ax.set_xticks(layers)
        convergence_ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.0f}"))
        convergence_ax.legend(frameon=False)
        for ax in (*angle_ax, convergence_ax):
            ax.grid(color="#778691", alpha=0.22, linewidth=0.6)

        figure.savefig(path, dpi=170)
