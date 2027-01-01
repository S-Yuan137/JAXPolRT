"""Plot M22 spectra, field reversal and the response to density outside the ray."""

import argparse
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np


_TO_KJY_SR = 1e23  # W m^-2 Hz^-1 sr^-1 to kJy sr^-1, no peak normalization
_REFERENCE = "#173f60"
_MODEL = "#bd4c13"
_CONTROL = "#14786c"


def save_figure(arrays, output):
    """Compare the central model and the independent calculation at camera pixel (0, 0)."""
    velocity = arrays["velocity_m_s"] / 1e3
    if velocity.ndim != 1 or not np.isfinite(velocity).all():
        raise ValueError("expected a finite channel velocity vector")

    def spectrum(values, *, unit=_TO_KJY_SR):
        if values.shape != velocity.shape or not np.isfinite(values).all():
            raise ValueError("expected finite spectra on the M22 velocity grid")
        return unit * values

    def compare(axis, estimate, reference, *, unit=_TO_KJY_SR):
        line, = axis.plot(velocity, spectrum(reference, unit=unit), color=_REFERENCE, lw=1.9,
                          label="Independent reference")
        markers, = axis.plot(velocity, spectrum(estimate, unit=unit), color=_MODEL, ls="none", marker="o",
                             ms=4.8, mfc="none", mew=1.2, markevery=2, label="JAXPolRT")
        return line, markers

    figure = Figure(figsize=(12.8, 7.2), layout="constrained", facecolor="white")
    FigureCanvasAgg(figure)
    figure.suptitle("OH 1667 MHz   /   Non-local excitation and Zeeman transfer   /   12 directions", fontsize=16)
    grid = figure.add_gridspec(3, 3, height_ratios=(0.16, 1, 1))
    key = figure.add_subplot(grid[0, :])
    key.set_axis_off()
    axes = [figure.add_subplot(grid[row, col]) for row in (1, 2) for col in range(3)]
    contrast, reference = (arrays[name][:, 0, 0, :] for name in ("contrast", "reference"))
    titles = ("Stokes I contrast", "Stokes Q", "Stokes U", "Stokes V",
              "Longitudinal field reversal", "Off-ray density +1%")
    for index, (axis, title) in enumerate(zip(axes, titles, strict=True)):
        axis.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=9, color="#183343")
        axis.set_ylabel(r"kJy sr$^{-1}$" if index < 5 else r"$\Delta V$ (Jy sr$^{-1}$)")
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color("#a7b8c3")
        axis.grid(axis="y", color="#dae2e9", lw=0.65)
        axis.axhline(0, color="#98a7b0", lw=0.8, zorder=1)
        axis.set_xlim(velocity.min(), velocity.max())
        axis.tick_params(labelsize=9, labelbottom=index >= 3)
        if index < 4:
            compare(axis, contrast[:, index], reference[:, index])

    polarity = axes[4]
    polarity.plot(velocity, spectrum(arrays["longitudinal_v"]), color=_REFERENCE, lw=1.9,
                  label=r"$B_{\rm los}>0$")
    polarity.plot(velocity, spectrum(arrays["reversed_v"]), color=_MODEL, lw=1.9, ls="--",
                  label=r"$B_{\rm los}<0$")
    polarity.plot(velocity, spectrum(arrays["zero_field_v"]), color=_CONTROL, lw=1.7, ls=":",
                  label="Zero field")
    polarity.set_ylabel(r"V (kJy sr$^{-1}$)")
    low, high = polarity.get_ylim()
    polarity.set_ylim(low, high + 0.18 * (high - low))
    polarity.legend(loc="upper center", ncols=3, frameon=False, fontsize=8.6, columnspacing=1.1)

    # The finite response is about four orders of magnitude smaller than V.
    to_jy_sr = 1e26
    reference_line, model = compare(
        axes[5], arrays["delta_v_at_1pct"], arrays["reference_delta_v_at_1pct"], unit=to_jy_sr,
    )
    local, = axes[5].plot(velocity, spectrum(arrays["local_delta_v_at_1pct"], unit=to_jy_sr), ls="--", lw=1.6,
                          color=_CONTROL, label="Local escape probability (response only)")
    key.legend(handles=[reference_line, model, local], ncols=3, loc="center", frameon=False)
    figure.supxlabel(
        "Receding velocity (km s$^{-1}$)    ·    Camera pixel (0, 0)    ·    "
        "Perturbed world cell (0, 0, 1)", fontsize=11,
    )
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrays", required=True, type=Path, help="M22 benchmark NPZ")
    parser.add_argument("--output", required=True, type=Path, help="figure path, e.g. oh_nonlocal.png")
    args = parser.parse_args()
    with np.load(args.arrays, allow_pickle=False) as arrays:
        save_figure(arrays, args.output)


if __name__ == "__main__":
    main()
