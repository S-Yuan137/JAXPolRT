"""Plot sky-plane continuum polarization and signed Zeeman field maps."""

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
import numpy as np


_PC_M = 3.085677581491367e16
_MJY_PER_SI_INTENSITY = 1e20
_MICROGAUSS_PER_TESLA = 1e10


def _geometry(shape, pixel_size_m, camera_axes_in_world):
    width = np.asarray(pixel_size_m) / _PC_M
    if width.shape != (2,) or len(camera_axes_in_world) != 3:
        raise ValueError("Expected two pixel sizes and three signed camera axes")
    nx, ny = shape
    hx, hy = np.asarray(shape) * width / 2
    x = (np.arange(nx) + 0.5 - nx / 2) * width[0]
    y = (np.arange(ny) + 0.5 - ny / 2) * width[1]
    labels = []
    for camera, world in zip("xy", camera_axes_in_world[:2], strict=True):
        direction = world.replace("-", "−")
        labels.append(f"Camera {camera} [pc] ({direction} in simulation)")
    return (x, y), (-hx, hx, -hy, hy), labels


def _plot(ax, values, extent, cmap, **limits):
    return ax.imshow(
        np.ma.masked_invalid(values).T, extent=extent, origin="lower",
        cmap=cmap, interpolation="nearest", **limits,
    )


def _range(*values):
    finite = np.concatenate([np.abs(image[np.isfinite(image)]) for image in values])
    return float(finite.max()) if finite.size and finite.max() > 0 else 1.0


def _axis_labels(axes, labels):
    for ax in axes[-1]:
        ax.set_xlabel(labels[0])
    for ax in axes[:, 0]:
        ax.set_ylabel(labels[1])


def _electric_vectors(ax, coordinates, angle):
    x, y = coordinates
    sx, sy = max(1, x.size // 15), max(1, y.size // 18)
    dx = x[1] - x[0] if x.size > 1 else 0
    dy = y[1] - y[0] if y.size > 1 else 0
    length = 0.44 * min(dx * sx, dy * sy)
    if length <= 0:
        return
    xx, yy = np.meshgrid(x[::sx], y[::sy], indexing="ij")
    chi = angle[::sx, ::sy]
    good = np.isfinite(chi)
    centers = np.stack((xx[good], yy[good]), axis=-1)
    direction = length / 2 * np.stack((np.cos(chi[good]), np.sin(chi[good])), axis=-1)
    segments = np.stack((centers - direction, centers + direction), axis=1)
    ax.add_collection(LineCollection(segments, colors="#142b3a", linewidths=1.6, alpha=0.55))
    ax.add_collection(LineCollection(segments, colors="white", linewidths=0.65, alpha=0.95))


def plot_dust_maps(
    output, dust_iquv, polarization_fraction, angle_rad, dust_frequency_hz,
    pixel_size_m, camera_axes_in_world, *, valid=None,
):
    """Plot signed Q and U and the fractional linear polarization per band.

    The input Stokes intensity is the sky minus its incident background in SI.
    Polarization angles in radians are measured from the first camera axis
    toward the second. Stokes and angle arrays use (band, x, y, ...).
    """
    dust_iquv = np.asarray(dust_iquv)
    p, angle = np.asarray(polarization_fraction), np.asarray(angle_rad)
    if dust_iquv.ndim != 4 or dust_iquv.shape[-1] != 4 or p.shape != dust_iquv.shape[:-1] or angle.shape != p.shape:
        raise ValueError("Expected IQUV with (band, x, y, 4) and matching polarization maps")
    nu = np.asarray(dust_frequency_hz)
    if nu.shape != dust_iquv.shape[:1]:
        raise ValueError("Expected one frequency per dust band")
    coordinates, extent, labels = _geometry(p.shape[1:], pixel_size_m, camera_axes_in_world)
    mask = np.isfinite(p) if valid is None else np.broadcast_to(valid, p.shape) & np.isfinite(p)
    p = np.where(mask, 100 * p, np.nan)
    angle = np.where(mask, angle, np.nan)
    qu = dust_iquv[..., 1:3] * _MJY_PER_SI_INTENSITY
    fig = Figure(figsize=(12.0, 3.8 * len(nu) + 0.5), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(len(nu), 3, sharex=True, sharey=True, squeeze=False)
    fig.suptitle("CoreFinder dust polarization · background-subtracted continuum", fontsize=15, weight="bold")
    pmax = _range(p)
    for band, wavelength in enumerate(299_792_458e6 / nu):
        q, u = qu[band].transpose(2, 0, 1)
        bound = _range(q, u)
        for i, (image, label) in enumerate(((q, "Stokes Q"), (u, "Stokes U"))):
            signed = _plot(axes[band, i], image, extent, "RdBu_r", vmin=-bound, vmax=bound)
            axes[band, i].set_title(f"{wavelength:.0f} µm · {label}")
        fig.colorbar(signed, ax=list(axes[band, :2]), shrink=0.85, label="Signed intensity [MJy sr⁻¹]")
        fraction = _plot(axes[band, 2], p[band], extent, "cividis", vmin=0, vmax=pmax)
        _electric_vectors(axes[band, 2], coordinates, angle[band])
        axes[band, 2].set_title(f"{wavelength:.0f} µm · Linear polarization and E-vectors")
        fig.colorbar(fraction, ax=axes[band, 2], shrink=0.85, label="Linear polarization [%]")
    _axis_labels(axes, labels)
    fig.savefig(output, dpi=180)


def plot_zeeman_maps(
    output, b_fit_t, b_mass_t, valid, relative_residual, pixel_size_m,
    camera_axes_in_world, *, velocity_label=None,
):
    """Compare the signed fitted field with its column mass-weighted counterpart.

    The field arrays are in tesla. Relative residual is RMS(model V − V)
    divided by RMS(V). All images use (x, y) in the named camera basis.
    """
    fit = np.where(valid, np.asarray(b_fit_t) * _MICROGAUSS_PER_TESLA, np.nan)
    mass = np.asarray(b_mass_t) * _MICROGAUSS_PER_TESLA
    residual = np.where(valid, np.asarray(relative_residual) * 100, np.nan)
    _, extent, labels = _geometry(fit.shape, pixel_size_m, camera_axes_in_world)
    fig = Figure(figsize=(10.2, 8.4), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2, sharex=True, sharey=True)
    title = "CoreFinder OH Zeeman · positive field points away from the observer"
    if velocity_label is not None:
        title += f"\n{velocity_label}"
    fig.suptitle(title, fontsize=15, weight="bold")
    bound = _range(fit, mass)
    _plot(axes[0, 0], fit, extent, "RdBu_r", vmin=-bound, vmax=bound)
    signed = _plot(axes[0, 1], mass, extent, "RdBu_r", vmin=-bound, vmax=bound)
    axes[0, 0].set_title("Effective Bₗₒₛ from the weak Zeeman fit")
    axes[0, 1].set_title("Column mass-weighted Bₗₒₛ")
    fig.colorbar(signed, ax=list(axes[0]), shrink=0.86, label="Bₗₒₛ [µG]")
    difference = fit - mass
    bound = _range(difference)
    delta = _plot(axes[1, 0], difference, extent, "RdBu_r", vmin=-bound, vmax=bound)
    axes[1, 0].set_title("Fitted minus column mass-weighted field")
    fig.colorbar(delta, ax=axes[1, 0], shrink=0.86, label="ΔBₗₒₛ [µG]")
    error = _plot(axes[1, 1], residual, extent, "magma", vmin=0, vmax=_range(residual))
    axes[1, 1].set_title("Relative Stokes V residual")
    fig.colorbar(error, ax=axes[1, 1], shrink=0.86, label="RMS residual / RMS V [%]")
    _axis_labels(axes, labels)
    fig.savefig(output, dpi=180)
