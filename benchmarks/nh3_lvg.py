"""Isolated-component LVG controls. These are not overlapping slab spectra."""

from importlib.metadata import version
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import jax
import numpy as np
from pythonradex.helpers import generate_CMB_background
from pythonradex.radiative_transfer import Source
from scipy.constants import h, k

from benchmarks.nh3 import LENGTH, SIGMA, catalog, collision, statistical
from jaxpolrt import solve_escape_probability


def control_file(path, gas, output):
    """Change only the collision block in a temporary LAMDA input."""
    text = path.read_text().splitlines()
    # Convert table to cm^3/s by using n=1 cm^-3.
    rates = np.stack(
        [statistical(collision(gas, 1.0, t), gas.weights) for t in gas.partners[0].temperature_k], axis=-1
    )
    u, l = np.where(rates.max(axis=-1) > 0)
    start = text.index("! NUMBER OF COLLISIONAL TRANSITIONS") + 1
    text[start] = str(len(u))
    header = next(i for i in range(start, len(text)) if "RATE COEFFICIENT" in text[i])
    rows = [
        f"{i + 1} {a + 1} {b + 1} " + " ".join(f"{r:.14e}" for r in rates[a, b])
        for i, (a, b) in enumerate(zip(u, l, strict=True))
    ]
    output.write_text("\n".join(text[: header + 1] + rows) + "\n")


def run(path, folder):
    assert version("pythonradex") == "3.0.3"
    gas = catalog(path)
    control = folder / "control.dat"
    control_file(path, gas, control)
    # The rectangle must have the same peak phi_v as a Gaussian of FWHM 1 km/s.
    width = np.sqrt(2 * np.pi) * SIGMA
    sources = [
        Source(str(file), geometry, "rectangular", width, treat_line_overlap=False, warn_negative_tau=False)
        for geometry, file in [
            ("LVG sphere", path),
            ("LVG sphere RADEX", path),
            ("LVG sphere RADEX", control),
        ]
    ]
    for source in sources:
        source.relative_convergence = 1e-10
        source.min_tau_considered_for_convergence = 0.0
        np.testing.assert_allclose(source.emitting_molecule.nu0, gas.frequency_hz, rtol=1e-14)

    @jax.jit
    def solve(n, column):
        return solve_escape_probability(
            gas.energies_k,
            gas.weights,
            gas.upper,
            gas.lower,
            gas.frequency_hz,
            gas.einstein_a_s,
            collision(gas, n, 10.0),
            column * 1e4 / LENGTH,
            LENGTH,
            SIGMA,
            10.0,
            2.73,
            tolerance=1e-10,
            max_iterations=1000,
        )

    def isolated_ratio(source):
        tau = source.tau_nu0_individual_transitions
        if np.any(tau < 0):
            return "inverted IDs " + str(gas.transition_ids[tau < 0])
        gap = h * gas.frequency_hz[:2] / k
        tr = gap * (1 / np.expm1(gap / source.Tex[:2]) - 1 / np.expm1(gap / 2.73)) * (-np.expm1(-tau[:2]))
        return float(tr[0] / tr[1])

    errors = []
    for column in np.logspace(12, 15, 4):
        for n in np.logspace(2, 9, 8):
            for source in sources:
                source.update_parameters(
                    N=column * 1e4,
                    Tkin=10.0,
                    collider_densities={"para-H2": n * 1e6},
                    ext_background=generate_CMB_background(),
                    T_dust=0.0,
                    tau_dust=0.0,
                )
                source.solve_radiative_transfer()
            matched, recoupled, stat = sources
            result = solve(n, column)
            tau = matched.tau_nu0_individual_transitions
            assert np.isfinite(tau).all() and bool(result.converged) == bool(np.all(tau >= 0))
            if result.converged:
                error = float(np.max(abs(result.fractions / matched.level_pop - 1)))
                errors.append(error)
            else:
                error = "inverted IDs " + str(gas.transition_ids[tau < 0])
            print(
                column,
                n,
                "matched error",
                error,
                "RADEX recipes",
                isolated_ratio(recoupled),
                isolated_ratio(stat),
            )
    print("passive comparisons", len(errors), "max relative population difference", max(errors))
    assert len(errors) == 19 and np.all(np.array(errors) < 1e-6)


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    with TemporaryDirectory() as folder:
        run(Path(sys.argv[1]), Path(folder))
