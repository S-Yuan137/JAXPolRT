# Magnetic alignment of an isolated J = 1 → 0 line

See [rotational alignment](rotor.md) for multiple rotational levels and the four-level PyRaTE comparison.

This opt-in Python model solves non-LTE populations and polarized transfer
together for one electric dipole. Use it when Larmor precession is much
faster than radiative, stimulated and collisional relaxation, and magnetic
splitting is much smaller than the Doppler width. The magnetic direction
can be uniform or [specified per cell](rotor.md#varying-field-directions). The caller must check these inequalities independently.
The solver takes only the field direction. It cannot diagnose a field
strength from the polarization fraction.

## Example

Run from the repository checkout with x64 enabled. The
[slab example](../benchmarks/dipole_slab.py) builds a constant-temperature
slab with a dark boundary, line trapping and thermal collisions.

```python
import jax
jax.config.update("jax_enable_x64", True)
from benchmarks.dipole_slab import slab, solve, camera

grid = slab(order=12)
r = solve(grid, column=1e19, mix=1.)
if not r.converged:
    raise RuntimeError("Check the angular moments, coverage and inversion mask")
stokes = camera(r.fractions.ravel(), 1e19, mu=0.5)
print(stokes[1] / stokes[0])
```

For a different cloud use `dipole_rate_table(nu_hz, A_s, down_s, mix_s)`
as the first seven positional arguments (unpack with `*`) of
`solve_nonlocal_cartesian`. Supply the [shared grid](shared_spectrum.md),
explicit paths and a unit world `dipole_axis`. Omit `lines_per_node`.
The unpolarized incident `external_intensity` can have shape
(direction, node) for anisotropic pumping. The same solid angle weights
and direction order must be used for the incident field and ray geometry.
Include both hemispheres unless reflection symmetry is known.

The three fractions are the ground state, the upper m = 0 state and the
**sum** over upper m = ±1. Multiply by the total molecular density before
calling `dipole_line_coefficients`. In that camera function use the field
in observer coordinates with z along photon propagation. Multiply the
returned K and j by the same normalized profile per Hz at each frequency
and pass them to `formal_solve` in incident-to-observer order. Positive
Q means electric field along x. Rotation of the observer axes through θ
multiplies Q+iU by exp(−2iθ). Line polarization disappears along the
field. An unresolved alignment signal contributes no V in this model.

## Closure and normalization

Rapid precession suppresses coherences. With unresolved splitting and
no handed illumination the ±1 populations are equal. The allowed Δm
are 0 (π) and ±1 (σ). The same Einstein A applies to each upper m.
Each decays collisionally at `down_s` and transfers to each other upper m
at `mix_s` in s⁻¹. These rates can vary by cell. Upward rates include
the Boltzmann factor and the group weights 1,1,2. The π→σ group mixing
rate is twice the reverse rate. A rotational collision table alone does
not determine `mix_s`.

Let μ be the cosine to the field. For each mode use twice its physical
intensity, so an unpolarized blackbody has the Planck intensity in
both calculations. Squared dipole projections give the following
multipliers for emission, extinction **and** pumping.

| Electric field | π | σ group |
| --- | ---: | ---: |
| Parallel to projected B | 3(1−μ²) | 3μ²/2 |
| Perpendicular | 0 | 3/2 |

Average the two mode contributions with equal weights after transporting
each mode with its own extinction. Each column averages to unity for an
isotropic radiation field. For a uniform axis the solver rejects angular rules with
|⟨μ²⟩−1/3| > 10⁻¹⁰. This test does not ensure angular convergence.
For optically thin unpolarized illumination proportional to 1+aP₂(μ),
the π and σ pumping moments scale as 1−a/5 and 1+a/10. Reversing the
quadrupole reverses signed Q and rotates the linear polarization by 90°.
Equal populations per m restore the scalar line. Both mode intensities
feed back into the populations, including when polarization is generated
inside the cloud.

The two-level closure excludes weak-field
coherences, orientation, resolved Zeeman structure, polarized dust,
masers and higher rotational or hyperfine ladders. The [OH example](oh_fir.md)
continues to use statistical magnetic populations. Do not apply the
two-level dipole to the OH quartet. See [Goldreich & Kylafis 1982](https://adsabs.harvard.edu/pdf/1982ApJ...253..606G)
for the strong-field regime and [Lankhaar & Vlemmings 2020](https://arxiv.org/abs/2003.04331)
for PORTAL's post-processing approach to more general field geometries.

## Independent checks

```sh
python -m pytest -q tests/test_dipole.py
python -m benchmarks.dipole_slab
python -m benchmarks.dipole_gradient
```

The static benchmark uses 115.271 GHz, A = 1.8×10⁻⁷ s⁻¹, 30 K, Gaussian
sigma 200 m/s and downward collision rate A. The SciPy calculation solves
four states separately using complex spherical dipole vectors and
analytically averaged homogeneous intensities. At column 10¹⁹ m⁻², μ=0.5,
and mixing/A = 0.1, 1, 10, signed Q/I is 3.651%, 1.656%, 0.256%.
Across 15 trials the absolute difference from the independent fraction
is below 10⁻¹⁰. Tests also check equilibrium, the optically thin
quadrupole, a sky basis rotation and implicit differentiation.

The [velocity-gradient benchmark](../benchmarks/dipole_gradient.py)
uses a uniform field along z and dv_z/dz = 10⁻¹¹ s⁻¹. It compares the
centre of a finite slab to an independently solved infinite Sobolev
flow. The latter integrates mode source functions times
1−(1−exp(−τ))/τ over 128 Gauss–Legendre cosines with directional
depth proportional to 1/μ². The transverse emergent Stokes vector is the
optically thick limit K⁻¹j at the centre. There is no incident background.
The density is set by n A (c/ν)³/(4π |dv_z/dz|) = 2.
At mean depth near 1.35 the maximum relative discrepancy across the three
mixing rates decreases from 2.60% (25 cells, ±8 sigma, order 8) to 0.48%
(49, ±12, 12) and 0.065% (97, ±18, 16).

[Tritsis & Kylafis, Fig. 7 and Eqs. 17–19](https://arxiv.org/pdf/2310.15230)
provide a published scale check. Their p has the opposite sign to Q/I
for x parallel to projected B. Reading the log plot near mean depth
1.35 gives roughly 11%, 4.5%, 0.67% absolute polarization versus
9.86%, 4.37%, 0.66% in the independent infinite-flow calculation.
This is a visual comparison to published markers. For this two-level test no PyRaTE or PORTAL
executable was run. The tight numerical checks above use the stated
two-level parameters and independently implemented equations.
