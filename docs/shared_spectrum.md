# Line overlap and dust pumping in Cartesian excitation

The Python solver can use one observer-frame frequency quadrature for all
retained transitions of a molecule. This option replaces independent windows
in the [Cartesian calculation](nonlocal_cartesian.md). The CLI and the
default velocity-grid solver are unchanged.

```python
import jax
jax.config.update("jax_enable_x64", True)
from jaxpolrt import SharedSpectrum, cell_center_ray_paths, solve_nonlocal_cartesian

paths = cell_center_ray_paths(shape, cell_size_m, directions)
solution = solve_nonlocal_cartesian(
    **material, directions=directions, angle_weights=weights_sr, paths=paths,
    shared_spectrum=SharedSpectrum(nodes_hz, weights_hz, alpha_dust, temperature_dust),
    external_intensity=incident_fir,  # optional additional I_nu, SI
    lines_per_node=6,  # optional static capacity, specific to this scene
)
```

Render this solution with the [population camera](population_camera.md).
For a complete scene see [OH illumination and HCN validation](oh_fir.md).
Use `nodes_hz, weights_hz = jaxpolrt.shared_frequency_grid(rest_hz, 10500., 300.)`
for the midpoint rule in that example (half-width and spacing in m/s).
The optional `external_intensity` is a nonnegative scalar, node vector or (direction, node) array
in W m⁻² Hz⁻¹ sr⁻¹ added to the blackbody at all incident faces.
Set `background_temperature_k=0.` if it already contains the sky background.

Use float64 frequencies and omit `channel_velocity_m_s`. Supply unique positive
increasing nodes and positive integration weights in Hz. For separated bands
merge overlapping frequency intervals **before** generating midpoint bins.
Do not use trapezoid widths across empty gaps. Resolve the narrowest shifted
profile and refine the grid. The coverage check on each active cell, line and
direction precedes normalization and cannot by itself exclude aliasing.
Dust absorption in m⁻¹ broadcasts to (X,Y,Z,frequency), with a trailing
singleton for grey spatial fields. Dust temperature in K broadcasts to XYZ.
Dust persists in gas-free cells. Absorption and temperature are prescribed
independently of gas excitation. There is no scattering or thermal balance.

## Closure

For photon direction $n$, evaluate the Gaussian of velocity dispersion
$\sigma_n$ at $c(\nu-\nu_i)/\nu_i-n\cdot v$. Multiply by $c/\nu_i$ and
normalize with the supplied Hz weights to obtain $\phi_i$ in Hz⁻¹.
Use the same profile for emission, absorption and rate integration.
With $N$ the molecular density, $x$ the fractional populations and
$r_i=g_u/g_l$, the coefficients are

$$
\alpha_\nu=\alpha_d+\sum_i\frac{N A_i c^2}{8\pi\nu_i^2}
 (r_i x_l-x_u)\phi_i,\qquad
j_\nu=\alpha_d B_\nu(T_d)+\sum_i\frac{h\nu_i N A_i}{4\pi}x_u\phi_i .
$$

The incident field is a blackbody at each node. Propagate from the far face
through upstream segments, then integrate the target's full central chord
analytically. The code stores $I_\nu c^2/(2h\nu^3)$ and converts back to
the rest-frequency scale for each rate integral. The angular and profile
average of $I_\nu c^2/(2h\nu_i^3)$ gives $p_i$. Downward and upward
radiative rates are $A_i(1+p_i)$ and $r_i A_i p_i$. All enter one normalized
multilevel balance, with kinetic detailed balance for collisions.

Assumptions are scalar complete redistribution, narrow lines, first-order
Doppler displacements without aberration, and unsplit parent levels. A Planck
slope across a blend makes strict thermodynamic equilibrium approximate at
finite width and unequal line centres. Use the degenerate narrow-line test
for detailed balance. Ordinary Lambda iteration can stall in opaque,
scattering-dominated gas. Reject any result with false `converged`. The
`inverted` mask identifies negative population differences in populated
cells at the last iterate. Inversion is outside the passive closure and
invalidates the physical outputs. A failed iterate is not evidence of a maser.

By default profiles have direction × cell × transition × node axes.
A positive integer `lines_per_node` bounds the third axis. For each frequency
the solver uses sorted rest frequencies to include every line within the
global maximum of |projected velocity| + 40 projected standard deviations.
More distant Gaussians are already zero in float64. This grouping never
shortens the quadrature or re-normalizes windows separately. Insufficient
capacity invalidates the solve. Increase the bound or omit it to check.
The mode uses explicit centre paths and has no mesh or batch tiling.
For oscillatory iterations try a static `relaxation=0.5` (default 1).
The convergence check still uses the full undamped update and balance.
Implicit derivatives use the coupled residual. Keep quadrature topology,
paths and the vacuum mask fixed. The camera can take the resulting level
densities via `population_line_coefficients`. Magnetic sublevels remain
statistical. For one isolated J = 1 → 0 transition see the separate [strong-field mode](dipole.md).

## Reproduce on CPU

Run from the repository root with Python 3.12, JAX 0.12.1, NumPy 2.5.5,
SciPy 1.18.1 and pytest. The optional external comparison needs
`pythonradex==3.0.3`.

```sh
python -m pytest -q tests/test_shared_spectrum.py
python -m benchmarks.overlap_slab
base=https://raw.githubusercontent.com/polaris-MCRT/POLARIS/03280f5a555952bd5c6c3dcd7c881454ed637c24/input/gas
curl -fsSL "$base/oh%40hfs.dat" -o /tmp/oh.dat
curl -fsSL "$base/oh%40hfs_zeeman.dat" -o /tmp/split.dat
python -m benchmarks.shared_spectrum /tmp/oh.dat /tmp/split.dat
```

- The synthetic [three-level table](../benchmarks/overlap.dat) has a
  200 kHz separation at 100 GHz. The two-stream slab tests use independent
  NumPy column sweeps, SciPy exponential and hypergeometric integrals and
  a simultaneous nonlinear root (tolerance 1e-11). Tests cover thin and
  thick gas, separated lines, collision and radiation limits, energy and
  population balance, inversion rejection, JVP, VJP and finite differences.
- The [pythonradex comparison](../benchmarks/overlap_slab.py) uses its
  static slab with overlap enabled, 20 K gas, 15 K dust of depth 0.1,
  Gaussian sigma 400 m/s and a 2.725 K background. Our uniform slab
  integrates 64 positive Gauss–Legendre cosines by reflection symmetry.
  At columns 10¹⁵, 10¹⁶ and 10¹⁷ m⁻², maximum relative population differences
  were 2.64e-5, 9.54e-6 and 9.24e-6 (threshold 5e-5). This compares
  different quadratures in a homogeneous geometry only.
- The [OH benchmark](../benchmarks/shared_spectrum.py) checks both file
  hashes. It retains levels 1–8 and transitions 1–14, including the
  18 cm quartet (1–4) and 119 μm groups (5–7, 10–11, 14). It uses Offer
  et al. para-H₂ rates at 15 K and 10¹¹ m⁻³, six axial rays, a moving
  2×2×2 grid of 10¹³ m cells, OH densities 7–14 m⁻³, sigma 1 km/s and
  22 K dust with cell depth 0.01 at 2.5 THz proportional to frequency
  squared. Halving 150 m/s spacing changed ground fractions by less than
  1e-13. Isolating the lines changed them by up to 8.23e-7 and removing
  dust by 2.94e-5. The camera uses POLARIS patterns for IDs 2 and 3
  along +z with (1,2,4) nT and unchanged camera dust. The comparison
  with SciPy uses the same discrete geometry. POLARIS supplies data only.
  The truncated ladder, low OH column and coarse angular sampling make
  this a coupling test. It does not reproduce the observed anomalies of
  [Ebisawa et al. (2019)](https://doi.org/10.3847/1538-4357/aaf72b).

For context see [Juvela (2020)](https://arxiv.org/abs/2009.12609) and
[LOC's geometry-specific overlap support](https://www.interstellarmedium.org/radiative_transfer/loc/).

The final diagnostic uses the full 24-level table (IDs 1–95), two opposite
normal rays, a single 10¹⁵ m cell, 10⁹ m⁻³ para-H₂, zero velocity and
300 m/s frequency sampling. It keeps the above dust depth **per cell**.
At 10¹⁷ m⁻² OH the maximum relative fraction difference against the
independent root was 1.52e-13. At 10¹⁸ m⁻² both calculations identified
inversions in IDs 4, 13 and 55. The passive solver rejects that case,
including the 1720 MHz line. This is an input-specific failure test. The
catalog's rounded level energies and tabulated line frequencies are used
as supplied for collisions and radiation respectively.
