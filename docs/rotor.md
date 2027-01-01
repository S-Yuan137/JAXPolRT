# Polarized excitation of a linear rotor

Use this opt-in Python path for a contiguous electric-dipole ladder
J = 0…L with a uniform or cell-dependent magnetic direction. As in the [two-level
model](dipole.md), verify that precession is fast compared with relaxation
and Zeeman splitting is unresolved. Equal populations of ±m exclude
orientation. Coherences, hyperfine structure, masers and polarization
rotation by anomalous dispersion are outside this closure. Each cell
is homogeneous with its own local quantization axis.

## From rates to spectra

Enable JAX x64. Supply increasing rest frequencies in Hz and positive
Einstein A in s⁻¹ for 1→0, 2→1, …, L→L−1. Multiply downward rate
coefficients in m³/s by collider densities in m⁻³ and sum over partners.
The strictly lower triangular table ends in (L+1,L+1), including
nonadjacent collisions. Specify mixing separately in s⁻¹ per ordered
pair of distinct signed sublevels, with J=1…L last. Both collision
inputs can have leading spatial axes. Use unit directions in world coordinates
for excitation and observer coordinates for the camera. For a uniform
field pass a single (3,) vector.

```python
table = rotor_rate_table(f, a, down, mix)
solution = solve_nonlocal_cartesian(
    *table, co_density, sigma, temperature, velocity_m_s=velocity,
    dipole_axis=field, directions=rays, angle_weights=weights, paths=paths,
    shared_spectrum=spectrum, background_temperature_k=2.73)
assert solution.converged
chord = trace_cartesian_rays(co_density.shape, spacing, origin, basis[2])
absolute, contrast = render_population_spectrum(
    solution, chord, basis, nodes_hz, co_density, sigma, f, a,
    dipole_axis=field, velocity_m_s=velocity, background_temperature_k=2.73)
```

[Run the complete example](../benchmarks/rotor_cloud.py) with the commands
below. The [population camera](population_camera.md) accepts the same
world-frame field as the solver and returns observer-frame IQUV.
Positive Q is along the first sky axis.
Use the full set of branches by default. The optional shared-grid
capacity counts **branches** at each node (8 suffice for these separated
CO bands). Check convergence before rendering. An inverted branch fails
the passive solve even when net mode extinction is positive.

## Varying field directions

Pass a real unit vector at every cell as `dipole_axis` of shape
(nx, ny, nz, 3). Normalize beforehand and check the precession and
splitting conditions wherever the molecule is present. A zero field
does not define this limit. Use full-sphere quadrature and check both
angular moments below for **every** local axis. The solver preserves
the faster two independent mode calculations for one global vector.

Each ray uses a fixed right-handed sky frame. For a projected field
at angle χ from sky x, write C = cos(2χ), S = sin(2χ). In each
crossed cell the incoming linear polarization is transformed to
Q′ = CQ + SU and U′ = −SQ + CU. The modes I±Q′ have independent
sources and opacities α±. U′ propagates with attenuation
exp[−(α+ + α−) ds / 2] and zero source. Rotate back before the next
segment. This preserves polarization even through cells whose two
opacities are equal. At a pole the projected direction is immaterial.
Swapping two dichroic cells can change the emergent spectrum.

At the target, average the two projected modes over its full central
chord. Local U′ drops out of the population rates by dipole symmetry.
The same projection factors weight emission, extinction and pumping.
This treatment assumes local statistical equilibrium, no transport of
molecular alignment between cells, unpolarized boundaries and at most
scalar thermal dust. V stays zero. For custom transfer, gather densities
and axes along the chord and use one observer basis for the entire ray.
The lower-level K and j below are integrated over frequency. Multiply
by each profile in Hz⁻¹ and sum the line axis before transfer.

```python
# idx and ds are in incident-to-observer order, without padding.
# Rows of basis are sky x, sky y and propagation in world coordinates.
axes = field.reshape(-1, 3)[idx] @ basis.T
number = (solution.fractions * co_density[..., None]).reshape(-1, solution.fractions.shape[-1])
K, j = jax.vmap(rotor_line_coefficients, in_axes=(0, None, None, 0))(
    number[idx], f, a, axes)
```

## Rate assumptions

Groups are ordered by increasing (J, |m|), with weights 1 for zero
and 2 otherwise. Four levels give 10 groups and 15 radiative links.
For each initial signed m, the fraction of A into r at J−1 is

```text
(2J+1) Wigner3j(J,1,J−1; −m,m−r,r)²,   |m−r| ≤ 1.
```

The analytic strengths sum to one per initial state. For m=0 the
two sigma decays into |r|=1 add. The two linear modes share the same
radiation field across all links, with [dipole projections](dipole.md)
for pi and sigma and half weight per mode for pumping. For L>1 or spatially varying axes the
solver checks both ⟨μ²⟩=1/3 and ⟨μ⁴⟩=1/5 to 1e−10, where μ is the
ray cosine to B. The latter integrates quadrupolar illumination times
the angular response. Check angular refinement independently for
structured clouds.

Following [Tritsis & Kylafis, Eqs. 11–12](https://arxiv.org/pdf/2310.15230),
a collision into J' distributes uniformly among 2J'+1 signed states.
Reverse rates use grouped degeneracies and cumulative photon energies
for detailed balance. The benchmarks assume per-pair mixing
b C(J→J−1)/(2J−1) within J, where C includes collider density.
The rotational data alone cannot determine b. Test this assumption
before interpreting a polarization direction.

## Reproduction on CPU

From the installed checkout, use the pinned [PyRaTE revision](https://github.com/ArisTr/PyRaTE/tree/cc7fe54679e55bc0e50787de91546492ed8a86fd).
The scripts check SHA-256 of the input data and external kernel.
Tested with Python 3.12, JAX 0.12.1, NumPy 2.5.5 and SciPy 1.18.1.

```sh
python -m pip install sympy==1.14.0 numba==0.68.1
git clone https://github.com/ArisTr/PyRaTE.git /tmp/co-reference
git -C /tmp/co-reference checkout --detach cc7fe54679e55bc0e50787de91546492ed8a86fd
ref=/tmp/co-reference/PyRaTE
python -m pytest -q tests/test_rotor.py
python -m benchmarks.pyrate_co "$ref"
python -m benchmarks.rotor_co "$ref/lambda/co.dat"
python -m benchmarks.rotor_gradient "$ref/lambda/co.dat"
python -m benchmarks.rotor_cloud "$ref/lambda/co.dat"
```

All examples truncate the bundled CO table at J=3 (IDs 1–3,
115.2712018, 230.538 and 345.7959899 GHz), use 30 K and 70% para,
30% ortho H₂. Higher levels may matter at 30 K. This is a controlled
four-level comparison. The first three benchmarks use dark boundaries.

* **Executed PyRaTE.** Its four-level GK populations kernel at 210,
  2100 and 21000 cm⁻³ H₂ with 1 cm⁻³ CO over 10⁵ cm gave depths
  below 2.8e−10. Grouped populations agreed to 1.99e−7 relative
  (threshold 1e−6). Different line widths and transport approximations
  restrict this comparison to the thin limit. For frozen aligned
  populations at 2100 cm⁻³ and 10¹⁹ m⁻², GKOd parallel and perpendicular
  integrated opacities agreed to 7e−16 relative at μ=0, 0.5, 1.
  This comparison tests the supplied angular coefficients and their
  combination in PyRaTE. It does not validate finite-depth feedback.
* **Finite-depth slab.** An independent SciPy root solve uses all 16
  signed states, SymPy Wigner symbols and complex dipole vectors.
  The uniform one-cell slab uses 12 Gauss nodes on [0,1], σ=200 m/s,
  ±8σ at σ/4 spacing and solver tolerance 1e−11. Across 15 cases
  (three densities above, columns 10¹⁸–10²⁰ m⁻² and mixing sweep at
  10¹⁹ m⁻²), maximum relative population error was 4.50e−11
  (threshold 2e−9). At 210 cm⁻³, b=0.1, 1, 10 gives transverse
  1→0 jQ/jI of 4.52%, 3.87%, 1.51%. At 21000 cm⁻³ the same ratios
  are +1.995e−4, −3.267e−5, −5.819e−5, a 90° flip for an optically
  thin probe of those populations. These are local emissivities.
  Tests cover the statistical scalar limit, sky rotation, JVP,
  reverse derivative and central differences.
* **Velocity gradient.** B is parallel to the z gradient Λ=10⁻¹¹ s⁻¹.
  The transverse thick limit is K⁻¹j at the centre. For scale
  S=nCO A₁₀ (c/ν₁₀)³/(4πΛ)=2, the maximum absolute Q/I error over
  three lines and three densities against a signed-state infinite
  Sobolev solve was 0.004481, 0.001449 and 0.000516 at respectively
  (25,8,6), (49,12,8), (73,16,10) cells, half-span in σ and angular
  order per hemisphere. These jointly refine the finite domain and
  quadrature at fixed 0.4σ spacing and tolerance 1e−10.
* **Oblique camera.** The moving 2×2×2 cloud uses a 2.73 K background.
  The four crossed cells give agreement within 1.3e−15 of I with SciPy
  affine matrix exponentials on the same frozen coefficients. Using
  16, 24, 32 polar nodes and twice as many azimuths changes Q/I and
  U/I by at most 3.89e−5 then 1.06e−5 across 99 channels. This angular
  uncertainty matters for weak signals, especially 1→0 with central
  (Q/I,U/I) = (1.74e−5,−4.30e−5) at the finest order.

### Published scale check

For sky x along projected B, the paper's p = −Q/I with dark boundaries.
Use mean depth 3τ₀ = 4.5 S (x₀−x₁/3) from Eqs. 18–19 with x summed
over each J. Sampling 41 logarithmic S values from 0.02 to 200 gives
the following transverse 1→0 peaks in the independent Sobolev calculation.
The last column is a visual reading of the red markers in Fig. 8.

| H₂ (cm⁻³) | Mean depth at sampled peak | Peak Q/I | Published peak magnitude |
|---:|---:|---:|---:|
| 210 | 1.06 | 9.69% | ≈9.3% |
| 2100 | 0.242 | 6.96% | ≈6.1% |
| 21000 | 1.18 | 0.408% | ≈0.4% |

The intermediate-density peak shifts toward smaller depth in both.
The discrepancy there is about 0.9 percentage points. The exact table
revision and collider mixture used for the plot are uncertain. Our
C₁₀/A₁₀ ratios are 0.0962, 0.962 and 9.62. At the highest density
the signed signal changes from −2.08e−4 at S=0.02 to positive near
the peak. Absolute-value plots hide this reversal. See the separate
[two-level Fig. 7 comparison](dipole.md) for the isolated line.

See the [fixed-geometry feedback benchmark](rotor_feedback.md) for a comparison
with one pass of alignment from converged scalar radiation.

## Tests with nonparallel axes

Using the same pinned CO file and environment as above, run

```sh
python -m pytest -q tests/test_rotor_field.py
python -m benchmarks.rotor_field "$ref/lambda/co.dat"
python - <<'PYTHON'
import numpy as np
with np.load('examples/data/cats_cho_b1p.1_t900_16.npz') as cube:
    np.savez('/tmp/field.npz', **{k: cube[k][7:9, 7:9, 7:9] for k in cube})
PYTHON
python -m benchmarks.rotor_cloud "$ref/lambda/co.dat" /tmp/field.npz
```

[The reference](../benchmarks/rotor_field.py) solves the 16 signed states
at each cell, rotating complex spherical dipoles into each ray frame.
A SciPy matrix exponential propagates the affine I,Q,U system. Three
extra accumulator rows integrate the target cell. This shares paths,
frequency nodes and molecular inputs with the JAX calculation. It
independently constructs rates, solves equilibrium and transports
radiation. No matched external code was run for finite-depth varying
fields. The PyRaTE comparison above covers only its stated limits.

The static dark-boundary tests use 14 weighted axes and cube diagonals,
b=0.1, σ=200 m/s, ±8σ coverage and iterations to relative population
change 1e−11 (JAX) and 1e−12 (reference). The table gives maximum
relative population differences and maximum absolute errors of the
extinction and emission Stokes components divided by their respective
I components. Refinement halves the frequency step from 0.6σ to 0.3σ.

| Grid | Population difference | K and j | Population change on refinement |
|---|---:|---:|---:|
| 1×1×2 | 2.60e−13 | 4.31e−15 | 4.71e−10 |
| 2×2×2 | 5.34e−13 | 1.21e−14 | 5.25e−9 |

A joint rotation of rays and fields with fixed chord geometry changed
fractions by less than 7e−16 relative. Rotating the first layer's
axis in the xy plane near 0.41 rad changes the second layer's
x(1,0)−x(1,|1|)/2 by 6.866216e−6 per radian. Forward and reverse
derivatives agree within 2.1e−8 relative with independent central
differences at ±1e−4 rad. Separate tests reverse foreground layers,
check the uniform and thermal limits, reverse one field, and reject
an artificially inverted cascade.

### Small MHD illustration

[The fetcher](../benchmarks/fetch_cats.py) verifies all seven source
hashes of CATS Cho-ENO b1p.1 t_900. The independently downloaded
central 2³ crop matched the bundled slice above element for element.
It supplies relative
density, velocity structure and field directions. Assign 3e13 m cells,
mean H₂ density 2100 cm⁻³, CO/H₂ = 10⁻⁴, T = 30 K and σ = 200 m/s.
Subtract the crop mean velocity and scale the maximum speed to 300 m/s.
Use b=1, a 2.73 K boundary and an oblique four-cell chord. The crop
does not include the radiation or shielding of its parent cloud.
Field strengths and the validity of fast precession are assumed.

At 32 polar and 64 azimuth nodes the central CO 2→1 (Q/I,U/I) is
(−2.71e−5,−2.57e−6). Replacing the field everywhere by the normalized
mean vector and solving again gives (−1.89e−4,+3.53e−5). Supplying
that same mean direction as a full field reproduced the uniform solver
within 1.3e−15 absolute in Q/I and U/I at orders 24 and 32.
The maximum absolute change across all 99 channels of the varying-field
calculation falls from 6.36e−6 to 2.34e−6 for angular orders 16→24→32.
The shift in Q exceeds this angular sensitivity. The weak U component
is comparable to it. Treat this as an example of sensitivity to local
axes, with no claim of spatial convergence or a calibrated CO prediction.
