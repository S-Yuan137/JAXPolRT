# Polarized excitation of a linear rotor

Use this opt-in Python path for a contiguous electric-dipole ladder
J = 0…L in a **uniform** magnetic direction. As in the [two-level
model](dipole.md), verify that precession is fast compared with relaxation
and Zeeman splitting is unresolved. Equal populations of ±m exclude
orientation. Coherences, hyperfine structure, masers and changes of field
direction along a ray are outside this closure. A changing field would
require transport and pumping in consistently rotated polarization bases.

## From rates to spectra

Enable JAX x64. Supply increasing rest frequencies in Hz and positive
Einstein A in s⁻¹ for 1→0, 2→1, …, L→L−1. Multiply downward rate
coefficients in m³/s by collider densities in m⁻³ and sum over partners.
The strictly lower triangular table ends in (L+1,L+1), including
nonadjacent collisions. Specify mixing separately in s⁻¹ per ordered
pair of distinct signed sublevels, with J=1…L last. Both collision
inputs can have leading spatial axes. Use the same direction for all
cells, in world coordinates for excitation and observer coordinates
for the camera.

```python
table = rotor_rate_table(f, a, down, mix)
solution = solve_nonlocal_cartesian(
    *table, co_density, sigma, temperature, velocity_m_s=velocity,
    dipole_axis=field, directions=rays, angle_weights=weights, paths=paths,
    shared_spectrum=spectrum, background_temperature_k=2.73)
assert solution.converged
K, j = rotor_line_coefficients(solution.fractions * co_density[..., None],
                               f, a, observer_field)
```

[Run the complete example](../benchmarks/rotor_cloud.py) with the commands
below. K and j are frequency integrated, with a line axis before the
Stokes axes. Multiply by each Doppler profile in Hz⁻¹, sum lines and
propagate from far to near. Positive Q is along the first sky axis.
Use the full set of branches by default. The optional shared-grid
capacity counts **branches** at each node (8 suffice for these separated
CO bands). Check convergence before rendering. An inverted branch fails
the passive solve even when net mode extinction is positive.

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
for pi and sigma and half weight per mode for pumping. For L>1 the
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
  The four crossed cells give agreement within 8e−16 of I with SciPy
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
