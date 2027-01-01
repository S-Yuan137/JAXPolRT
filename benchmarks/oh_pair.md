# Two OH main lines from the same non-LTE gas

The [driver](oh_pair.py) checks a case where converged scalar populations
once gave unreliable native radio polarization in single precision. It
runs the installed CLI outside the checkout and differentiates the
Python camera. From the repository root in a clean Python 3.12 environment:

```sh
python -m pip install '.[test,prototype]'
mkdir -p build/oh-pair
base=https://raw.githubusercontent.com/polaris-MCRT/POLARIS/03280f5a555952bd5c6c3dcd7c881454ed637c24/input/gas
for name in oh@hfs.dat oh@hfs_zeeman.dat; do
  curl -fL "$base/$name" -o "build/oh-pair/$name"
done
JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 python -m benchmarks.oh_pair build/oh-pair
```

The driver enforces both [archived hashes](results/nonlte_oh_illumination_report.json).
The [pinned POLARIS files](provenance.md) supply 24 levels, radiative data
and para/ortho H₂ rates credited to Offer et al. (1994) and private
communication in the table. The two-cell cloud, velocities, abundance,
collider mix and field are illustrative. No catalog is redistributed.

## What the windows share

Use separate named windows for IDs 2 and 3. A single overlapping group
would use one carrier for two lines separated by 1.957 MHz. Both groups
use the same eight-level, 14-transition local escape problem. Eligible
windows in either precision share its solution within a single render. Compare the fractions and verify convergence. Natural damping
uses the full radiative table. Both OH main lines have equal upper and
lower Landé factors within each transition. The anomalous-pattern reader
must recover the normalized dipole weights for F = 1 and 2, but all
components within each branch share a shift. This case cannot test
resolved unequal-Landé structure. See the [CN controls](polaris_branch_audit.py).

The camera looks along (1,2,8), with sky up (−2,1,0). The central ray
crosses both z layers, each over 8 × 10¹⁴ √69 / 8 m. The local escape
length remains 8 × 10¹⁴ m. The [independent reference](nonlte_oh_illumination.py)
shares the LAMDA parser and solves statistical equilibrium with SciPy root
finding, linearly interpolated downward rates and detailed balance for
upward rates. It propagates Voigt absorption and dispersion with ordered
5 × 5 matrix exponentials using independently specified main-line constants.

| Main line | Near / far escape depth | Near / far excitation temperature |
|---|---:|---:|
| 1665.402 MHz | 0.127 / 0.962 | 7.36 / 2.23 K |
| 1667.359 MHz | 0.300 / 2.708 | 5.62 / 1.47 K |

Gas temperatures are 24 and 36 K, within the collision table. Excitation
temperatures follow the population ratios with equal statistical weights.
The 2.73 K bath exceeds both rear excitation temperatures. Increasing
ortho-H₂ from 5% to 10% at fixed total H₂ leaves both observed depths
positive but inverts the rear 6049.084 MHz transition (ID 13, depth
−2.83 × 10⁻⁷ in the independent equations). The passive solver correctly
flags that cell in both windows and invalidates the spectra. This
truncation test does not predict physical maser gain.

## Precision and derivatives

At df85722, per-metre polarized emissivities could fall below the FP32
normal range before multiplication by astronomical path lengths. For
1665 MHz, maximum absolute errors divided by each component's own peak
were 0.00363, 2.91, 2.64 and 0.189 for I,Q,U,V. Integrating the line
coefficients and any co-spatial dust column over the segment before
applying the weak profile factors preserves the same transfer equation.
On CPU with JAX 0.12.1 the maximum over both installed CLI windows fell
below 3.2 × 10⁻⁵ in FP32 and 1.1 × 10⁻¹³ in FP64.

The FP64 Python check perturbs kinetic temperatures, log abundance,
ortho fraction (with compensating para fraction), velocities and the
world field separately. Every centred difference re-solves the independent
balance equations. At step 0.0002 the largest error normalized by each
Stokes derivative peak is below 1.3 × 10⁻⁸. Each window also has a
separate adjoint projection. The rate perturbation changes collider
densities at fixed published rate tables.

This is scalar parent-level excitation with magnetic splitting in the
camera only. It omits polarized pumping, magnetic sublevel populations,
dust heating and telescope response. The [illumination control](nonlte_oh_illumination.py)
supplies continuum radiation to scalar rates. Co-spatial dust in a line
window affects propagation without automatically updating those rates.
The [nonlocal example](../examples/oh_nonlocal_scene.py) uses a different
two-level approximation with synthetic collisions.

## A small rate residual need not give a thermal null

With the same files run
`JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu python -m benchmarks.oh_balance build/oh-pair`.
This separate [four-level control](oh_balance.py) sets B and velocity to
zero and uses a 15 K gas and 15 K bath. Each main line gets its own OH
column for unit Gaussian line-centre depth in the collision-dominated
limit. Within a window keep this column fixed. Compare zero colliders,
10⁹ and 10¹⁸ para-H₂ molecules/m³. The last density is a numerical limit.

The catalog level wavenumbers give the same 1666.846066 MHz gap for
both main lines. Collisional detailed balance uses those energies.
Radiative rates and the camera use the listed rest frequencies. With
x = hν/k and gap Δ in kelvin, collision-dominated line-centre RJ
contrast in kelvin is
`x [1/expm1(Δ/T) − 1/expm1(x/T)] (1 − exp(−τ))`.
At τ = 1 the log-column derivative replaces the final factor by exp(−1).

| Catalog main line | No collisions | Finite collisions | Collision dominated | Limiting log-column slope |
|---|---:|---:|---:|---:|
| 1665 MHz | ~0 | −6.70845 | −8.21451 | −4.78066 |
| 1667 MHz | ~0 | +2.52091 | +2.91780 | +1.69809 |

All entries are mK. A disposable control sets E/h in catalog order to
(0, 53.171, 1665.402, 1720.530) MHz. Both contrasts and their JVPs
then stay below 1.5 × 10⁻⁹ mK in this CPU run. The driver also checks
centred differences. This identifies a rounding inconsistency in the
input. No catalog entries are corrected by the package. The four scalar
rates include the satellites, but the pinned magnetic file supplies
only IDs 2 and 3. No satellite polarization or far-infrared pumping
can be inferred from this four-level control.

## End-to-end cost of two windows

Run the [cost driver](oh_pair_cost.py) with the files above. Copy the
driver alone to 34f5213 for the baseline. Use a fresh process per run.

```sh
JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 python -m benchmarks.oh_pair_cost build/oh-pair --save pair.npz
```

The 8³ test repeats the two layers along z with a transverse density
gradient and a 3×3 oblique camera. Both 13-channel spectra include
absolute and contrast IQUV. Each call solves for populations inside
the trace. Geometry and catalog preparation are outside the timer.
Forward also returns fractions, convergence, iteration counts and
relative balance errors. AD targets the two spectra together with
temperature, abundance, ortho fraction, velocity and B as inputs.
The centered difference reruns both solves at perturbed parameters.

Only local blackbody Zeeman escape windows share. They must use the
same prepared rate table (gas path, retained levels and collider IDs),
temperature, width, escape length, abundance, background and collider
fractions. Density and velocity variance are common scene fields.
Named material overrides disable sharing. Array and traced parameters
must be the same object, so independently varied parameters remain
independent even at equal values. Camera transitions, polarized boundary,
dispersion and continuum opacity affect transfer after excitation.
Prescribed pumping and illumination remain separate. Nonlocal excitation
also depends on the velocity grid, angular quadrature, paths and solver
settings and remains independent. No populations persist between calls.

### FP32 local derivatives

Run both commands above with JAX_ENABLE_X64=0 for single precision.
The two-cell driver then checks Python AD against fresh SciPy solutions.
The x64-enabled run also tests both installed CLI precisions. Use separate
save files for the cost driver to compare the five directional arrays
(`jac`) and contract the FP64 Jacobian with the FP32 `probe` for VJP checks.

At ae69152, both cells converged but the normalized tangent residuals
were 0.015 and 0.0024 against limits near 1e-5. The normalization row
sums population changes, whereas other rows represent net flows in
common rate units. One balance equation is redundant by conservation.
After replacing it by normalization, slow radio levels and fast far-IR
decays still have very different column scales. In the independent
complex-step Jacobian (normalization plus flows in s⁻¹, undoing the
reference row scaling), the two condition numbers were 1.78e7 and 6.45e6.

Let D contain reciprocals of maximum absolute rate entries per column
(excluding normalization, using one for a zero column). R scales only
the normalization row by 1/max(D). The equivalent matrix B = R J D
has condition numbers 5.51 and 5.56 here. Solve B y = R b for dp = D y.
For a cotangent g solve Bᵀ z = D g and return R z. Both checks apply
the original linear operator in these coordinates with the existing
RHS-relative tolerance. Unresolved LU pivots and failed residuals
reject the derivative. Scaling cannot resolve a missing rate constraint.
FP32 windows keep independent adjoint checks. The primal and nonlocal
solvers are unchanged. FP64 now uses the same rate coordinates.

On CPU, two-cell FP32 population tangents summed to zero within 1.4e-10.
Stokes slopes agreed with SciPy within 2.4e-5 of each component peak.
On 8³ the worst FP32 versus FP64 component slope error was 4.18e-5,
and the worst projected gradient discrepancy with identical weights was
1.37e-4. Fresh FP32 differences at step 0.02 were less precise, up to
1.53% for B. Use FP64 to resolve small differences or check other regimes.
One FP32 run took 44/100/145 ms warm for forward/JVP/VJP, with 0.77 MiB
estimated VJP temporary storage and 789 MiB process peak through VJP.

### Historical FP64 window sharing at ae69152

CPU example with JAX 0.12.1, baseline → shared. Compilation includes
lowering. Each invocation synchronizes. Warm time is the median of
seven calls after the first. Temporary memory is an XLA estimate.

| Operation | Compile s | First ms | Warm ms | Temporary MiB |
|---|---:|---:|---:|---:|
| Forward | 4.41 → 4.01 | 50.6 → 34.5 | 45.6 → 27.3 | 0.376 → 0.375 |
| JVP | 7.65 → 5.89 | 79.0 → 53.2 | 69.1 → 50.6 | 1.494 → 1.430 |
| VJP | 13.07 → 10.63 | 135.3 → 89.5 | 108.6 → 73.5 | 1.589 → 1.539 |

Process high-water RSS through VJP fell from 761 to 713 MiB. Spectra,
diagnostics and JVP matched elementwise. The maximum absolute difference
in the five projected gradients was 3.8e-14 or less. The largest FD
discrepancy relative to each tangent component's peak was 2.92e-8.

### Why both precisions need separate pullbacks

Run the [adjoint audit](oh_adjoint.py) with the same catalog files and
CPU environment. The cost driver accepts `--grid 8` or `--grid 12` or `--grid 16`.
The larger box extends the alternating layers at fixed cell size.
Compare paths within a grid. The full run keeps both cameras and all
channels. The population run returns both fraction volumes so XLA can
eliminate camera work.

```sh
export JAX_ENABLE_X64=0 JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1
python -m benchmarks.oh_adjoint build/oh-pair
JAX_ENABLE_X64=1 python -m benchmarks.oh_adjoint build/oh-pair
python -m benchmarks.oh_pair_cost build/oh-pair --grid 12 --populations-only
python -m benchmarks.oh_pair_cost build/oh-pair --grid 12 --save single.npz
JAX_ENABLE_X64=1 python -m benchmarks.oh_pair_cost build/oh-pair --grid 12 --save double.npz
```

A symmetric four-state chain with rates (1, 0.001, 1) gives a counterexample
using the production FP32 transpose check. For a = (1,1,0,0)/4096 the
pullback failed on this CPU, while 1−a passed. Their sum passed because
the all-ones probe selects normalization. Opposite probes ±a both failed
but their sum passed too. At link strength 0.01 all passed. The exact
roundoff boundary is backend dependent. This synthetic control illustrates
why a single residual check after summation cannot certify individual
windows. In the actual OH pair, varying only the second of two equal
ortho fractions gives zero response in the first window.

Four passive OH cells span 17–48 K and 2e9–6e10 H₂ m⁻³. Perturbing T,
ortho fraction and log abundance together gave relative population slope
errors below 1.71e-5 against fresh SciPy roots. The independent derivative
of all eight net flows along the FP32 tangent, divided in norm by the
fixed-population forcing, was below 1.77e-6. The maximum absolute sum of
fraction derivatives was 1.86e-10. At 36 K and 2e10 m⁻³, moving from 8%
to 10% ortho produced an inversion and rejected fractions, JVP and VJP.

CPU samples at ed0d321 on JAX 0.12.1, in forward/JVP/VJP order. Each row used a
fresh process. The population probe differs from the camera probe, so
these costs are indicative and cannot be subtracted as exact stage times.

| FP32 path | Compile s | First ms | Warm median ms | VJP temp / peak RSS MiB |
|---|---|---|---|---|
| 8³ fractions | 2.7/3.9/7.6 | 19/22/53 | 13/17/43 | 0.75 / 480 |
| 8³ full | 5.5/8.9/17.3 | 101/120/175 | 44/100/145 | 0.77 / 789 |
| 12³ fractions | 2.3/3.9/7.8 | 47/57/153 | 43/74/151 | 1.75 / 485 |
| 12³ full | 5.4/12.1/18.4 | 189/162/294 | 79/160/288 | 1.78 / 811 |

At 12³, FP32 versus FP64 peak-normalized differences reached 2.81e-5
for native products and 4.29e-5 for the five directional responses.
The worst VJP discrepancy against the FP64 Jacobian with the FP32 probe
was 7.39e-5 relative. The largest FP32 centered difference discrepancy
was 1.57% for B. The population solve alone accounts for substantial
temporary storage even when only nine rays are rendered.

### Shared plane solve with independent residual checks

The same weak link at 1e-6 reproduced the rejection mismatch in FP64
with the local 2e-11 tolerance. Even an exact sum of zero can mask
two failed checks. Within each checkpointed plane, linearize the common
population solve once and apply its tangent map separately for each
window. Transposition then checks each right-hand side before accumulating
material gradients. The audit compares the paired result with explicitly
separate solves for cancellation, reinforcement and uneven magnitudes.

A JAX CPU trace (host tracer level 3, 12³ FP32 fractions VJP) counted
255 batches of 144 LU factorizations in the primal fixed point and 255
more in checkpoint replay. The two implicit solves each had 12 batches.
Together the fixed-point LU calls took about 36 ms and their triangular
solves 24 ms. Implicit LU and triangular solves totaled about 2.5 ms.
These instrumented times include profiler overhead. Saving named root
outputs did not remove replay. Sharing across the whole volume outside
the plane loop took 157 ms warm for this VJP, versus 93 ms inside.

CPU examples below use the same protocol as above. Timing varies with
host load. The gain is concentrated in FP32 reverse mode. Independent
checks cost memory, particularly compared with the old merged FP64
pullback. Temporary estimates refer to the VJP executable only.

| Path | Compile s | First ms | Warm median ms | VJP temp / peak RSS MiB |
|---|---|---|---|---|
| 12³ FP32 fractions | 2.5/4.5/5.7 | 64/86/124 | 51/78/93 | 2.25 / 506 |
| 12³ FP32 full | 4.5/9.1/15.1 | 111/171/252 | 77/164/233 | 2.28 / 772 |
| 12³ FP64 full | 5.2/10.4/14.8 | 81/151/249 | 90/139/235 | 4.92 / 840 |

### Full-volume FP64 derivative check

At 39737a5 the nine-ray derivatives passed while the 12³ FP64 population
JVP had 768 nonfinite entries. Reproduce the volume check in both
precisions using the two catalog files above:

```sh
for bits in 1 0; do
  for n in 8 12 16; do
    JAX_ENABLE_X64=$bits python -m benchmarks.oh_pair_cost build/oh-pair --grid "$n" --populations-only
  done
done
```

The failures were 48 cells × eight levels × two windows. All had
zero-based x−y = −4 and even z (24 K, H₂ density 7.904e9 m⁻³, 5% ortho,
OH abundance 3e-7). All cells converged with relative balance errors
below 8.2e-16. The affected layer's smallest independent optical depth
was positive (2.91e-8). In the old unit-RHS solve the normalization
residual reached 4.37e-11, 1.34 times the limit, with a remaining
rate-row residual norm of 2.29e-16. The independent Jacobian in physical
flow units had condition number 1.80e7, falling to 5.51 after scaling.

Both precisions now use the same equilibrated operator and dual,
with unchanged precision-specific tolerances and separate window checks.
The driver evaluates fresh SciPy roots for each distinct density and
layer and checks every level of every cell in both windows. It also
checks the directional derivative of all eight physical flows at a
representative of each material, normalized by the fixed-population
forcing. These finite differences use step 2e-4 and are independent of
the internal linear residual check.

For 12³ FP64 the worst absolute tangent discrepancy across the combined
and individual material directions was 5.54e-12. The largest relative
flow discrepancy was 1.29e-8. Velocity and field population tangents
were exactly zero, as expected for local escape. The seven-call warm
medians for fractions/JVP/VJP were 60/82/154 ms on CPU with estimated
VJP temporary storage 4.46 MiB. Timing excludes the SciPy controls.
