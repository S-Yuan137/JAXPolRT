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
FP64 windows now share its solution within a single render. Compare the fractions and verify convergence. Natural damping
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

FP32 keeps independent solves. On this fixture all primal cells converge,
but the implicit derivative residual check rejects the joint tangent and
the temperature, abundance and collider adjoints. With JAX_ENABLE_X64=0
the cost driver saves the diagnostic arrays when requested and raises
FloatingPointError. The original two-cell case also showed normalized
tangent-system residuals of 0.015 and 0.0024 against limits near 1e-5,
dominated by the population normalization row. Use FP64 for these
derivatives. No linear tolerance was relaxed.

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
