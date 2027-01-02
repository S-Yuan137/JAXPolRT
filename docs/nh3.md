# Para-ammonia inversion spectra

In a cold slab, do selective collisions and radiative coupling move the
(1,1) main group in the same direction? At 10 K, para-H₂ density
10⁴ cm⁻³ and para-NH₃ column 10¹⁵ cm⁻², they act in opposite directions
in the two controls below. The effects are each about 2% of the integrated
main signal. The satellites respond differently.

## Run from the repository root

Use the prototype dependencies. The CPU run used Python 3.12, JAX 0.12.1,
NumPy 2.5.5 and SciPy 1.18.1. Only the last two commands need pythonradex 3.0.3.

```sh
curl -fsSL 'https://home.strw.leidenuniv.nl/~moldata/datafiles/p-nh3%40loreau.dat' -o p-nh3.dat
export OPENBLAS_NUM_THREADS=1
python -m benchmarks.nh3 p-nh3.dat
python -m benchmarks.nh3_reference p-nh3.dat
python -m benchmarks.nh3_checks p-nh3.dat
python -m benchmarks.nh3_lvg p-nh3.dat
python -m benchmarks.nh3_slab p-nh3.dat
```

[The example](../benchmarks/nh3.py) uses the existing shared-frequency solver
and population camera. For a single spectrum use

```python
from pathlib import Path
import jax
from benchmarks.nh3 import catalog, slab, receiver

jax.config.update("jax_enable_x64", True)
gas = catalog(Path("p-nh3.dat"))
column = 1e15
state = slab(gas)(1e4, column, 10.)
if not state.converged:
    raise ValueError(gas.transition_ids[state.inverted.ravel()])
channels = receiver(gas)(state, column)
print(0.2 * channels.sum(-1))  # K km/s
```

The [LAMDA NH₃ file](https://home.strw.leidenuniv.nl/~moldata/NH3.html)
is checked against SHA-256
`57482f483959fef4f11d556141a82a446f344879393309cbb4282c40d2315aa3`.
It gives CDMS (Dec 2020) nitrogen quadrupole structure, F from J and
nitrogen spin 1, without the proton magnetic splitting. All 48 levels
(including distinct equal-energy entries 19 and 20), 115 lines and 1127
downward [Loreau et al. 2023](https://doi.org/10.1093/mnras/stad2979)
para-H₂ rates enter the calculation. Level pair 4→1 is absent and contributes
no collision term. The example interpolates linearly within 5–100 K,
uses detailed balance with tabulated level energies for upward collisions,
and uses catalog frequencies for radiation. Both species are para only.

## What the receiver measures

A homogeneous plane-parallel cell of thickness 10¹⁵ m sees a 2.73 K CMB
on both faces, with no dust. The thickness converts column into molecular
density independently of collider density. Each cell has one population
vector determined by the radiation averaged along its full chord.
The static calculation uses reflection symmetry and 12 Gauss–Legendre
nodes on 0 < μ < 1. FWHM is 1 km/s (σ = 424.66 m/s).
The union of ±8σ windows is sampled once at ≤200 m/s spacing, with each
Doppler profile normalized on this grid. Seven line slots per node suffice
here. The iteration tolerance is 10⁻¹⁰ with a 4000-step limit.

The normal ray includes all 13 components of the two doublets. Other
lines are over 10,000σ away from these channels. Each group spans ±2.1 km/s
around the listed LAMDA ID, in 21 channels of 0.2 km/s with five midpoint
samples each, in increasing frequency. Values below integrate signed
Rayleigh–Jeans brightness above the CMB in K km/s. The main groups blend
IDs 2 and 6, and 7, 9 and 13 respectively.

| Group | IDs (1,1) / (2,2) | Full (1,1) | Full (2,2) | Statistical (1,1) | FIR overlap only (1,1) |
|---|---|---:|---:|---:|---:|
| Red outer | 1 / 8 | 3.46733 | 0.06231 | 3.36085 | 3.40284 |
| Red inner | 3 / 10 | 4.31070 | 0.06501 | 4.32905 | 4.15112 |
| Main | 2 / 9 | 7.94614 | 0.90341 | 8.11811 | 7.77590 |
| Blue inner | 5 / 12 | 4.29065 | 0.06476 | 4.30581 | 4.10589 |
| Blue outer | 4 / 11 | 3.44498 | 0.06232 | 3.31742 | 3.35279 |

The statistical control retains overlap. It reconstructs a spin-free
downward rate for each pair of distinct (J,K,parity) triplets by summing
over final F and averaging over initial F with degeneracy weights. It
redistributes this rate in proportion to final 2F+1 (Eq. 4) and sets
within-triplet quasi-elastic rates to zero. This approximation uses the
rounded LAMDA table and changes both collision effects together.

The FIR-only control retains the tabulated collisions and isolates each
microwave inversion transition during excitation. All controls use the
same blended receiver. At 10¹³ cm⁻² the (1,1) main areas with all, FIR-only,
inversion-only and no overlap are 0.179519, 0.178890, 0.179530 and 0.178902.
At 10¹⁴ and 10¹⁵ cm⁻² isolating the FIR lines in either control inverts
(2,1) IDs 24 and 26. No spectrum is accepted from those solutions.

## Numerical and physical limits

The full 10 K decade grid covers densities 10²–10⁹ cm⁻³ and columns
10¹²–10¹⁵ cm⁻². Of 32 points, 28 pass. The two lowest densities at the
two highest columns fail passivity even though the rate residual is small.
An inversion anywhere invalidates the slab. These are diagnostics of a
passive model, with no prediction of maser emission or observed anomalies.

[The SciPy check](../benchmarks/nh3_reference.py) shares the catalog and
quadrature nodes, builds rates independently, integrates the exponential
slab solution and solves for log populations with a nonlinear root finder
(tolerance 10⁻¹¹, log balance residual below 10⁻⁹). Its camera evaluates
all 115 lines. At 10⁴ cm⁻³ across the four columns, peak sampled (1,1)
optical depth ranges from 0.00664 to 4.67. Across both collision choices
the largest relative population difference is 4.71×10⁻⁹ or less and the
maximum channel difference is below 4.71×10⁻¹¹ K. Both calculations also
reject the same lines at 10³ cm⁻³ and 10¹⁴ cm⁻².

[The LVG check](../benchmarks/nh3_lvg.py) separately runs pythonradex
with overlap disabled. Its rectangular width √(2π)σ matches Gaussian
peak opacity. For the common escape probability (1−exp(−τ))/τ
(`LVG sphere`), 19 of 32 points are passive in both codes and all
48 populations agree to within 6.26×10⁻⁷ relative. The other 13 have
inversions. The additional `LVG sphere RADEX` runs use that package's
expanding-sphere prescription for the isolated F=0→1 / F=2→2 radiation
temperature ratio (IDs 1/2, [Fig. 2](https://arxiv.org/abs/2309.01542)).
At 10⁴ cm⁻³, recoupled versus statistical ratios are 0.266854 versus
0.266821 at 10¹² cm⁻² and 0.270177 versus 0.269226 at 10¹³ cm⁻².
This comparison neither executes the original RADEX program nor tests
the full-chord overlap closure. The isolated ratio differs from the
satellite / blended-main area ratio.

## Two moving layers and derivatives

[The refinement checks](../benchmarks/nh3_checks.py) split the slab into
two identical halves moving along the normal at −Δv/2 (far) and +Δv/2
(near). Pass `jump=300.` in m/s to both solver and receiver to select this
geometry. Positive velocity shifts a line to higher frequency along +z.
JAX solves both cells with both hemispheres. The reference exploits mirror
symmetry to solve one population vector, integrates each half-chord, and
uses the emerging far intensity as the near boundary for each μ.

At 13 K, 10⁴ cm⁻³ and 10¹⁴ cm⁻², Δv of 0, +300 and −800 m/s gives (1,1)
main areas 1.80401, 1.81928 and 1.88106 K km/s respectively. Across these
cases the largest relative population and absolute channel differences
from SciPy are below 5.11×10⁻¹⁰ and 4.67×10⁻¹² K. At +800 m/s both methods
flag ID 24. Refining from 12 to 24 angles per hemisphere and from 200 to
100 m/s retains the rejection and changes valid areas by at most
1.47×10⁻⁵ K km/s. These two uniform layers do not resolve excitation
gradients within a layer.

For the +300 m/s case the log derivatives of the (2,2)/(1,1) main area
ratio with respect to collider density, column, kinetic temperature and
velocity difference are 0.0245174, 0.0868624, 2.781139 and −0.0135814.
Forward and reverse JAX derivatives agree with independent SciPy central
differences at ±10⁻⁴ in log parameters (relative tolerance 10⁻⁵, absolute
10⁻⁷). The temperature stays between table knots. The column derivative
also describes abundance at fixed collider density and path length.

For the static 10 K slab at 10⁴ cm⁻³ and columns 10¹³–10¹⁵ cm⁻², maximum
absolute area changes for 6→12→24→48 angles are 2.48×10⁻⁴, 3.10×10⁻⁵ and
1.69×10⁻⁶ K km/s. Halving the excitation grid spacing at order 24 changes
areas by at most 2.56×10⁻⁷ K km/s. Doubling the receiver sampling changes
individual channel means by less than 0.93 mK. These discretization
effects exceed the differences between solvers on matched grids.

## Full overlap in an independent static slab code

[The pythonradex 3.0.3 slab benchmark](../benchmarks/nh3_slab.py) uses
`static slab`, Gaussian FWHM 1 km/s and `treat_line_overlap=True` with
the same CMB, no dust and 10 K gas. It checks both readers' 48 energies
and weights, 115 line endpoints, frequencies and A coefficients, and all
1127 para-H₂ collision rows at all 11 temperatures. The package identifies
192 overlapping pairs by intersecting ±1.57 FWHM intervals. This is a
pair-selection rule for excitation. JAX integrates the shared frequency
grid without imposing this pair cutoff.

Both approaches average radiation over depth and angle for one uniform
population vector. For total normal optical depth τ, the escape factor is
the integral of μ[1−exp(−τ/μ)]/τ over 0 < μ < 1. JAX uses 192 angular
nodes and 100 m/s excitation spacing for this check. For the thin case,
increasing 96 to 192 changes areas by under 2.45×10⁻⁶ relative.
Pythonradex interpolates an integral tabulated with 200 equally spaced
μ points from 10⁻⁵ to 1, taking β = 1 below τ = 10⁻⁵. Its Gaussian
profile integrals use adaptive trapezoids with a 1% change criterion.
Its mean relative excitation-temperature iteration target here is 10⁻¹⁰
over all positive-opacity lines.

The package's normal-ray spectrum returns S[1−exp(−τ)]. We subtract
the absorbed CMB at each frequency before averaging into the same 210
signed channels. At 10⁴ cm⁻³ the maxima below compare JAX to **stock
pythonradex**. Relative errors use pythonradex as denominator.

| Column (cm⁻²) | Max relative population | Max absolute fraction difference | Max channel difference (K) | Max relative area, all ten groups |
|---|---:|---:|---:|---:|
| 10¹² | 1.74×10⁻³ | 7.21×10⁻⁶ | 4.84×10⁻⁶ | 5.82×10⁻⁴ |
| 10¹⁴ | 9.07×10⁻⁴ | 2.37×10⁻⁷ | 1.10×10⁻⁵ | 1.49×10⁻⁴ |

At 10¹⁴ cm⁻² the (1,1) main areas are 1.647722 and 1.647733 K km/s,
and the (2,2) main areas are 0.092540 and 0.092551 respectively.
The largest relative population discrepancies are in levels 20 and 29
for the thin and moderate cases, with fractions 3.08×10⁻¹¹ and 1.38×10⁻¹².
At 10³ cm⁻³ and 10¹⁴ cm⁻² both codes flag IDs 22, 23, 24, 26, 27, 31
and 32. The benchmark excludes this case from spectral comparisons.
A divide warning can arise in `rate_equations.py` when NumPy evaluates
the unused branch of the zero-opacity selection. The checks require
finite optical depths, normalized positive populations and finite
accepted spectra.

Two diagnostics help interpret the differences.

* With pythonradex populations fixed, applying the independent slab
  camera above instead of the package camera changes channels by at most
  5.06×10⁻⁸ and 4.06×10⁻⁶ K respectively. Pythonradex uses ΔE/h for
  Einstein B, catalog centers for the profiles and running frequency
  in the opacity denominator. JAX uses the catalog rest frequency for
  the line coefficients.
* In a separate **modified** pythonradex calculation, replacing only
  its angular escape table by the analytic integral [½−E₃(τ)]/τ reduces
  maximum relative area differences to 6.63×10⁻⁶ and 5.53×10⁻⁶ or less.
  The largest relative population differences become 1.19×10⁻⁶ and
  1.41×10⁻⁴ or less. Angular integration explains much of the thin-case
  discrepancy. This diagnostic does not enter the stock acceptance checks.

This comparison covers a static homogeneous slab. The moving layers still
have only the independent SciPy reference.

## Can MOLPOP-CEP check this overlap calculation?

A source audit of [MOLPOP-CEP c358267](https://github.com/aasensio/molpop-cep/tree/c35826774521ee9c9c440646ddd559d2d6ea821e/Source)
([paper](https://arxiv.org/abs/1806.02611)) found two barriers to a
matched external test. No MOLPOP-CEP spectra or populations were used.

* **Multiple zones.** In `Source/io_molpop.f90:62–81,265–290`, CEP selects
  `kbeta=3`. Overlap requires `kbeta=2` (single-zone SLAB) and disallows
  dust absorption. There is no CEP overlap path for the two moving layers.
* **Single zone.** Even for a static dust-free slab, the overlap index
  misses 14 nonzero transitions at 10 K. The input routine weights A by
  the upper Boltzmann weight before `molpop.f90:155–163` calls `numlin`
  (`io_molpop.f90:739–751,1060–1067`). The line list requires weighted
  A ≥ 10⁻¹⁶ (`maths_molpop.f90:1372–1405`). The rate and overlap loops
  instead skip only zero A and look up indices by matching endpoints
  (`sol_molpop.f90:435–445,540–575`). For missing entries those searches
  cannot assign the intended index. A converged run would not establish
  that all 115 lines were coupled correctly.

Reproduce the line-list check using the download above and the constants
from `maths_molpop.f90:1489–1491`. Both the original energy zero and
the para ground state as zero give IDs 86–88, 90–91, 95–96, 105–107,
109–110 and 114–115.

```python
from math import exp
from pathlib import Path

rows = Path("p-nh3.dat").read_text().splitlines()
levels = [tuple(map(float, row.split()[1:3])) for row in rows[7:55]]
hc_k = 6.62606876e-27 * 2.99792458e10 / 1.3806503e-16
for zero in (0., levels[0][0]):
    missing = []
    for row in rows[58:173]:
        line, upper, _, a, *_ = row.split()
        energy, g = levels[int(upper)-1]
        if 0 < float(a)*g*exp(-hc_k*(energy-zero)/10) < 1e-16:
            missing.append(int(line))
    print(missing)
```

There is also a spectroscopy mismatch. The molecule reader derives
frequencies from level differences (`io_molpop.f90:1030–1054`). Rounded
energies collapse the 600 Hz separation of IDs 2 and 6. Even refitting
energies cannot exactly preserve the listed frequencies. The closed
level cycle ν₇ − ν₈ + ν₁₃ − ν₁₁ gives −100 Hz instead of zero.

The single-zone algorithm does include frequency-dependent absorption.
For 1 km/s FWHM its Doppler width is 0.60056 km/s. It admits neighbors
within five Doppler widths, uses a fixed 16-point Hermite rule and an
exponential-integral slab average, and falls back to isolated escape
when self-absorption probability is below 10⁻³
(`sol_molpop.f90:442–465,526–598`, `maths_molpop.f90:1248–1302`).
The CMB is evaluated at line centers (`io_molpop.f90:352–367`).
Thus a thin isolated-line agreement alone would not test overlap.
The static full-overlap checks above use SciPy and pythonradex.
