# Shared through-rays for Rayleigh scattering

[Experiment](reciprocal.py) · [Emission chords, reference and matched cases](rayleigh_chords.md)

With JAX 0.12.1 and SciPy on Linux run

```sh
for bits in 1 0; do
  JAX_ENABLE_X64=$bits JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 python -m benchmarks.reciprocal
done
```

## Matching physical volume

Each antipodal pair shares a single ordered sequence of grid crossings
per ray, reversed for the opposite sign. Split each upstream face cell
into q² squares and trace the midpoints through the entire box. For
unit direction d and grid side n, the initial projected area on face
axis i is a = |dᵢ|/(nq)². For voxel c and ray r form the sparse matrix
A(cr) = length(cr) a(r) n³. The true voxel volume is 1/n³.

Solve A δ = 1 − A 1 and aᵀδ = 0 with zero-start LSMR for a small
Euclidean relative correction. Require finite δ, min δ > −1 and both
constraint residuals below 1e−10. Thus a(1+δ) is positive for every
active ray, identical in both directions, and fixed before evaluating
any material. No intensity or power is rescaled. The driver reports
coverage and correction extrema per pair, followed by row and column
errors in both directions. Geometry checks use host doubles.

| Grid | q | Worst raw relative volume error | Corrected | Minimum area multiplier |
|---|---:|---:|---:|---:|
| 4³ | 4 | .0302 | <1.5e−14 | .834 |
| 8³ | 5 | .0205 | <1.5e−13 | .388 |

For segment length l, depth t and E=(1−exp(−t))/t, outgoing radiance
is incoming times exp(−t) plus emissivity times l E. Mean radiance is
incoming times E plus emissivity times l(1−E)/t. Accumulate means with
area × length / true volume. The receiver and emitter factors l E
exchange under reversal, with identical intervening attenuation.
This gives transpose symmetry for equal voxel volumes. Independently
propagate a unit source function with unit boundary, then work backwards
from the exit to sum local loss, downstream loss and escape per emitter.
Both identities hold within 2e−13 for the tested 32 ordinates. The
six-component implicit solve uses equal antipodal weights and the same
transverse projector in both signs. Escape uses both outgoing beams.

## Limits of the improvement

Rotating the same 32 directions by rotation vector (.31,−.13,.25)
on 4³ preserves the angular moments but gives a minimum multiplier
of −.292 on a failing pair. The driver explicitly checks rejection.
This rules out unconditional use of this fit. It does not prove that
all positive quadratures are impossible. With 72 unrotated directions
the thick 4³ solve succeeds and I/Q/U differ by .117/1.51/2.13%
from the matched volume reference. The independent angular controls
in the linked experiment hold the volume integration fixed, including
for the rotation that the fit rejects.

At 32 angles the peak-normalized discrepancies against the independent
four-point-per-axis volume integration are percentages below. V is zero.
Finite reference uncertainty matters, particularly for weak polarization.

| Case | Shared I/Q/U | Emission chord I/Q/U |
|---|---|---|
| Thick 4³ | .961 / 4.17 / 2.54 | 1.07 / 2.70 / 3.26 |
| Thick 8³ | .043 / .909 / .120 | .043 / .147 / .586 |
| Weak 4³ | .021 / .059 / .048 | .027 / .034 / .038 |
| Weak 8³ | .006 / .013 / .027 | .009 / .016 / .019 |

The paired budget closes within 2.1e−12 in FP64 and 6e−7 with x64 off,
including pure limits. Substituting independent escape gives −2.10e−4
and −7.70e−5 of luminosity in the thick cases. The latter is worse in
magnitude than +3.32e−5 with emission chords. Thick-case luminosity and
opacity JVP errors against fresh centred differences stay below 2.3e−9
and 6e−4 respectively for FP64 and FP32. Random adjoint discrepancies
stay below 3e−11 and 2.3e−6. V tangents vanish.

On 8³ the shared paths took 4.15 s to prepare and 14.65 MiB to store.
FP64 forward/JVP/VJP XLA temporary estimates were 95/179/281 MiB,
down from 212/460/713. Synchronized three-call warm medians were
1.02/3.36/3.81 s versus the earlier .23/.41/.45 s. FP32 took
.47/1.02/1.17 s with 49/91/145 MiB temporary storage. CPU processes
overlapped during parts of timing, so these are indicative costs only.
The repeated scans, rotation failure and mixed Q/U results leave this
as a benchmark with no change to production defaults.
