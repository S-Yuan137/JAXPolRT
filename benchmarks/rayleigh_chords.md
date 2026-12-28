# Conservative emission chords and a local reciprocity failure

[Driver](rayleigh_chords.py) · [Matched stellar cases and centre budgets](stellar_rayleigh.md)

Run in a checkout with SciPy and JAX 0.12.1 on Linux.

```sh
for bits in 1 0; do
  OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=$bits python -m benchmarks.rayleigh_chords
done
```

## Discrete equation

Use the same nonuniform octants, fixed stars, 32 directions and native
+z camera as the earlier experiment. The angular second moment is
4π Id/3. The six mean coherencies M solve M = D + T[1.5 s P M P],
where D is the direct volume average, s the scattering rate, P the
transverse projector and T the angular mean of the volume transport.
D enters once. The camera excludes the unresolved star. There is no
thermal source, alignment or position derivative.

For each emitting cell and direction, use the existing order-two
face-pair chord rule weighted by volume. For chord length l and depth t,
E = (1−exp(−t))/t. The contribution of unit emissivity to the
emitting cell is l(1−E)/t. The fraction leaving that cell is E.
Each subsequent segment adds its length times its own E times the
surviving fraction, then attenuates that fraction exponentially.
This works for equal volumes. Multiplying each contribution by local
extinction telescopes to one minus the outgoing fraction. The same
weights integrate escape, with no power adjustment. Aggregate repeated
emitter/receiver pairs before solving the full scattering equation.

The manufactured scalar slab at t=4 and albedo .75 returns escape
.5654006380 and absorption .4345993620 with opposite log-depth slopes
−.3013397294 and +.3013397294. Centre feedback gives +.3131873372 excess.

## Fixed-angle results

Total absorption plus direct and diffuse escape differs from unit
luminosity by at most 2.2e−12 in FP64 and 7.2e−7 in FP32 across both
grids, both stars and the pure absorption and pure scattering limits.
The next check replaces **only** diffuse escape by independent fourth-order
tensor Gauss volume integration. The image checks use a separate solve
with Gauss launch points, sorted plane crossings, sparse source iteration
and a layer recurrence. Errors are maxima divided by each component's
reference peak. Real coherencies give identically zero V.

| Grid | Independent excess, chord | Centre I/Q/U error (%) | Chord I/Q/U error (%) |
|---|---:|---|---|
| 4³ thick | +7.56e−4 | 8.37 / 29.89 / 17.34 | 1.07 / 2.70 / 3.26 |
| 8³ thick | +3.32e−5 | 2.21 / 10.93 / 5.72 | .043 / .147 / .586 |
| 4³ weak | −6.93e−6 | .741 / 2.06 / .757 | .027 / .034 / .038 |
| 8³ weak | −1.71e−7 | .316 / 1.00 / .577 | .009 / .016 / .019 |

Centre excess was +.01427 and −.00747 in the two thick cases.
The independent reference has finite accuracy. On thick 4³, Gauss
order four to six moves I/Q/U by .24/1.01/.16%. Rotating the 32
directions moves them by 2.91/14.84/14.75%, and changing to 72
directions by 2.25/6.68/6.57%. These comparisons use the independent
volume solver with fixed stellar sampling.

## Why this stays experimental

For a unit source function and unit boundary radiance, the directional
cell average should be one. Test this identity by adding the reverse
ordinate's escape probability to the response to emissivity equal to
extinction. The worst cell/direction misses by **1.17% and 1.23%** in
the two thick grids. Increasing the chord order to three on 4³ still
leaves .55%. The outgoing quadrature is local to each emitter. A chord
entering another cell need not be among that cell's reverse samples.
Column conservation therefore leaves an error in the row sums.
The next useful test is a shared reciprocal path discretization that
preserves both identities before iteration. Global rescaling cannot
repair this local defect.

For the thick cases fresh centred differences in luminosity, absorption
and scattering opacity agree with I/Q/U JVPs within 2.3e−9 in FP64
and 8.3e−4 with x64 disabled (steps 1e−4 and .015). The maximum
random cotangent dot-product discrepancy divided by the sum of absolute
products is 3e−11 and 2.3e−6 respectively. V derivatives vanish.

CPU geometry took .16 / 1.49 s and 6.76 / 106.86 MiB for 4³ / 8³.
Three-call synchronized warm medians for forward / JVP / VJP on 8³
were 232 / 409 / 454 ms in FP64 and 162 / 233 / 236 ms in a separate
FP32 run. XLA temporary estimates were 212 / 460 / 713 MiB and
113 / 237 / 384 MiB respectively. The driver prints compilation,
first execution and process high-water RSS separately. The explicit
geometry and derivative storage already cost substantially more than
the centre calculation. No larger-grid speedup is inferred.

[Shared reciprocal through-rays and the limits of area fitting](reciprocal.md)
