# M23 · Angular refinement at fixed gas resolution

At 16³ with central chords, 48 to 96 directions changed the native spectral abundance derivative by up to **1.302%**. At 96 directions the two orientations differed by at most **0.200%**. These are finite changes on one crop. Neither result establishes continuum accuracy or resolves the [gas representation error](cats_co_arrangement.md).

## Method

Use the [compact CO benchmark](cats_co_oblique_compact.md) on the 0.125 pc CATS box. Hold the 10 K gas, 85 m/s microturbulence, diagonal unresolved velocity variance, 2.725 K bath, six levels, 65 excitation samples over ±2100 m/s and 129 camera channels over ±2000 m/s fixed within each series. The abundance is 10⁻⁴ times a scalar differentiated at one. The three views are −x, −y, −z. All comparisons include re-equilibration.

Use Gauss–Legendre in polar cosine and uniform azimuth with 4×4, 4×8, 6×8 and 8×12 nodes. The first step only doubles azimuth. The last increases both angular dimensions. Positive weights sum to one for the sphere mean, with equal antipodal weights. A applies active rotations about x by 0.37 radians then y by 0.61. B repeats that composition once more. Only directions rotate.

Entries below are percentages relative to the left case. I is the maximum native intensity L2 change across transitions and views. J10 and J21 are spectral derivative L2 changes per transition, maximized over views, before spatial or spectral averaging. Scalar CO has identically zero QUV. Map is the peak-normalized derivative difference after velocity integration and area averaging to 4×4. P95 compares integrated brightness above 1% of each 16-A map peak on that common sky. Both map columns take maxima across all six maps.

## 16³ central chords

| Change | I | J10 | J21 | Map | P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16-A → 16-B | 1.828 | 2.369 | 2.520 | 2.477 | 3.454 |
| 16-A → 32-A | 2.335 | 2.607 | 2.330 | 2.840 | 3.009 |
| 16-B → 32-B | 2.352 | 1.966 | 1.811 | 1.722 | 3.050 |
| 32-A → 32-B | 0.591 | 1.148 | 1.410 | 1.293 | 1.000 |
| 32-A → 48-A | 0.257 | 0.443 | 0.813 | 0.710 | 0.352 |
| 32-B → 48-B | 0.311 | 0.553 | 0.522 | 0.522 | 0.443 |
| 48-A → 48-B | 0.400 | 0.906 | 1.336 | 1.332 | 0.515 |
| 48-A → 96-A | 0.301 | 0.435 | 0.496 | 0.349 | 0.469 |
| 48-B → 96-B | 0.298 | 0.827 | 1.302 | 1.207 | 0.435 |
| 96-A → 96-B | 0.144 | 0.172 | 0.200 | 0.144 | 0.194 |

## 8³ grouped order-two chords

| Change | I | J10 | J21 | Map | P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16-A → 32-A | 1.748 | 1.803 | 1.375 | 1.915 | 3.019 |
| 32-A → 48-A | 0.219 | 0.246 | 0.159 | 0.251 | 0.342 |
| 48-A → 48-B | 0.370 | 0.377 | 0.200 | 0.333 | 0.624 |

The paired check reuses the 48-A archive and rotates only the excitation directions. Both rules integrate 1,344 chords per target. Each archive must match the reconstructed grouped metadata including cell pitch, directions, weights and slot count. Both converged in 61 updates, with balance below 4.8e-11 and coverage within 1e-14 of unity. The maximum native derivative change occurs in the −z CO(1–0) view. The small change under this rotation gives no reason to extend the angular ladder here. Comparing this table directly with the central series would mix spatial and chord changes.

For 48-B, four fresh nonlinear solves at abundance multipliers 1 ± 0.002 and 1 ± 0.001 each took 61 updates. The maximum relative L2 spectral JVP discrepancy fell from 1.899e-6 to 4.752e-7 (fractions). Each endpoint used the independent ordered spectral replay with the displaced CO column and newly solved fractions, checked against its integrated solver maps. Collider density stayed fixed. The endpoints were computed in two parallel processes split by sign. The reproduction command runs them serially.

For the homogeneous absorber at depth 40, the discrete chord contributions at fixed directions were +0.118% (A) and −0.110% (B) in survival, −1.821% and −2.041% in logarithmic slope. These are differences from exact volume integration divided by the spherical continuum result. Angular contributions to the slope were −0.330% and +0.660%. This control isolates geometric bias for a uniform source and cannot bound the turbulent CO error.

## Checks and limits

The archive reader checks geometry, hashes, coverage, balance, normalization and agreement with an independent ordered camera. It recovers spectra from populations and their implicit tangents by complex step, adding back the incident spectrum for I. The 16³ 16-A production render independently reproduced I and its derivative within 3e-15 relative L2, with zero QUV and tangents. Fresh centred solves at steps 0.002 and 0.001 gave spectral derivative discrepancies of 1.94e-6 and 4.85e-7 as fractions. All archived balance residuals were below 7e-11.

The homogeneous control uses exact directional volume integrals at side depths 1, 10 and 40 against two independent integration orders on a sphere sector. It reports angular and discrete spatial contributions separately. At depth 40 the signed 96-A errors from angular sampling were +0.184% in survival and +0.176% in slope, while central-chord spatial contributions were −21.89% and −5.92%. Refining angles alone cannot remove that bias.

Velocity structure adds a second scale. For equal Gaussian widths the directional overlap is exp(−a²μ²), with a = |Δv|/(2σ) and μ the direction cosine relative to Δv. The sphere mean is √π erf(a)/(2a) and its logarithmic speed derivative is exp(−a²) minus that mean. On the 16³ grid σ = 100.97 m/s including thermal broadening. Divide Euclidean velocity differences by twice this width. The median, 95th percentile and maximum are 0.183, 0.755 and 1.627 for face neighbours, versus 2.283, 4.946 and 6.224 for all unordered pairs. 4.38% of all pairs exceed five. These unweighted pairs indicate possible narrow angular features. They do not measure radiative coupling or bound abundance errors.

## Runtime decision

JAX 0.12.1 FP64, one pinned CPU per process on a shared host. Synchronized first executions after compilation for 16³ A/B were 205/272, 473/362, 737/602 and 1415/1309 seconds. The 8³ order-two 48-A/B first executions took 1253/987 seconds after 15.2/14.4 seconds compilation. B used 761 MB process high-water RSS. There were no coupled warm repeats and these timings do not establish a rotation speedup. An earlier 16³ four-direction order-two solve took 1813 seconds. Linear direction scaling alone suggests about six hours for 48 directions at that order on similar hardware. This extrapolation excludes changes in iterations and hardware load.

A 16³ four-direction grouped order-two fixed-population sweep with JVP took 15.97 and 17.95 s warm at ray cap 64 versus 19.38 and 17.58 s at 16. Compiler temporary estimates fell from 4,594,848 to 4,277,344 bytes. All-cell peak-relative differences were below 5e-16. Smaller tiles did not reliably accelerate repeated chord propagation. No default changed.

### Is the Gaussian profile worth caching?

I tested two temporary variants of `cartesian_excitation_transport` at 55eaafa using the [fixed LTE sweep](cats_co_oblique_sweep.py), grouped 8³ order two, 65 channels in one tile, ray cap 64, five transitions. For the first variant, evaluate `vmap(lambda d: profile_for(*kinematics(d), channels))(directions)` before exchange and scan the resulting profiles alongside the angle geometry. For the second, supply that same array as a device argument computed outside the timed executable, an optimistic reuse test for fixed velocities and widths. Both keep angular accumulation, target normalization, upstream paths and line density differentiation unchanged. Maximum absolute differences divided by the corresponding all-cell peak were below 5e-16 for the 16-direction values and abundance JVP.

Median seconds over six synchronized warm executions per variant, rotating execution order on one pinned CPU. JVP includes the primal. The last column is a **nonphysical timing control** replacing the upstream scan with the incident bath broadcast to the target batch. It retains the local chord integral but also permits dead-code elimination of unused path work.

| Directions | Product | Ordinary | Profile array inside JIT | No upstream scan |
| --- | --- | ---: | ---: | ---: |
| 4 | Forward | 0.608 | 0.601 | 0.107 |
| 4 | JVP | 1.113 | 1.222 | 0.224 |
| 16 | Forward | 2.294 | 2.242 | 0.414 |
| 16 | JVP | 5.059 | 4.984 | 0.734 |

At 16 directions the ordinary and array JVP took 2.33/2.20 s to lower and compile and 4.72/4.75 s on first execution. Compiler temporary estimates rose from 942,432 to 5,197,512 bytes. In the separate external reuse test, ordinary versus cached took 2.329/2.441 s forward and 4.747/4.796 s with JVP, excluding the extra 4,259,840-byte input's construction. At 16³ and 48 directions that input would be 97.5 MiB. These are array sizes and compiler estimates, not allocator peaks. The timing shifts are small compared with shared-host variability. Upstream propagation and associated path work dominate this screen. No cache or bypass was retained.

## Reproduce

From the checkout with the [pinned catalog](cats_co_oblique.md#reproduce), reuse matching NPZ files when available. The full report includes hashes, per-line metrics, coverage and timings. The absorber-only check requires no catalog. Omit the three volume flags and run the plain ladder report for older archives without grouped 48-B. The measured 48-A/B NPZ SHA-256 values were `945f6ac2e48d98374278436b125181ce1240af92765f68f2a0ceee58b1c31e81` and `0eb1195d41a0264364f5dd2cf935af070be08097e0b3cba5ea63eb9637510656`. They identify those runs only, as metadata includes timing.

```sh
python -m benchmarks.cats_co_angle_ladder --absorber-only
d=benchmarks/results/local/angles
for n in 16 32 48 96; do
  python -m benchmarks.cats_co_oblique --model cats --size 16 --angles "$n" --order 1 --compact --output-dir "$d"
  python -m benchmarks.cats_co_angle_ladder "$d" --twice "$n"
done
for n in 16 32 48; do
  python -m benchmarks.cats_co_oblique --model cats --size 8 --angles "$n" --order 2 --compact --grouped --output-dir "$d"
done
python -m benchmarks.cats_co_angle_ladder "$d" --volume-twice
python -m benchmarks.cats_co_angle_ladder "$d" --volume-pair
python -m benchmarks.cats_co_angle_ladder "$d" --volume-fd
python -m benchmarks.cats_co_angle_ladder "$d" --check-native
python -m benchmarks.cats_co_oblique_sweep --grouped --size 16 --angles 4 --order 2 --jvp --compare-batch 16 --repeats 2
```
