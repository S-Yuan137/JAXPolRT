# M23 · Velocity arrangement at fixed aperture

[简体中文](cats_co_arrangement.zh-CN.md) · [Spatial refinement](cats_co_refinement.md) · [Experiment](cats_co_arrangement.py) · [Regression tests](../tests/test_cats_co_arrangement.py)

## An exact loss of information

Consider two equal-area rays, each containing two equal lengths. Set a uniform unit source with zero incident intensity. Two Gaussian centres give full-path optical depths 4 and 0.04 at the reference frequency. On each ray, mix one segment of each kind or segregate the kinds by ray. Both arrangements have the same velocity histogram, covariance and mean opacity spectrum at **every** frequency. At the reference frequency their ray depths are (2.02, 2.02) and (4, 0.04).

For abundance factor $A$, intensity is $1-\exp(-A\tau)$ and its derivative is $\tau\exp(-A\tau)$. The mixed-to-segregated ratio of mean derivatives is 4.798176 at $A=1$ and 1.001943 at $A=0.001$. The test checks individual ray spectra and JVPs against these transfer laws. The missing information is how opacity is distributed among rays. Reordering depths on one ray with the same source and total depth has no effect.

## Frozen excitation

Use the 16³ CATS crop at 10 K. Copy each archived 8³ population vector (four rotated directions, order two) to its eight children. Freeze these fractions and differentiate only the ordered [camera](cats_co_camera.py) by complex step in $A$, with CO/H₂ = $10^{-4}A$. Each 2³ block has a common source per transition. The parent archive is checked against the catalog, crop, angular rule, convergence diagnostics and an independent camera replay.

The table shows median relative L2 changes in percent over seeds 0–7 for −z CO(1–0). Compare against intact gas in each experiment. Native errors include all 16 × 16 rays and 129 channels. Aperture errors average rays **before** differencing the spectra. Map errors integrate contrast over velocity first. All use the corresponding intact observable's L2 norm.

| Within each parent | Native I contrast | Native derivative | Aperture I contrast | Aperture derivative | Integrated map derivative |
| --- | ---: | ---: | ---: | ---: | ---: |
| Move density and XYZ velocity together | 15.07 | 47.18 | 2.65 | 12.31 | 5.74 |
| Move only XYZ velocity | 15.17 | 47.35 | 2.64 | 12.16 | 5.68 |
| Move velocity within adjacent density ranks | 6.51 | 20.34 | 1.02 | 5.82 | 3.98 |
| Equalize density first, then move velocity | 15.16 | 47.37 | 2.64 | 12.18 | 5.67 |

The paired shuffle preserves the complete parent density–velocity distribution, including mass-weighted covariance. Its aperture derivative changes by 11.65–12.52%. The equal-density experiment has its own equalized baseline. Rank pairing restricts both the number and size of moves, so differences between rows cannot be assigned additively to density correlations.

A separate −z control reverses each pair of depth siblings without moving material across rays. Moving just the velocity changes the native derivative by 1.008% and the aperture derivative by 0.452%. Carrying density along or equalizing it first leaves both unchanged to within 4e-14%. This isolates velocity–column association at fixed ray membership. With varying excitation, order along the ray can matter too.

## Coupled controls on all 4096 cells

The [production renderer](../jaxpolrt/forward.py) solves the six-level problem again for every layout. Use the [CATS configuration](../examples/cats_co.toml) with six equal-weight signed axes, central chords, 65 excitation velocities over ±2100 m/s, ray batch 64 and Krylov restart 16. The camera keeps the three negative-axis views, both transitions, ±2000 m/s and 129 channels. Excitation and camera use 85 m/s microturbulence in addition to thermal width. Each JVP includes the change of excitation with abundance.

For seed zero, shuffling paired gas changes the −z CO(1–0) native derivative by **32.42%**, the aperture derivative by **5.70%** and its integrated map derivative by **6.68%** in relative L2. Keep the original arrangement in the quarter of parents with highest mass-weighted z velocity variance and shuffle the rest. Those errors fall to 17.86%, 1.86% and 3.99%. Keeping one random quarter instead (seed 1) gives 27.74%, 5.36% and 5.82%. These are matched interventions in one crop. The frozen results use a different excitation rule and source, so subtracting them would not isolate re-equilibration.

### Selective gas resolution

The next control removes the shuffle. Rank all 512 parents by the trace of their mass-weighted velocity covariance. Retain the measured density and velocity of all eight children in the selected parents. Elsewhere repeat the volume-mean density, mass-weighted velocity and diagonal unresolved variance. This preserves the parent mass, momentum and axis second moments. The unresolved variance enters only where the fine velocity has been replaced. All axes see the correct projected variance for this diagonal rule. An oblique study would also need cross terms. Every cell still has its own unknown populations.

Compare each solution to the intact six-axis solution. In the table, average W and dW/dA over aligned 4 × 4 blocks of sky rays to form the common 4 × 4 sky. Report worst relative mean change, bright-pixel 95th percentile relative change (1% intact peak mask), and maximum derivative difference normalized by each intact derivative map peak. Take maxima across six maps as in the [refinement protocol](cats_co_refinement.md). Also show the peak-normalized integrated derivative error without binning and the worst native spectral derivative L2 error. All entries are percentages. The brightness anchor here is the intact solution on the same transport grid.

| Parents retaining fine gas | Mean | P95 | Response 4×4 | Response 16×16 | Native spectral JVP |
| --- | ---: | ---: | ---: | ---: | ---: |
| 25% random | 2.714 | 6.221 | 6.520 | 19.232 | 28.316 |
| 25% by trace | 1.511 | 4.207 | 3.712 | 11.717 | 22.073 |
| 50% | 0.679 | 2.004 | 2.240 | 7.007 | 12.996 |
| 75% | 0.156 | 0.568 | 0.590 | 3.804 | 6.463 |
| 87.5% | 0.053 | 0.264 | 0.591 | 2.224 | 3.266 |
| 93.75% | 0.026 | 0.216 | 0.293 | 1.862 | 1.894 |

**Binning hides material sensitivity.** At 50% the common-sky changes fall below 1%, 3% and 3%, yet native spectral derivatives still differ by 13%. Only at 480 of 512 parents did the tested subsets bring that metric below 3%. The response on the common sky is slightly nonmonotonic. This is sensitivity to replacing known gas within one finite grid. It gives no bound for unresolved scales.

Every selection took 85 updates, maximum balance error below 7.4e-11 and profile integrals within 1e-14 of unity. A separate `jaxpolrt forward` run with intact and 87.5% NPZ fields reproduced the maximum mean change of 0.0533%. Synchronized JVP repeats took 13.18–14.41 s per layout with process peak RSS 758,358,016 bytes. Keeping fewer measured gas values did not shrink the transport grid. There is no demonstrated solver speedup. The solver initializes at thermal equilibrium and exposes no population seed. This experiment leaves its iteration unchanged.

## Numerical checks and costs

* Fresh axial solves at $A=1\pm h$ give maximum native spectral JVP errors of 2.00e-6 and 5.00e-7 as fractions at $h=0.002$ and 0.001. These relative L2 errors use the JVP norm and cover both lines and three views.
* Changing the intact 16³ **central** rule from four rotated directions to six axes changes the common-sky integrated derivative by 17.53% and the mean by 5.03%. Against the archived four-direction **order-two** solution the changes are 9.37% and 8.98%, with both angular and chord rules changed. Neither is an estimate of the continuum error. The [previous spatial test](cats_co_refinement.md) remains unresolved.
* FP64 JAX 0.12.1, one CPU core per process, shared host. The paired experiment's intact JVP took 1.89 s to lower, 10.66 s to compile, 13.89 s on first execution and 13.85 s on a synchronized repeat. Later layouts reuse the executable. Compiler temporary storage was 37,023,344 bytes. Linux process peak RSS through the four layouts was 727,674,880 bytes including compilation. CPU allocator peaks were unavailable. No CUDA timings.

## Reproduce

Use the repository root, test and prototype dependencies, and the [pinned CO catalog](../docs/tutorials/cats-co.md). The two coupled studies need no prior population files. Each command emits JSON. The full six-axis runs take minutes on a single CPU core.

```sh
python -m pytest -q tests/test_cats_co_arrangement.py
python -m benchmarks.cats_co_arrangement --coupled
python -m benchmarks.cats_co_arrangement --selective
```

Use existing [oblique archives](cats_co_refinement.md#reproduce) when available. Only generate missing inputs. The 16³ order-two reference alone took about 1813 s on the original CPU run.

```sh
d=benchmarks/results/local/arrangement
python -m benchmarks.cats_co_oblique --model cats --angles 4 --size 8 --order 2 --compact --output-dir "$d"
python -m benchmarks.cats_co_arrangement --directory "$d" --seeds 8
for q in 1 2; do
  python -m benchmarks.cats_co_oblique --model cats --angles 4 --size 16 --order "$q" --compact --grouped --output-dir "$d"
done
python -m benchmarks.cats_co_arrangement --verify "$d"
```

In JSON, `errors` and frozen metrics use percentages with axes (contrast, derivative) × (−x, −y, −z) × (1–0, 2–1). Depth swaps retain only −z and finite differences only the derivative. The `compare` summaries in `common_sky` and `integrated` use fractions. Diagnostics list convergence, updates, maximum balance error and the lower and upper profile integrals. Selection and permutations are frozen during differentiation.

| Input | SHA-256 in this run |
| --- | --- |
| CATS crop | `b3c8aeac52580f10adf88be3a766fbffa3988efae6954237a212c7e1d13ffca8` |
| CO catalog | `dff14afbae7ec8cff5b9ba144519d3ef45075a4e2fc32fac3394683c7a2068c9` |
| 8³ compact order 2 | `1a6962bea14b80946dc5d4beb0f3143a11be3d59047a9e38cbdbea5acc1cb0f1` |
| 16³ grouped order 1 | `e8d44dc83e06c284b7b3ee1eee4bfbdee5113d3e278b4cadcd9892be62c24b38` |
| 16³ grouped order 2 | `22376fcac85df38ef38d4517757d8a007fec7ccc6cf616e4b739ee5cbb59b9e8` |

Regenerated archive hashes can change because the files include timings.
