# Pixel pitch, ray averaging and the beam

Use the pinned scene and view A from [core_resolution](core_resolution.md).
Reuse its 8² LTE GL8 products or generate just those below. Keep the same
32³ cube, 18 K gas, OH windows, independent dust, common perturbation,
0.21 pc field and 45×32 arcsec beam at 27°. This isolates LTE sampling.
No excitation length is used or varied.

```sh
set -e
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu
for x in 1 0; do
  export JAX_ENABLE_X64=$x
  for p in 8 16 32; do
    python benchmarks/core_resolution.py scene 32 1 8 0 "$p"
  done
done
export JAX_ENABLE_X64=1
for s in 2 3; do python benchmarks/core_resolution.py scene 32 "$s" 8 0; done
python benchmarks/core_pitch.py scene
```

The final argument to the renderer sets the pixels per side. Pitches
are 38.7, 19.3 and 9.67 arcsec. All three images use fresh rays.
At 32² the rays also form a 4×4 midpoint rule in each original pixel.
The audit checks that binning 16² native samples reproduces the
corresponding 8² four-ray means. Frequency integration of native
contrast commutes with this fixed achromatic linear beam. All nodes
have undergone full ordered propagation first.

**Reference.** Sum the analytic unit-integral Gaussian times the
fine solid angle over the 32² sources, with zero exterior contrast.
Evaluate at the same 32² positions and average onto common 8² areas.
This is finite midpoint quadrature on both sides. It cannot measure its
own ray error. For the separate centre diagnostic evaluate that same
sum directly at each requested output centre.

Numbers are percent maximum absolute discrepancy over common pixels
and channels divided by the reference peak of each component. Total
compares the one-ray production receiver after area binning. Rows for
dust use beam contrast. Tangents use their own peaks.

| product | pitch | I | Q | U | V |
|---|---|---:|---:|---:|---:|
| OH1665 | 8² | 29.0 | 99.5 | 82.3 | 67.6 |
| OH1665 | 16² | 2.78 | 8.68 | 11.19 | 6.57 |
| OH1665 JVP | 8² | 31.4 | 100.8 | 87.2 | 69.1 |
| OH1665 JVP | 16² | 2.38 | 8.12 | 15.37 | 5.64 |
| OH1667 | 8² | 27.2 | 101.8 | 83.6 | 64.3 |
| OH1667 | 16² | 2.38 | 7.30 | 12.19 | 6.01 |
| dust | 8² | 19.2 | 87.6 | 31.1 | zero |
| dust | 16² | 1.93 | 5.11 | 5.91 | zero |

The central half-width-by-half-height aperture (middle 4×4 original
pixels) gives OH1665 integrated I contrast of 0.03656, 0.03640 and
0.03636 Jy km/s against 0.03634. This apparent stability would miss
the large polarization errors.

## Which refinement helps?

* **Ray sampling.** Keep the 8² kernel fixed. Relative to 16 rays per
  pixel, OH1665 U differs by 66.2%, 14.1% and 6.2% for 1, 4 and 9 rays.
* **Pitch.** Average identical 32² source rays into each grid before
  applying the normalized production stencil. Even with those averages,
  OH1665 U differs from the common-area reference by 27.3% at 8² and
  2.39% at 16². These errors and ray errors have different denominators
  and can cancel. For centre samples the corresponding wide-stencil
  discrepancies are 12.2% and 5.23%.
* **Area model.** Assigning each source mean uniformly across its cell
  and integrating with the fine operator gives 13.8% and 4.30% U error.
  This tests a piecewise-constant source assumption only. It loses
  intra-pixel structure and does not consistently improve the result.
* **Support.** Compare half-width 5 against 12 at fixed pitch. At 32²
  the smaller stencil contributes 0.31% in OH1665 Q. At 8² the support
  difference is negligible despite severe undersampling. The public
  kernel explicitly samples and normalizes a discrete stencil. Independent
  dense sums matched its outputs. A flat field loses response at the
  boundary as expected with zero exterior. A central weak U impulse
  retains unit summed gain and creates no Q.

For this field, a 5% weak-polarization target warrants going beyond
16² and independently checking subrays at the chosen pitch. Increase
kernel support with resolution and check against a wider stencil.
No absolute convergence guarantee follows from 32².

CPU image plus JVP warm medians over three synchronized calls were
2.40 → 9.45 s FP64 and 2.30 → 8.81 s FP32 from 16² to 32². Both
precisions passed projected adjoint checks and FP64 passed fresh FD.
The audit prints all component and tangent errors including FP32
versus FP64. No accelerator tests.
