# Sampling finite-field OH and dust responses at fixed physical scales

[Driver](core_modes.py) · [Pinned inputs](core_joint_camera.md) · [Zero-field channel comparison](oh_information.md)

Use the same dependencies and default prepared view as the linked study.
Run one CPU process at a time. The final argument switches on separate
forward and reverse timings, the adjoint dot test and fresh centered FD.

```sh
set -e
export PYTHONPATH=. JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 JAX_ENABLE_X64=1
python benchmarks/core_joint_camera.py OH_DIR core_snap042id001.pickle scene --prepare-only
mkdir modes
for model in lte local; do
    for x in 1 0; do
        JAX_ENABLE_X64=$x python benchmarks/core_modes.py scene modes "$model" 2 8 1
    done
    python benchmarks/core_modes.py scene modes "$model" 1 32 0
    python benchmarks/core_modes.py scene modes "$model" 3 4 0
    python benchmarks/core_modes.py scene modes "$model" 4 2 0
done
python benchmarks/core_modes.py scene modes local 2 32 1
python benchmarks/core_modes.py scene modes local 6 1 0
python benchmarks/core_modes.py modes
```

## What is held fixed?

Use the central 16³ crop of the 32³ volume, keeping its 0.005 pc cells
and the parent velocity zero point. Material outside the crop is absent.
This limits CPU cost and changes the domain relative to the earlier
study. All comparisons here keep this smaller physical box intact.
Use the actual three-component simulated field. Add two perturbations,
each with amplitude A = 5 μG per unit coefficient, in centered world
coordinates. Evaluate the following curls at cell centers:

* A vector potential along z with value A sin(ky)/k gives
  δBₓ = A cos(ky), k = 2π/(0.080 pc).
* A vector potential along y with value −A cos(kx)/k gives
  δB_z = A sin(kx), k = 2π/(0.040 pc).

Each mode is divergence-free and constant along its own component
axis. This prescribes a sensitivity test without changing gas dynamics.
Both modes have longitudinal and transverse projections along the
(1,2,3) view. Positive receding B follows the LOS. Differentiate at
the **finite simulated field** with both added coefficients zero.

Use the two OH main lines in LTE or eight-level local scalar escape
(0.005 pc fixed length, para/ortho 95:5), 18 K gas, OH/H₂ 10⁻⁷,
70 m/s micro width. The local convergence mask must pass in both
windows throughout the volume. Dust is an independent 352.697 GHz
aligned band at 12 K. Keep the same 11² camera, pitch 10.313″, sky up
+z, 45″ × 32″ beam at 27° and six GL8 receiver bins as in the
[common-beam study](oh_information.md). Zero exterior contrast applies
at the map edges. All pixels, including edge pixels, enter the errors.

Only the number s of midpoint samples per pixel **side** changes
spatial quadrature. No gas interpolation, voxel splitting or spectral
thinning occurs. Independent slab intersections check every chord.
SciPy spatial convolution of independently averaged native nodes
checks the production beam-then-channel calculation by reversing the
order of these two fixed linear operations *after* transport.

## Accuracy criteria

Use the largest absolute difference over pixels and spectral samples
divided by that component's own reference peak. Report the worse of
the two OH windows. Dust V must stay zero. Targets set for this test
are 1% for observed I and V, 5% for Q and U, and 5% for each observed
directional derivative. Also inspect native products separately.
The script reports y (primal), t (0.080 pc) and u (0.040 pc).

For a second, deliberately simple differential test subtract g times
1665 V from 1667 V, with g a single least-squares gain on the reference
map and channels, frozen across samplings. Compute it separately for
y, t and u. Report relative L2 change of this residual. It measures
non-proportionality and has no noise weighting or leakage model.

Maximum errors in percent against s=4, including both excitation models:

| rays/pixel | OH receiver I / Q / U / V | dust beam I / Q / U | worst observed long / short JVP | worst native y / JVP |
|---|---|---|---|---|
| 1 | 1.07 / 3.53 / 6.77 / 4.46 | .71 / 1.76 / 1.70 | 5.11 / 11.4 | 33.6 / 30.0 |
| 4 | .23 / .67 / .72 / 1.34 | .13 / .42 / .25 | 1.41 / 3.90 | 5.86 / 9.12 |
| 9 | .15 / .28 / .45 / .30 | .071 / .27 / .22 | .47 / 2.09 | 3.10 / 3.50 |

The short-mode differential V error reaches 10.1%, 2.01% and 2.32%
respectively. The last step is nonmonotonic. Neither weak differential
signals nor native products inherit a guarantee from the smoothed I map.

## Precision and CPU cost

At s=2 compare both precisions with eight pixels per tile. With x64
disabled the largest relative component discrepancy versus FP64 stays
below 2.3 × 10⁻⁵ over native and observed outputs and both JVPs.
The VJP of all six products uses a seeded, component-scaled cotangent
and agrees with both tangent contractions within 2 × 10⁻⁶ absolute
in FP32. In FP64 the simultaneous two-mode FD (step .0002) agrees
within 1.8 × 10⁻⁶ relative to each derivative peak.

**FP32 FD fails for weak I derivatives.** At step .02 the worst OH
I error reaches 11.7% and dust beam I reaches 586%. The long-mode
dust beam I tangent is only 8.3 × 10⁻⁷ of the intensity peak per unit
coefficient. Subtracting nearly equal FP32 intensities loses the signal.
Q, U and V FD errors are below .25%. Use the independent FP64 slope
and tangent–adjoint check before interpreting a failed low-precision FD.

One process per case, same six native contrast and instrument products.
Time includes the local excitation when selected. Only the two mode
coefficients are differentiated. JVP includes the primal. Entries are
forward / JVP / VJP, seconds except memory. Compilation includes lowering.
First and two subsequent warm calls are synchronized. RSS is the process
high-water mark after all three executables, distinct from XLA estimated
temporary storage. Small timing differences are hardware-sensitive.

| model, precision, pixel batch at s=2 | compile | first | warm median | temp MiB | RSS MiB |
|---|---|---|---|---|---:|
| LTE 64, 8 | 9.34 / 16.85 / 20.26 | 1.06 / 2.65 / 4.24 | 1.09 / 3.08 / 4.50 | 2.96 / 4.76 / 7.01 | 864 |
| LTE 32, 8 | 9.03 / 16.43 / 29.50 | .94 / 2.93 / 3.82 | 1.01 / 2.56 / 4.25 | 1.43 / 2.35 / 3.55 | 830 |
| local 64, 8 | 10.09 / 16.34 / 27.73 | 2.52 / 6.31 / 15.44 | 2.88 / 6.31 / 16.18 | 4.71 / 7.98 / 8.87 | 855 |
| local 64, 32 | 11.83 / 16.49 / 27.83 | 2.84 / 8.80 / 18.62 | 2.54 / 8.13 / 20.53 | 16.77 / 28.43 / 32.66 | 943 |
| local 32, 8 | 15.86 / 17.88 / 27.46 | 2.80 / 8.19 / 15.16 | 3.15 / 7.68 / 15.65 | 2.29 / 3.93 / 4.45 | 834 |

In `forward._render_oblique`, ray_batch_size counts **pixels**.
All s² rays enter the checkpointed tile before averaging. Reverse
mode replays tile work. The channel map also checkpoints blocks,
here six full blocks of eight. At s=2 both pixel batches process
10,906 real segments in 16,896 slots. Reducing 32 pixels to eight
saves 73% of estimated VJP temporary memory and about 9% of process
RSS without deleting a ray. Forward alone was faster at 32. This
tradeoff favors explicit tuning over changing the default.

For s=1/2/3/4 use pixel batches 32/8/4/2 to keep about 32 rays in
flight. FP64 JVP temp stays within 4.7–5.6 MiB LTE and 7.9–9.2
MiB local. Warm JVP times rise from .79 to 11.25 s and 1.80 to
24.78 s respectively (one warm sample off s=2). At s=4 geometry
uses 766,656 bytes and takes about .02 s to prepare. Writing all
FP64 products and tangents takes about .01 s for 1.28 MB. Bounding
the tile controls working memory but leaves nearly area-proportional
transport cost. This test does not isolate a particular replay as
redundant or justify a new transport implementation.

## Which setting to use here?

The extra local s=6 run (36 rays, one pixel per tile) costs 57.38 s
per warm JVP and 10.02 MiB XLA temp. Against that finite reference:

| s | worst OH receiver V | worst observed JVP including dust | short-mode differential V change |
|---|---:|---:|---:|
| 2 | 1.409% | 3.54% | 2.12% |
| 3 | .320% | 2.92% | 2.50% |
| 4 | .138% | .94% | .55% |

For this camera start with `subpixels=3` and `ray_batch_size=4`
under `[observation.oblique]`. This is the least expensive tested
sampling that meets the observed targets against both available
finer comparisons. For the short differential mode prefer 4 and 2
respectively if aiming below 1%. Check the native cube separately:
even at s=3 the local native OH V discrepancy is 1.86% against s=6.
A new field scale, pixel pitch or beam requires a new check. These
are finite comparisons and do not establish continuum convergence.
