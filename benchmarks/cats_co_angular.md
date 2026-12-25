# M23 · Interaction between angular and spatial resolution

English · [简体中文](cats_co_angular.zh-CN.md) · [Measurements](results/cats_co_angular.json) · [Spatial error analysis](cats_co_spatial.md) · [Ordered transfer](cats_co_groups.md)

## Matched conditions

The original M23 spatial sequence failed at 16 directions. Its 48-direction check covered one step from 4³ to 8³. We add the same comparison at 96 and 192 directions. Keep the aperture at 0.125 pc, the gas at 10 K, the boundary bath at 2.725 K, CO/H₂ abundance at $10^{-4}$, microturbulent speed dispersion at 85 m/s, six CO levels, 65 excitation samples and 129 camera channels. Compare CO(1–0) and CO(2–1) toward −x, −y and −z. All runs use centre-crossing chords. Average outgoing intensity by area onto the same 4×4 pixels. Re-solve statistical equilibrium and its abundance JVP for each rule. [Data provenance](../examples/data/README.md#cats-cho-eno-crop)

| State | Transfer cells | Material |
| --- | --- | --- |
| Coarse | 4³ | 4³ |
| Subdivision | 8³ | Copy each 4³ parent into eight children |
| Refined gas | 8³ | Coarsen the native field to 8³ |

The [original M23 criteria](results/cats_co_report.json) require two successive steps with mean below 1%, bright-pixel P95 below 3% and the largest abundance-response change below 3%, for every map. The first solution of each step supplies the denominators. Use the 16-direction coarse map at a threshold of 1% of its absolute peak to fix the bright mask for each model, view and line. Tables show the worst map for each metric. The two 8³ cases share their chord samples so their difference measures changing the gas at the same transfer resolution.

## Independent monochromatic absorber

In a uniform unit cube let $D$ be the distance upstream from a uniformly distributed point. For a unit direction $\boldsymbol d$,

$$
\Pr(D>t)=\prod_{i=1}^3(1-|d_i|t),\qquad 0\le t\le 1/\max_i |d_i|.
$$

The survival probability is zero beyond this support. Integrating $e^{-\tau D}$ and $-\tau D e^{-\tau D}$ against the negative derivative of the survival probability gives each direction's exact spatial means of transmission and its opacity-scale tangent. For the continuous sphere use the cube's 48 symmetry regions. In $x\ge y\ge z\ge0$ normalize $(1,u,uv)$ to get the direction, with angular Jacobian $u/(1+u^2+u^2v^2)^{3/2}$. The 24- and 48-point Gauss rules agree within $10^{-12}$ relative. [Independent computation](cats_co_angular_control.py)

First average the exact spatial results over each angular rule to isolate its angular error. Then repeat with central chords on each grid to isolate the spatial error at the same angles. Rotate each entire rule by 0.37 radians about x and 0.61 radians about y. The continuous sphere mean stays invariant. Variation between orientations measures the directional dependence of the discrete rule. This control prescribes opacity and has no excitation feedback.

The thick limit provides an independent sphere check. The near-boundary distance density is quadratic. Extend its exponential integral to infinity and take the sphere averages of its three coefficients. This gives $T(\tau)\simeq rac{3}{2	au}-rac{4}{pi	au^2}+rac{3}{2pi	au^3}$ up to an exponentially small tail. The leading term uses the exact angular mean $3/2$ of the sum of the absolute direction components. At $\tau=40$ the expansion and its tangent agree with the sphere quadrature to $2\times10^{-14}$ relative.

At side optical depth 40 the entries are transmission / tangent errors (%). Angular columns use the continuous sphere as denominator. The last column uses the matched unrotated rule's exact spatial mean.

| Directions | Original angular error | Rotated angular error | 8³ central-chord spatial error |
| --- | --- | --- | --- |
| 16 | 11.924 / 11.265 | 4.273 / 4.068 | 26.386 / 18.307 |
| 48 | 2.556 / 2.433 | 0.349 / 0.330 | 23.372 / 13.932 |
| 96 | 1.042 / 0.993 | 0.184 / 0.176 | 33.982 / 19.109 |
| 192 | 0.636 / 0.607 | 0.018 / 0.016 | 29.551 / 19.713 |

A finer angular rule reduces angular error while leaving about 20% tangent error from central chords at this optical depth. Resolving the angular integral still leaves the within-cell spatial quadrature to check.

## Coupled CO comparison

Each angular step gives mean / P95 / abundance tangent (%) across all six maps. The spectral column reports the peak-normalized per-channel brightness / tangent change (%) on the final step using the independent camera replay. The original gate still applies to the integrated maps.

| Cloud | State | 48→96 | 96→192 | 192→384 | Final channels | Angular gate |
| --- | --- | --- | --- | --- | --- | --- |
| CATS | coarse | 2.399 / 3.627 / 2.113 | 1.312 / 1.984 / 1.644 | — | 1.629 / 2.163 | fail |
| CATS | split | 1.891 / 2.309 / 3.747 | 0.845 / 1.033 / 2.274 | — | 0.947 / 1.812 | fail |
| CATS | native | 1.949 / 2.406 / 3.332 | 0.942 / 1.090 / 2.039 | 0.263 / 0.352 / 0.575 | 0.341 / 0.578 | pass |
| Smooth | coarse | 1.721 / 2.419 / 2.401 | 1.060 / 1.404 / 1.780 | — | 1.007 / 1.480 | fail |
| Smooth | split | 1.600 / 1.918 / 4.033 | 0.828 / 0.966 / 2.410 | — | 0.909 / 1.772 | fail |
| Smooth | native | 1.599 / 1.865 / 3.982 | 0.801 / 0.926 / 2.401 | 0.223 / 0.250 / 0.698 | 0.280 / 0.547 | pass |

Each gate uses the last two steps available for that state. An earlier coarse-grid report includes a 192→384→768 sequence at a different excitation frequency count. [Original angular sequence](results/cats_co_report.json)

All 26 discrete solutions met the rate residual and line-coverage checks. Twelve use existing spatial-study archives and fourteen were recomputed here. The largest relative balance residual was 4.53e-11. The independent camera replay differed by at most 2.18e-15 of the integrated intensity or tangent peak. It uses the saved population fractions and their tangents.

For each pair of angular rules, subtract the signed spatial increments at the same pixel,
$\big(W_{\mathrm{after}}-W_{\mathrm{before}}\big)_{\rm high}-\big(W_{\mathrm{after}}-W_{\mathrm{before}}\big)_{\rm low}$,
and repeat for the abundance tangent. Normalize by the corresponding 16-direction coarse peak. This locates the angular influence on the spatial inference and separates the effects of changing the transfer grid and the gas. The JSON includes an independent NumPy camera replay and the signed spatial error budget at the highest angular order.

The second column gives mean / P95 / abundance tangent (%). The last three columns give changes in the tangent increments as the angular rule goes from 16 to 192 directions. Maxima may occur at different pixels.

| Cloud | 192 directions, 4³→8³ | Subdivision interaction | Gas interaction | Combined interaction |
| --- | --- | --- | --- | --- |
| CATS | 10.706 / 18.036 / 23.915 | 2.09% | 1.16% | 1.46% |
| Smooth | 5.962 / 8.331 / 7.915 | 2.01% | 0.31% | 2.01% |

At the worst CATS pixel with 192 directions (−z CO(1–0)), the subdivision, direct gas and excitation-feedback terms contribute −4.90, −20.43 and +1.41 percentage points, normalized to the coarse response peak. The smooth-cloud values at its worst pixel (−y CO(2–1)) are −6.12, +0.15 and −1.95 points. The dominant terms agree with the lower-angle diagnosis for both clouds.

At 192 directions the spatial comparison covers one step from 4³ to 8³. The original failed 16³ spatial criterion remains in the record. A separate 384-direction run checks angular refinement on each native 8³ cloud. CUDA measurements, high angular order at 16³ and within-cell volume quadrature for general oblique directions remain open.

## Reproduce

Use JAX 0.12.1 in FP64 with the test and prototype extras from the repository root. Compatible 16- and 48-direction arrays from the [spatial study](cats_co_spatial.md) can be reused. Each `--collect` invocation solves independently. Without that option the entry point validates archives, replays the camera and writes the report. For CUDA follow the [device configuration](../docs/cuda.md), set `JAX_PLATFORMS=cuda` and keep each device's arrays in its own directory.

```sh
set -e
python -m examples.cats_co_scene --fetch-catalog
out=benchmarks/results/local/cats-co-angular
for model in cats smooth; do
  for rule in 4x4 6x8 8x12 12x16; do
    python -m benchmarks.cats_co_angular --output-dir "$out" --collect "$model" "$rule"
  done
  python -m benchmarks.cats_co_angular --output-dir "$out" --collect "$model" 16x24
done
python -m benchmarks.cats_co_angular --output-dir "$out"
python -m pytest -q tests/test_cats_co_angular_control.py
```
