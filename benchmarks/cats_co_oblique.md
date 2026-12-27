# M23 · Volume-weighted chords for general oblique directions

English · [简体中文](cats_co_oblique.zh-CN.md) · [Numerical report](results/cats_co_oblique.json) · [Angular and spatial controls](cats_co_angular.md)

## Geometry on a fixed uniform grid

Reflect axes with a negative direction component so local coordinates increase along photon travel. Let $w_i$ be the cell widths and $a_i=|d_i|/w_i$ for a unit photon direction $\boldsymbol d$. A chord represents its projected entrance area times its length, divided by the cell volume.

For entry at face $i$ and exit at an adjacent face $j$, use the chord length $\ell$ as one coordinate. The entrance point has $x_i=0$, $x_j=1-a_j\ell$ and free coordinate $x_k=r(1-a_k\ell)$. Its domain is $0\le\ell\le1/\max_i a_i$, $0\le r\le1$. The volume probability element is

$$
a_i a_j\,\ell(1-a_k\ell)\,d\ell\,dr.
$$

For chords leaving through the opposite face, their length is $1/a_i$. The entrance rectangle has side lengths $1-a_j/a_i$ and $1-a_k/a_i$. Both sides must be positive for this chart to carry weight. Apply positive Gauss–Legendre quadrature to each chart. Order two integrates the total geometric weights exactly. Check transport and population responses separately. A strictly inactive coordinate can use its midpoint because the ray stays in one plane along that axis.

Trace each chord upstream from its target cell. Store half of the local chord in the first path entry so the existing transport can integrate the full target chord analytically. Multiply each chord's weight by its direction's angular weight. Prepare geometry on the host and keep it fixed when differentiating with respect to abundance or material. Order one denotes the centre-crossing baseline. [Geometry](../jaxpolrt/chord_quadrature.py) · [Transport and derivative tests](../tests/test_cats_co_oblique.py)

## Independent absorber check

Use 4³ and 8³ unit cubes and a 4×5×6 box with side lengths (0.8, 1, 1.3). Check axial, two-component, fully oblique, diagonal and nearly coplanar directions. Calculate transmission and its abundance tangent for opacity per unit length 1, 10 and 40. The exact reference integrates over the upstream distance with survival probability $\prod_i(1-|d_i|t/L_i)$ within its support, where $L_i$ are the box side lengths. An independent Cartesian tracer checks the ordered cell sequences and lengths using the grid traversal of [Amanatides & Woo (1987)](https://doi.org/10.2312/egtp.19871000). JAX checks exercise partial ray and spectral tiles.

At opacity 40 each entry gives transmission / tangent error (%) relative to the exact mean at the same direction or rule. The rotated 16-direction rule itself differs from the continuous sphere by 4.273% / 4.068%. Some lower spatial orders give closer sphere means because angular and spatial errors cancel.

| Order | 4³ worst direction | 8³ worst direction | 4³ matched 16-direction mean |
| --- | --- | --- | --- |
| 1 | 48.092 / 44.065 | 42.630 / 27.473 | 36.600 / 31.235 |
| 2 | 7.027 / 12.630 | 8.503 / 7.015 | 1.428 / 0.292 |
| 3 | 3.767 / 1.766 | 1.631 / 1.576 | 0.160 / 1.490 |
| 4 | 1.089 / 1.096 | 0.156 / 0.438 | 0.443 / 0.698 |
| 6 | 0.027 / 0.116 | 0.001 / 0.002 | 0.211 / 0.095 |

## Fixed-aperture non-LTE CO

Use the same set of 16 directions for all chord orders. Rotate the rule by 0.37 radians about x and then by 0.61 about y. The CATS and smooth clouds each use 4³ material and transfer cells over a 0.125 pc aperture. Re-solve the six-level equilibrium and its abundance JVP with 10 K gas, CO/H₂ abundance $10^{-4}$, microturbulent dispersion of 85 m/s, a 2.725 K background, 65 excitation samples, 129 camera channels and three fixed views. Holding angles fixed isolates within-cell integration in this run. Audit rate residual, line coverage and the normalization of populations and their tangents. Replay the camera independently in NumPy using the saved populations and tangents.

Each metric is the worst of six maps, relative to the earlier result. The bright mask uses the order-one maps at 1% of peak. Channel changes use peaks over the sky and all channels. The original integrated criteria of 1% / 3% / 3% still require two successive steps.

| Cloud | Order step | Integrated mean / P95 / tangent (%) | Spectral contrast / tangent (%) |
| --- | --- | --- | --- |
| CATS | 1→2 | 9.655 / 11.928 / 10.163 | 10.444 / 9.480 |
| CATS | 2→3 | 0.288 / 0.491 / 0.645 | 0.508 / 0.742 |
| CATS | 3→4 | 0.089 / 0.173 / 0.421 | 0.196 / 0.397 |
| CATS | 4→6 | 0.092 / 0.136 / 0.200 | 0.145 / 0.216 |
| Smooth | 1→2 | 7.324 / 10.896 / 11.908 | 8.037 / 9.057 |
| Smooth | 2→3 | 0.219 / 0.368 / 0.713 | 0.268 / 0.580 |
| Smooth | 3→4 | 0.051 / 0.071 / 0.398 | 0.097 / 0.299 |
| Smooth | 4→6 | 0.050 / 0.070 / 0.252 | 0.061 / 0.199 |

Both clouds meet the integrated criteria on the last two steps. The evidence covers the fixed 4³ grid and the specified angular rule. The largest relative rate residual is 2.400e-11. The camera-replay error stays below 1.728e-15 of the peak. For order two in CATS, re-solve after abundance perturbations of ±0.002 and ±0.001. The smaller step gives peak-normalized discrepancies of 5.010e-07 and 4.834e-07 in the integrated maps and populations.

## Computational cost

With Gauss order $q$, each wholly oblique direction requires at most $7q^2$ chords. The current explicit representation stores up to $O(N)$ segments per ray and $N^3$ cells, hence $O(Aq^2N^4)$ geometry for $A$ directions. Execution timings exclude geometry preparation and upload. The table reports one synchronized forward and tangent call on JAX 0.12.1 CPU FP64. Each solve was pinned to one CPU core while other cases could run on separate cores. The JSON records geometry preparation, lowering, compilation, XLA temporary estimates and process high-water marks separately. CUDA timing and peak device memory are unmeasured.

| Cloud | Order | Chords per target, all angles | Geometry MB | XLA temp MB | Execution s |
| --- | --- | --- | --- | --- | --- |
| CATS | 1 | 16 | 0.112 | 0.998 | 2.48 |
| CATS | 2 | 448 | 3.111 | 1.001 | 76.78 |
| CATS | 3 | 1008 | 7.000 | 1.415 | 134.90 |
| CATS | 4 | 1792 | 12.444 | 2.432 | 245.32 |
| CATS | 6 | 4032 | 27.999 | 5.321 | 570.33 |
| Smooth | 1 | 16 | 0.112 | 0.998 | 2.44 |
| Smooth | 2 | 448 | 3.111 | 1.001 | 58.09 |
| Smooth | 3 | 1008 | 7.000 | 1.415 | 142.53 |
| Smooth | 4 | 1792 | 12.444 | 2.432 | 287.14 |
| Smooth | 6 | 4032 | 27.999 | 5.321 | 371.98 |

For example, padding 192 general directions at sixth order to 46 segments per target on a 16³ grid allows up to 102 GiB of index and length arrays alone. This bound uses one int32 index and one FP64 length per segment. The solve also needs working memory.

The explicit arrays provide a reference for general oblique spatial quadrature. A follow-up reuses a shared upstream offset template per chord and expands it in device batches. See the [compact geometry measurements](cats_co_oblique_compact.md).

## Reproduce

Use JAX 0.12.1 with the `test` and `prototype` extras from the repository root. `--absorber-only` runs just the geometry and analytic control. Each CO order can be collected in its own process. For CUDA see the [device instructions](../docs/cuda.md), set `JAX_PLATFORMS=cuda` and `XLA_PYTHON_CLIENT_PREALLOCATE=false`, and choose a separate output directory. The geometry is prepared on the host.

```sh
set -e
python -m examples.cats_co_scene --fetch-catalog
out=benchmarks/results/local/cats-co-oblique
for model in cats smooth; do
  for order in 1 2 3 4 6; do
    python -m benchmarks.cats_co_oblique --output-dir "$out" --model "$model" --order "$order"
  done
done
python -m benchmarks.cats_co_oblique --output-dir "$out" --model cats --order 2 --verify
python -m benchmarks.cats_co_oblique --output-dir "$out"
python -m pytest -q tests/test_cats_co_oblique.py
```

## Forward workflow check

Use the [CATS inputs](../docs/tutorials/cats-co.md) with `python -m examples.cats_co_scene --size 4 --full-covariance`. In `examples/cats_co.toml`, under `lines.co.nonlocal_excitation`, set `channels = 65`, `ray_batch_size = 64`, `krylov_restart = 16`, `chord_order = 2` and `chord_layout = "grouped"`. Replace the two generated angular settings with the output below. Keep the other settings, including six levels and all three 129-channel views. Run `jaxpolrt forward --config examples/cats_co.toml` with a distinct output for each layout.

```python
import numpy as np
from benchmarks.cats_co_oblique import rule

d, w = rule(4)
print("directions =", d.tolist())
print("weights_sr =", (4 * np.pi * w).tolist())
```

The 4³ case took 39 updates with maximum relative balance error below 2.4e-11. Both coverage extrema were within 1e-14 of one. For the same rule, grouped versus flat compact and explicit paths agreed within 3e-15 in population fractions, native IQUV (scalar CO has zero QUV), integrated contrast maps and their abundance JVPs. Errors use maximum absolute difference divided by the maximum absolute reference per array. The explicit control shares the face quadrature and materializes all cell paths. The [OH regression](../tests/test_nonlte_zeeman.py) exercises nonzero QUV and differentiates an off-diagonal covariance through the oblique rates.

Scale the abundance by s about one. The grouped derivative of mean −z CO(1–0) velocity-integrated contrast in SI units was 4.968329e-15 in forward and reverse mode (relative difference 9.4e-11). Fresh centered solves at steps 0.002 and 0.001 gave native cube JVP errors of 1.77e-6 and 4.42e-7. With **diagonal** fields and `rule(16)`, the grouped workflow matched the existing `python -m benchmarks.cats_co_oblique --model cats --size 4 --angles 16 --order 2 --compact` fractions, integrated maps and both JVPs within 6e-15. These checks test implementation parity at fixed sampling. They do not establish spatial or angular convergence.

JAX 0.12.1 FP64, one CPU core per process. [Timing helper](cats_co_memory.py) on JIT render returning all three cubes, integrated maps, populations and solver diagnostics with prepared geometry and scalar abundance scale. Seconds exclude host preparation and file I/O. Warm calls are synchronized. Template bytes exclude angular arrays. Temporary bytes are compiler estimates for the primal. CPU allocator peaks were unavailable. Process RSS includes compilation and derivative checks and is therefore not comparable across different check sets.

| Four directions | Path bytes | Lower / compile | First | Warm | JVP warm | Temp bytes |
| --- | ---: | --- | ---: | --- | --- | ---: |
| Streamed centre | 0 | 1.35 / 6.70 | 0.078 | 0.071 / 0.082 | — | 1094192 |
| Explicit order 2 | 602112 | 0.81 / 5.34 | 2.34 | 2.32 / 2.30 | 6.64 / 6.38 | 1091920 |
| Compact order 2 | 26320 | 0.99 / 6.61 | 1.89 | 2.01 / 1.99 | 5.47 / 5.34 | 1089608 |
| Grouped order 2 | 27216 | 1.24 / 6.43 | 1.28 | 1.22 / 1.17 | 3.80 / 3.92 | 1138160 |

The four-direction grouped process peaked at 880736 KiB including reverse mode (7.22 / 7.21 s warm) and finite differences. The 16-direction diagonal case took 5.85 / 5.48 s warm and 16.15 / 17.05 s for its JVP. Higher-order quadrature can multiply the cost even when grouping helps. The central rule remains the default.
