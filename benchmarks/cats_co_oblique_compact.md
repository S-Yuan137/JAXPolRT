# M23 · Compact oblique chords for non-LTE CO

English · [简体中文](cats_co_oblique_compact.zh-CN.md) · [Numerical report](results/cats_co_oblique_compact.json) · [Explicit quadrature reference](cats_co_oblique.md) · [Coupled refinement](cats_co_refinement.md)

## Geometry and transport

In an open uniform Cartesian box, translating a chord to another target cell preserves the sequence of relative upstream offsets until the ray exits the grid. Store one sequence per quadrature chord and reconstruct only a target tile inside the JAX transport. For a reflected target at integer coordinate `b_i`, the upstream exit in normalized path units is

$$
t_{\rm exit}=\min_{i:a_i>0}\frac{b_i+e_i}{a_i},
$$

where $e_i$ is the entry fraction of the target chord and $a_i$ is the fractional cell displacement per unit normalized distance. Use this exit for the last live segment, including when the template coalesces a nearly simultaneous edge or corner crossing. The target half chord, quadrature weights and local analytic integral are the same as in the explicit reference. Keep the original direction signs in the geometry in case casting the Doppler projection to a lower precision rounds a small component to zero.

For $R$ chords, $V$ targets, longest path of $L$ segments and a tile of $B$ targets, the explicit indices and lengths take $O(RVL)$ storage. The compact geometry takes $O(RL)$ plus $O(BL)$ for the current reconstruction. These bounds describe geometry. Material, radiation, Krylov vectors and AD have their own storage costs. The expansion uses fixed-size JAX arrays and material derivatives run through continuous transport with fixed geometry. Select the layout in the benchmark with `--compact`. Both layouts use the same statistical equilibrium and intrinsic camera equations.

## Comparisons

The 4³ and 8³ solves use the 0.125 pc CATS aperture and six CO levels. The second-order chord rule uses 16 rotated directions at 4³ and four rotated directions at 8³. Each comparison re-solves statistical equilibrium with the same respective directions, positive weights, 65 excitation samples, 129 camera channels and material. W and dW/ds are the integrated contrast and its tangent at abundance multiplier $s=1$. Check the populations and their tangents independently of the integrated maps. The 8³ case tests the representation at larger size. Angular and spatial convergence of the coupled physics require separate refinements.

The largest peak-relative layout discrepancies across maps, populations and their tangents are 0.0 at 4³ and 0.0 at 8³. The worst relative rate residual across the solves is 3.82e-11. The table records one synchronized forward and JVP call per case on JAX 0.12.1 CPU FP64. Each process uses one pinned core and other workloads can run concurrently. Process peak includes compilation and runtime overhead. Input placement and lowering times are recorded separately in the JSON.

| Grid / directions | Layout | Geometry MB | Prep s | Compile s | Execute s | XLA temp MB | Process peak MB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4³ / 16 | explicit | 3.111 | 0.314 | 20.05 | 39.77 | 1.001 | 720 |
| 4³ / 16 | compact | 0.145 | 0.056 | 12.49 | 31.89 | 0.971 | 722 |
| 8³ / 4 | explicit | 9.639 | 0.432 | 46.86 | 309.54 | 4.771 | 755 |
| 8³ / 4 | compact | 0.054 | 0.025 | 21.39 | 144.58 | 4.654 | 751 |

## Geometry at 16³

192 directions at order six produce 48,384 chords. The compact path arrays take 58.65 MiB. The explicit indices and lengths would take 97.45 GiB at the same discretization, calculated from their dimensions. Host geometry preparation took 15.52 s. The 16³ CATS forward and JVP compiled in 12.65 s on CPU, with 60.38 MiB of arguments and 29.69 MiB of temporary storage reported by XLA. This case was compilation only. The XLA estimate and execution peak are different quantities.

## Reproduce

From the repository root with JAX 0.12.1, the `test` and `prototype` extras and the [pinned catalog](cats_co_oblique.md#reproduce):

```sh
set -e
out=benchmarks/results/local/cats-co-oblique-compact
python -m examples.cats_co_scene --fetch-catalog
python -m benchmarks.cats_co_oblique --model cats --order 2 --output-dir "$out"
python -m benchmarks.cats_co_oblique --model cats --order 2 --compact \
  --reference "$out/cats-2.npz" --output-dir "$out"
python -m benchmarks.cats_co_oblique --model cats --order 2 --size 8 --angles 4 --output-dir "$out"
python -m benchmarks.cats_co_oblique --model cats --order 2 --size 8 --angles 4 --compact \
  --reference "$out/cats-2-8cube-4angles.npz" --output-dir "$out"
python -m benchmarks.cats_co_oblique --geometry-only --order 6 --size 16 --angles 192 --compact --output-dir "$out"
python -m benchmarks.cats_co_oblique --model cats --order 6 --size 16 --angles 192 --compact \
  --compile-only --output-dir "$out"
python -m pytest -q tests/test_cats_co_oblique.py
```

For device runs follow the [CUDA setup](../docs/cuda.md) and use a separate output directory. The complete 16³ solve and CUDA measurements remain open.

## Shared profiles and batched chords

For a fixed photon direction, all its chords use the same projected velocity, projected variance and Gaussian profile in each cell. Let $a_d$ denote the angular weight of direction $d$ and $p_{dk}$ the local volume probability of chord $k$. For each transport output $F$, group the sum as $\sum_d a_d \sum_k p_{dk} F_{dk}$. This shares profile work while preserving the local chord length and the ordered upstream emission and attenuation in every $F_{dk}$. The regrouping changes floating-point summation order. The profile-coverage extrema only need to visit each direction once.

The JAX kernel scans directions, spectral and target tiles, and groups of up to four chords. Checkpointing bounds retained transport intermediates. A mixed rule can pad a direction with copies of a valid chord at zero volume probability. The target integration formula is shared by the general and axial transport kernels.

Each row compares the original compact layout with four-chord tiles. One synchronized forward and JVP call per layout on a pinned CPU core, JAX 0.12.1 FP64. Other tasks ran concurrently. Wall time and memory vary with workload. Both comparisons passed the matched discretization checks for integrated brightness, populations and abundance tangents.

| Grid / physical directions | Execution s | XLA temporary MB | Process peak GB | Maximum peak-relative difference |
| --- | --- | --- | --- | --- |
| 4³ / 16 | 26.69 → 39.39 | 0.971 → 2.203 | 0.712 → 1.034 | 6.36e-15 |
| 8³ / 4 | 131.05 → 205.64 | 4.654 → 5.915 | 0.762 → 1.665 | 4.78e-15 |

The maximum relative discrepancy against the prior explicit 4³ sixth-order result is 1.86e-14. Its grouped solve took 311.38 s and reached a 3.38 GB process peak. The XLA temporary buffer estimate for this solve was 2.27 MB. At 16³, 192 directions and sixth order, compile-only geometry is 61.90 MB and XLA temporary space is about 32.47 MB. Both matched solves took longer and had higher process peaks, so grouping remains an explicit benchmark option. The parallel optical prefix exceeded the screening budget. Single-chord groups and precomputed spectral coefficients also showed no CPU speed benefit in the sampled runs. CUDA remains unmeasured.

A separate scratch ALI extrapolation trial ran sequentially on the same core at 4³. Iterations changed from 38 to 27 and first execution from 33.27 to 27.28 s. The trial covers one scene. Convergence robustness at high optical depth and other configurations remains open.

Fixed-point acceleration reference [Walker & Ni (2011)](https://doi.org/10.1137/10078356X).

[Grouped measurement report](results/cats_co_oblique_grouped.json)

Use the same environment as above. Compare each grouped solve with a separately prepared archive of the same geometry and material:

```sh
set -e
out=benchmarks/results/local/cats-co-oblique-compact
python -m benchmarks.cats_co_oblique --model cats --order 2 --compact --output-dir "$out"
python -m benchmarks.cats_co_oblique --model cats --order 2 --compact --grouped \
  --reference "$out/cats-2-compact.npz" --output-dir "$out"
python -m benchmarks.cats_co_oblique --model cats --order 2 --size 8 --angles 4 --compact --output-dir "$out"
python -m benchmarks.cats_co_oblique --model cats --order 2 --size 8 --angles 4 --compact --grouped \
  --reference "$out/cats-2-8cube-4angles-compact.npz" --output-dir "$out"
python -m benchmarks.cats_co_oblique --model cats --order 6 --size 16 --angles 192 \
  --compact --grouped --compile-only --output-dir "$out"
```

For a paired CUDA run, use the same commands for the compact and grouped layouts with `JAX_PLATFORMS=cuda`, `XLA_PYTHON_CLIENT_PREALLOCATE=false` and a fresh output directory. Use `--repeats 2` on the two solves to record synchronized warm timings. The JSON metadata records device allocator peaks when the backend exposes them.

## Target ordering for compact chords

A target tile computes one propagation step if **any** lane is still inside
the grid. In XYZ order a short path often shares a tile with a long one.
For each ungrouped compact chord, sort the targets by the upstream exit
distance above, then scatter the weighted tile results back to their original
cells. This changes neither the segment order along a ray nor the order of
the angular sum. Ties, including rays entering exactly at the upstream
boundary, can be processed in either target order. The sort uses one key
per cell for the current chord. A single tile or a single lane skips sorting.
Grouped chords keep their shared target order.

For example, on the 8³ CATS grid with four rotated directions, order two
and tiles of 64, there are 112 chords. Count each upstream segment column
with at least one positive length in a tile, before multiplying by the number
of lines. There are 6,296 such columns in XYZ order and 4,460 in exit order.
The reduction is 29.2%. The fixed scan still visits the empty steps but skips
the attenuation calculation. Sorting and scattering have a cost. The benefit
depends on path lengths, tile size and backend.

### Measurements against 2f3fd63

Python 3.12.14, JAX and jaxlib 0.12.1, FP64 CPU on an AMD EPYC 9V74, one
pinned core per process on a shared host. The fixed-population benchmark
uses the same 0.125 pc CATS volume, six CO levels, 65 excitation samples,
2.725 K background, abundance 10⁻⁴ and 10 K Boltzmann fractions throughout.
One call returns target transmission and the incident contribution for
every cell and transition. The JVP varies the abundance multiplier alone.
These calls exclude rate solves, coverage diagnostics and the camera.

Median seconds from six synchronized warm calls per executable, alternating
which implementation went first on identical device inputs. Both revisions
here use ordinary compact chords. The two grids use different chord orders
to limit the cost and do not constitute a spatial refinement sequence.

| Grid / directions / order | Sweep before → after | Sweep + JVP before → after | XLA temp MB with JVP before → after |
| --- | --- | --- | --- |
| 8³ / 4 / 2 | 0.858 → 0.663 | 1.352 → 1.045 | 0.885 → 0.887 |
| 16³ / 4 / 1 | 0.448 → 0.322 | 0.752 → 0.565 | 4.518 → 4.534 |

The coupled runs use the same six levels, 129 camera channels, three views
and four rotated directions at 8³. Each process compiled once and ran the
forward model plus implicit abundance JVP three times. The first execution
excludes compilation. The two warm calls show host variability.

| Order / version | Compile s | First s | Warm s | XLA temp MB | Process peak MB |
| --- | --- | --- | --- | --- | --- |
| 1 / before | 15.02 | 3.98 | 4.52, 3.84 | 4.65 | 738 |
| 1 / after | 16.36 | 4.05 | 3.35, 3.25 | 4.66 | 726 |
| 2 / before | 13.86 | 105.75 | 101.77, 120.88 | 4.65 | 786 |
| 2 / after | 15.41 | 78.50 | 85.85, 78.00 | 4.66 | 786 |

Both revisions took 69 iterations at order one and 66 at order two.
Maximum relative balance error was below 4.65e-11 and profile coverage
was within 5e-16 of unity. Populations, integrated brightness and both
abundance tangents matched exactly at order one. At order two, the
largest peak-relative discrepancy was below 5e-15, normalizing each
line and view separately for maps. Independent camera replay errors
were below 1.4e-15. Fresh 8³ order-one compact solves at multipliers
1±0.001 gave peak-relative brightness and population derivative errors
of 5.76e-7 and 5.53e-7 against centered differences. This check uses the
same solver. The SciPy control below uses independent rate equations.

XLA temporary sizes are compiler estimates. Linux process peaks include
compilation. The CPU backend reported no device allocator peak. CUDA and
a 16³, 192-direction, sixth-order execution remain unmeasured.

### Reproduction

Use the pinned catalog from the commands above. Run each version in a
separate checkout with its own output directory. For the baseline sweep,
copy only `benchmarks/cats_co_oblique_sweep.py` to the 2f3fd63 checkout.
Use the same CPU affinity for both versions. The standalone CLI reports
lowering, compilation, first call and each warm call separately. Add
`--compare` for an all-cell grouped comparison in the same process. Use
fresh processes for separate memory measurements.

```sh
export JAX_PLATFORMS=cpu
python -m benchmarks.cats_co_oblique_sweep --size 8 --angles 4 --order 2 --repeats 6
python -m benchmarks.cats_co_oblique_sweep --size 8 --angles 4 --order 2 --jvp --repeats 6
python -m benchmarks.cats_co_oblique_sweep --size 16 --angles 4 --order 1 --jvp --repeats 6
out=benchmarks/results/local/compact-order
for order in 1 2
do
  python -m benchmarks.cats_co_oblique --model cats --size 8 --angles 4 \
    --order "$order" --compact --repeats 2 --output-dir "$out"
done
# On the new revision, use the same geometry flags as the archived run.
python -m benchmarks.cats_co_oblique --model cats --size 8 --angles 4 \
  --order 1 --compact --verify --output-dir "$out"
python -m pytest -q tests/test_cats_co_oblique.py tests/test_cats_co_oblique_sweep.py
```

### Independent boundary and derivative control

The tutorial CLI uses its own centre rays. This separate control compares
the same gas aperture with and without one transparent cell on every face.
It checks native IQUV and the gas-only abundance JVP at the same pixels
and requires the outer rim to reproduce the incident bath. Only I is
nonzero. The independent M23 SciPy solver and camera recompute the 4³
three-level case at twice the nominal abundance. Peak optical depths span
36.03–89.33. The maximum absolute change in either cube under padding was
8.02e-32 or less in SI units. For relative steps 0.002 and 0.001, peak-relative
integrated brightness JVP errors were 2.12e-6 and 5.30e-7. Population JVP
errors were 1.86e-6 and 4.66e-7. These are fixed-grid checks.

```sh
python -m examples.cats_co_scene --fetch-catalog
jaxpolrt forward --config examples/cats_co.toml \
  --set lines.co.levels=3 --set lines.co.abundance_per_h2=2e-4 \
  --set lines.co.nonlocal_excitation.polar_order=4 \
  --set lines.co.nonlocal_excitation.azimuth_count=4 \
  --set lines.co.nonlocal_excitation.channels=65 \
  --set lines.co.nonlocal_excitation.tolerance=1e-10 \
  --set 'run.output="../build/cats_co/double.npz"'
python -m benchmarks.cats_co_collar --products build/cats_co/double.npz
python -m pytest -q tests/test_cats_co_collar.py
```

## Shared target order and bounded grouped batches

[Measurements and input hashes](results/cats_co_grouped_order.json)

For each direction take the componentwise maximum of its chord entries
in reflected coordinates. Substituting this vector into the exit formula
bounds each chord's upstream distance from above. Sort once by this bound.
Each chord still uses its own entry, path and probability. The inverse
scatter restores XYZ order before the next direction.

The grouped kernel previously gave every chord a full target batch.
Now each target–chord pair counts against `ray_batch_size`. With 64 rays
and four chords this gives 16 targets. On 8³ with 16 directions at order
two, count every lane of a segment tile if any lane is active. For
1,082,884 physical upstream segments this gives 2,101,248 lanes in XYZ
order, 1,381,888 with sorting alone and 1,241,408 with both changes.

The six-level coupled CATS runs below used 448 chords per cell, three
cameras and the implicit abundance JVP. Times are seconds on one pinned
EPYC 9V74 core, JAX 0.12.1 CPU FP64. Each row used a separate process.
Host load varied and the final row ran after a workspace restart.

| Grouped 8³ / 16 / 2 | Compile | First | Synchronized warm calls | XLA temp MB | Peak RSS MB |
| --- | --- | --- | --- | --- | --- |
| bb50aeb | 16.03 | 613.21 | 650.07, 565.81 | 5.94 | 4295 |
| Shared order | 17.92 | 430.29 | 421.23, 391.52 | 5.95 | 4160 |
| Shared order and ray limit | 17.41 | 336.96 | 329.45, 310.95 | 4.72 | 740 |

All three runs took 61 iterations with relative balance below 4.04e-11
and profile coverage within 4e-15 of unity. The final populations, W and
both tangents matched the baseline and ordinary compact solve within
6.6e-15 of their respective peaks. Fresh ordinary compact solves at 1±0.001
gave relative JVP errors of 5.10e-7 for W and 5.22e-7 for populations.

At fixed populations, mean warm time including JVP went from 88.77 to
56.41 s at 8³ / 192 / 2, 14.26 to 10.86 s at 8³ / 4 / 6 and 23.05 to
15.97 s at 16³ / 4 / 2. Each pair alternated execution order over two
synchronized repeats. Grouping still did not consistently beat ordinary
compact transport. CUDA and device allocator peaks remain unmeasured.

The accuracy limits still fail. On aligned 4×4 maps, the worst relative
change in abundance response was 6.64% for 4→16 directions, 8.73% for
order 1→2 and 23.79% for 4³→8³. Each ordinary compact comparison changed
one setting ending at 8³ / 16 / 2. None met the 3% response target.

Use separate output directories for each revision. Run the ordinary
solve first for the independent layout comparison. The last command
checks the ordinary tangent with four fresh solves.

```sh
python -m examples.cats_co_scene --fetch-catalog
python -m benchmarks.cats_co_oblique_sweep --grouped --size 8 --angles 192 --order 2 --jvp --repeats 2
out=benchmarks/results/local/grouped-order
run_co() {
  python -m benchmarks.cats_co_oblique --model cats --compact --size 8 \
    --angles 16 --order 2 --output-dir "$out" "$@"
}
run_co
run_co --grouped --repeats 2 --reference "$out/cats-2-8cube-16angles-compact.npz"
run_co --verify
```
