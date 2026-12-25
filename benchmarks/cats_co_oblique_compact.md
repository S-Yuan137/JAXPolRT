# M23 · Compact oblique chords for non-LTE CO

English · [简体中文](cats_co_oblique_compact.zh-CN.md) · [Numerical report](results/cats_co_oblique_compact.json) · [Explicit quadrature reference](cats_co_oblique.md)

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
