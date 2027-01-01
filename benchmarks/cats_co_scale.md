# M23 · How large should a CO test be?

English · [简体中文](cats_co_scale.zh-CN.md) · [Recorded results](results/cats_co_scale.json) · [Depth and material controls](cats_co_depth.md)

**Choose the grid by the claim.** A small case with an exact solution can expose a wrong sign, a missing Jacobian or a masked derivative. A converged rate residual alone says little about spatial resolution. At fixed 16³ transport resolution, changing CATS gas from 8³ to 16³ shifted one abundance-response map by 7.37% of the earlier peak. The smooth analogue changed by only 0.78%. Even two 16³ transfer grids on the same gas can disagree by more than 10%.

| Question | Suggested test | What to check |
| --- | --- | --- |
| Did a change break transfer or differentiation? | 4³–8³ in CI | Independent formal solution, equilibrium, residuals, JVP and adjoint. Include vacuum, thick cells and nonuniform velocities. |
| Are the sky maps resolved? | Fixed box and aperture, at least three material or transfer grids, e.g. 16³, 32³, 64³ | Vary one factor at a time. Repeat at a different cut placement. Check directions, frequencies and number of levels separately. Keep the [M23 two-step criteria](cats_co_depth.md) for each map. |
| How much hardware is required? | First compile and measure one radiation update at 16³ and 32³. Move to 64³ if the budget allows. | Same rays, channels, precision and solver settings. Record first execution, warmed timing where feasible, iteration counts, host RSS and accelerator allocator peaks. |
| Can a large camera run? | 32³–128³ with fixed LTE populations | Peak errors and scaling against independent spatial quadrature. This excludes the iterative excitation cost. |

The [CATS input](../examples/data/README.md#cats-cho-eno-crop) contains 16³ native cells from a 256³ simulation. Larger `--model cats` runs copy each gas cell and solve on a finer transfer grid. This adds no smaller-scale turbulence. For a real 16³→32³→64³ **material** experiment start with at least 64³ native cells in one fixed box, compute conservative block moments and keep the same physical pixel areas. A larger crop at the same native spacing changes the aperture. Use it as a new benchmark with its own physical length, velocity coverage and baseline. No spatial convergence or cloud-to-cloud generality follows from a single crop.

## What ran

JAX 0.12.1 CPU FP64, one logical CPU per process. Each process used one size. The JSON groups the individual reports by file stem. Decimal MB, peak Linux process RSS including compilation and input staging through the measured call, and XLA temporary estimates are separate. Timings exclude input staging, lowering, compilation and the independent reference. No CUDA runs in this set.

**LTE camera.** The [smooth cloud](../examples/cats_co_scene.py) has analytic density-weighted cell moments on the same 0.125 pc box at every resolution. The [tiled camera](cats_co_tiled_camera.py) computes both CO lines, three views and 129 channels. We differentiate at CO/H₂ $=10^{-4}s$, $s=1$. Compare $W$ and $dW/ds$ on 4×4 output pixels with [continuous spatial quadrature](cats_co_camera.py) at the same frequencies. The 24- and 48-point Gauss–Legendre calculations agree to within $10^{-10}$ of each map peak. Each error column gives the worst peak-normalized absolute error across the six maps, in percent. Warm time is the median of three synchronized repetitions.

| N | W error % | JVP error % | Compile s | Warm s | Temp MB | RSS MB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 0.0168891 | 0.0599571 | 1.23 | 0.007819 | 0.64 | 307 |
| 16 | 0.00417406 | 0.0162568 | 1.65 | 0.06083 | 1.50 | 311 |
| 32 | 0.00104058 | 0.00414258 | 1.54 | 0.4963 | 6.36 | 325 |
| 64 | 0.000259962 | 0.00104053 | 1.29 | 4.746 | 42.34 | 369 |
| 128 | 6.49791e-05 | 0.000260438 | 2.61 | 76.21 | 337.12 | 782 |

**One non-local radiation update.** With 10 K LTE populations, a 2.725 K boundary, six CO levels and 65 excitation samples, evaluate the mean photon occupation and its abundance JVP in every cell. For a ray with baseline upstream depth $u$, full local depth $t$ and constant source occupation $S$, the exact chord average is

$$
\bar n(s)=S+(n_{\rm bg}-S)e^{-s u} E(st),\qquad E(x)=\frac{1-e^{-x}}{x},\quad E(0)=1.
$$

At $s=1$, the derivative is $(n_{\rm bg}-S)e^{-u}[e^{-t}-(1+u)E(t)]$. The [NumPy check](cats_co_sweep.py) sums upstream depths on the same discrete rays, then applies the formula at 27 sites with each index in $\{0,N/2,N-1\}$. It checks all five lines and rejects peak-normalized differences at or above $10^{-10}$. Occupation bounds and monotonicity are checked everywhere. This isolates transfer on those rays. It does not independently validate the ray geometry or solve for population feedback.

| N | Occupation error | JVP error | Compile s | First s | Temp MB | RSS MB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 2.68e-15 | 2.46e-15 | 3.53 | 19.48 | 4.51 | 345 |
| 32 | 2.69e-15 | 2.47e-15 | 3.52 | 301.2 | 33.09 | 453 |

**Coupled non-LTE solve.** The [depth study](cats_co_depth.md) executed the full solve and abundance JVP through 16³. Here `compile` lowers and compiles that workload with 32-ray camera tiles and restart 16. Only `coupled` executes the iterations. The 8³ run checks that command. The 32³ and 64³ coupled results below are **compile only**. Grid size includes translated paths. Upstream segment counts exclude target chords, empty padding and repeated evaluations by the solver.

| N | Upstream segments per update | Grid MB | Temp MB | Compile s | Compile process RSS MB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 2,461,312 | 5.12 | 27.63 | 11.61 | 719 |
| 32 | 40,454,400 | 40.11 | 217.85 | 20.05 | 769 |
| 64 | 655,910,400 | 320.88 | 1751.84 | 18.85 | 1388 |

## Planning a GPU run

The [M23 path layout](cats_co_p0_grid.py) stores one plane per direction and chord. With 16 directions, four chords and $L$ padded segments, the two path arrays occupy $64N^2 L(4+8)$ bytes. Each cell still needs its own propagation. For $L$ proportional to $N$, stored geometry grows as $N^3$ and the work per update as $N^4$. A bank of 16 FP64 GMRES vectors for six levels alone uses $16\times6\times8N^3$ bytes, already part of the coupled temporary estimate. Do not count it twice. Other angular rules, level counts, Stokes scattering and coupled adjoints require their own measurements.

Going from 16³ to 32³ took 15.5 times as long for one fixed-population update with its JVP on this CPU. Scaling by the next upstream segment ratio (16.2×) gives roughly 1.4 hours for one 64³ update at unchanged throughput. This is a planning estimate. A coupled solve also evaluates rate residuals and Krylov products with a different cost per call. The uniform 16³ smooth run needed 103 nonlinear iterations. The number of calls at 32³ and 64³ is unknown. The separate native CATS 16³ sweep took 9.0 s and had peak-normalized errors below 2.99e-15 for both occupation and tangent.

For an initial 32³ coupled trial, budget 8 GB of GPU memory and 16–32 GB of host RAM. For 64³ plan for a 16–24 GB GPU and 32–64 GB of host RAM. A 24 GB RTX 4090 is a reasonable first device. These are working budgets with headroom, not measured minima. At 128³, extrapolating only grid plus XLA temporary storage from 64³ gives about 16.6 GB before other inputs, outputs, the runtime and allocator overhead. For that full test consider a 48 GB card with high FP64 throughput and 64–128 GB host RAM after rechecking the compiler and actual peaks on the target backend. Running the 128³ LTE camera alone is much cheaper. Avoid using camera timings or CPU XLA estimates as GPU performance guarantees.

## Reproduce

From the repository root with test and prototype extras, run each mode in a fresh process. For CUDA set `JAX_PLATFORMS=cuda`, `JAX_ENABLE_X64=1`, `JAX_DEFAULT_MATMUL_PRECISION=highest` and `XLA_PYTHON_CLIENT_PREALLOCATE=false` before running. Use an empty directory per revision and device. When available the report includes cumulative allocator peaks after compilation and execution. An unchanged high-water mark cannot isolate runtime memory. See [CUDA checks](../docs/cuda.md).

```sh
set -e
python -m examples.cats_co_scene --fetch-catalog
out=benchmarks/results/local/cats-co-scale
for n in 8 16 32 64 128; do
  python -m benchmarks.cats_co_scale --mode lte --size "$n" --output-dir "$out"
done
for n in 16 32 64; do
  python -m benchmarks.cats_co_scale --mode compile --size "$n" --output-dir "$out"
done
for n in 16 32; do
  python -m benchmarks.cats_co_scale --mode sweep --size "$n" --output-dir "$out"
done
python -m benchmarks.cats_co_scale --model cats --mode sweep --size 16 --output-dir "$out"
python -m benchmarks.cats_co_scale --mode coupled --size 8 --output-dir "$out"
```

Run `--mode coupled --size 32` only after reviewing sweep cost and device memory. For fixed CATS gas use `--model cats` with `compile`, `sweep` or `coupled` at 16 or above. LTE and coupled runs save `w` and `dw` arrays beside the JSON. Keep the raw reports, device type, backend, commit and command for comparisons. A successful compile provides no convergence evidence.
