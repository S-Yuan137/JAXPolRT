# M23 · Ordered transfer in depth groups and velocity quadrature

English · [简体中文](cats_co_groups.zh-CN.md) · [Measurements](results/cats_co_groups.json) · [Velocity reference study](cats_co_velocity.md)

## Exact ordered depth groups

For a given channel, a scalar cell has optical depth $\tau_i$ and unattenuated emission $q_i$. Group adjacent cells in far-to-near order. With $D_i=\sum_{j>i}\tau_j$, the group update is

$$
I_{\rm out}=I_{\rm in}e^{-\sum_i\tau_i}
+\sum_i q_i\,\frac{1-e^{-\tau_i}}{\tau_i}\,e^{-D_i}.
$$

The ratio approaches 1 at zero extinction. Reverse sums give the downstream depths without subtracting large, nearly equal depths. The implementation runs in static channel and depth groups, and recomputes intermediates on the reverse pass. Zero-length cells pad the final group. Relative frequencies or velocities preserve the line coordinate precision. Analytic tests cover emission in transparent cells, swapping hot and cold layers, thick cells and line wings. The valid continuous inputs include extinction, emissivity, path lengths, velocities and widths. [Kernel](cats_co_grouped.py) · [Tests](../tests/test_cats_co_grouped.py)

### 16³ non-LTE CATS camera

Use archived six-level CO populations $f$ and their abundance tangents $df/ds$ from the uniform-grid M23 case. Compare brightness and abundance response for three axial views, two lines and 129 channels. The tangent includes the saved population response. A signed spectral cotangent checks the adjoints of abundance, populations and velocity. Compare against the existing serial depth update, and verify both the area-averaged integrated brightness and its tangent against the archive. The camera runs take the equilibrium fields as inputs.

CPU FP64, one logical CPU on a Xeon Platinum 8573C. Execution takes the median of three synchronized warm calls. XLA temporary space, compilation and the first call are recorded separately.

| Kernel | Forward and JVP s | VJP s | JVP temp MB | VJP temp MB |
| --- | --- | --- | --- | --- |
| Serial cells | 0.058 | 0.157 | 8.26 | 23.38 |
| Four cells per group | 0.125 | 0.160 | 5.70 | 6.01 |
| Eight cells per group | 0.098 | 0.165 | 7.56 | 8.52 |

The maximum peak-normalized discrepancies in brightness and tangent are below $1.5\times10^{-15}$. All three types of adjoint differ by less than $6.0\times10^{-16}$. Four-cell groups substantially reduce estimated VJP temporary space. Warm timings depend on group size and hardware.

On the same 16³ cloud, freeze the population fields, replace each source by the group's integrated-extinction-weighted mean and preserve all cell depths. Compare per-channel brightness and the explicit abundance tangent at $s=1$. Averaging two cells already exceeds the budgets. This rules out using group size or optical depth alone to authorize source averaging on the real non-LTE scene.

| Cells averaged | Brightness error | Abundance tangent error |
| --- | --- | --- |
| 2 | 9.917% | 17.484% |
| 4 | 21.849% | 30.908% |
| 8 | 31.842% | 42.507% |
| 16 | 40.993% | 55.786% |

## Velocity quadrature within constant-source layers

For a known constant-source layer, keep its sum of optical depths and apply the exact slab update. Layers with different source functions remain ordered. At fixed width inside a layer, positive quadrature represents the density-weighted velocity distribution before convolution with the intrinsic Gaussian. Preserve each native sky ray and apply area averaging after transfer. Node preparation and selection run on the host. The JAX kernel differentiates with respect to abundance, the supplied velocity nodes and weights, linewidths and layer sources. Those derivatives hold the choice of nodes and layers fixed. [JAX kernel](cats_co_velocity_groups.py)

For one layer boundary take $t,\hat t$ as the reference and trial optical depths to the observer, $m=\min(t,\hat t)$, and $\delta=|t-\hat t|$. For abundance multiplier $s$ the absolute transmission and tangent errors are

$$
e^{-sm}[-\operatorname{expm1}(-s\delta)],\qquad
e^{-sm}|\delta e^{-s\delta}+m\operatorname{expm1}(-s\delta)|.
$$

Over $[0.5,2]$, evaluate the endpoints and any interior extrema at $\log(1+\delta/m)/\delta$ and $2\log(1+\delta/m)/\delta$, respectively. For $m=0$ the relevant extrema are endpoints. When $\delta=0$ both errors vanish. For a varying sequence of layer temperatures, write the outgoing intensity as a sum of transmissions multiplying the jumps in source. Summing the maxima weighted by the absolute source jumps bounds errors per sky ray and channel. The inequality holds in real arithmetic. This benchmark evaluates it in FP64 and separately checks the discrete spectra and tangents at `0.5, 1, 2`.

Normalize to the native cube peaks at $s=1$, separately for brightness and its abundance tangent, for each view and line. Accept the smallest tested node count meeting both budgets over the interval, 1% brightness and 3% tangent. The full input nodes supply the fallback. Preparation uses the finer fields and a full reference optical-depth calculation. It can be reused for repeated evaluations on the same fields and within the tested interval. Changing the fields or velocity representation calls for a new check. The inequality bounds the effect of compressing optical depth at fixed source functions.

The native 0.5 pc CATS fields supply the same positions and velocities. Temperatures are prescribed by camera depth group. The layered calculation is a controlled test in each view. Independent NumPy formal solutions check the full and reduced LTE spectra and their abundance tangents. Warm timings use resident inputs. Preparation cost is amortized across repeated evaluations.

| 64³ LTE cloud | Nodes per group | Interval brightness / tangent bound | Full / reduced s | Full / reduced temp MB | Prepare s |
| --- | --- | --- | --- | --- | --- |
| isothermal | 64 → 8 | 0.179% / 2.023% | 0.906 / 0.194 | 35.53 / 20.85 | 4.30 |
| layered | 16 → 6 | 0.117% / 0.913% | 1.202 / 0.642 | 52.44 / 41.96 | 9.86 |

## Reproduce and interpret the measurements

Use JAX 0.12.1, the pinned CO catalog, the native 64³ crop and the M23 `cats-gas16.npz` archive. The [velocity reference study](cats_co_velocity.md) describes how to recover the crop. Supply only `--crop` or only `--depth-dir` to run one experiment. For CUDA use the same JAX version and the [CUDA environment](../docs/cuda.md), set `JAX_PLATFORMS=cuda`, `JAX_ENABLE_X64=1` and `XLA_PYTHON_CLIENT_PREALLOCATE=false`, and write a device-specific JSON. XLA figures are temporary-space estimates. The tool also records cumulative allocator peaks when available.

```sh
python -m examples.cats_co_scene --fetch-catalog
python -m benchmarks.cats_co_group_report \
  --crop build/cats64.npz \
  --depth-dir benchmarks/results/local/cats-co-depth \
  --output benchmarks/results/local/cats_co_groups.json
python -m pytest -q tests/test_cats_co_grouped.py tests/test_cats_co_velocity_groups.py
```

Both paths are benchmark implementations. Coupled non-LTE speed, variable-population compression bounds and CUDA measurements remain open.
