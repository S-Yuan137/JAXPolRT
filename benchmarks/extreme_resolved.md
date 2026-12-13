# Resolved CN profiles and derivatives

English · [简体中文](extreme_resolved.zh-CN.md)

[Measurements, inputs and accuracy checks](results/extreme_resolved_report.json) · [Zeeman conventions](../docs/references/zeeman.md) · [Line-profile kernel](../jaxpolrt/voigt.py)

## What changed

Anomalous Zeeman transfer evaluates a complex line profile for every shifted component outside its weak-field expansion. This calculation is especially costly when all cells require resolved components. The [Weideman approximation](https://doi.org/10.1137/0731077) uses the same denominator three times. For $z=x+i y$, $y\ge0$, use

$$
D=(L+y)^2+x^2,\qquad
\frac{1}{L-iz}=\frac{L+y+ix}{D},\qquad
\frac{L+iz}{L-iz}=\frac{(L-y)(L+y)-x^2+2iLx}{D}.
$$

With $|z|<R=6.5$, $L^2\le D<(L+R)^2$. One real reciprocal is sufficient for the argument and both divisions. To classify a sample, compare $\min(|x|,R)^2+\min(|y|,R)^2$ with $R^2$. Capping is confined to the comparison. On the wings, write $z=s(u+iv)$, $s=\max(|x|,|y|)$ and use $(1/s)(u-iv)/(u^2+v^2)$. The squared norm is in $[1,2]$ even for very large finite detuning. The original coefficients, near-axis Gaussian correction and analytic derivative rules remain in place. Rounding can change close to the switch. [Formulae and sources](../docs/references/README.md)

## What was measured

The CATS fixture uses CN lines 14 and 15, 16 rays through 16 layers each, and two windows totaling 258 channels. Density is 100 times the [CATS crop](../examples/data/README.md) and the dense reference field is 10 times the original. Field scales below multiply that dense field. Scale 100 is a synthetic stress case. All 512 cell–line pairs use shifted components. At scale 1 the weak-field expansion applies to 80.1% of the pairs and at 0.1 to all of them. Each run returns all four Stokes components. The gradient includes eight parameters listed in the report.

| Field scale and operation | Compile (s) | Warm median (ms) | Temporary estimate (MB) | Peak RSS (MB) |
| --- | --- | --- | --- | --- |
| 100× forward, pair 1 | 5.03 → 4.99 | 336.0 → 205.6 | 17.45 → 17.45 | 421.0 → 428.0 |
| 100× forward, pair 2 | 5.15 → 4.60 | 297.5 → 193.8 | 17.45 → 17.45 | 421.8 → 411.7 |
| 100× value and gradient, pair 1 | 13.62 → 14.84 | 549.2 → 475.2 | 57.57 → 57.57 | 751.2 → 763.7 |
| 100× value and gradient, pair 2 | 12.27 → 14.08 | 511.6 → 466.6 | 57.57 → 57.57 | 752.9 → 766.8 |
| 1× value and gradient | 12.71 → 12.86 | 283.9 → 299.2 | 57.57 → 57.57 | 753.1 → 756.2 |
| 0.1× value and gradient | 14.60 → 13.11 | 288.3 → 212.8 | 57.57 → 57.57 | 751.2 → 766.6 |

The baseline is `d35a163`. Runs used JAX 0.12.1 in FP64, one logical CPU per process, a shared CPU quota and eight synchronized repetitions after the first execution. Forward and gradient comparisons at scale 100 each use both revision orders. Compiler estimates describe temporary buffers. Process peak RSS includes compilation and the runtime. No accelerator was measured. A second partition of individual wing samples gave inconsistent gains and added a scatter. A custom contraction for weighted profile derivatives increased temporary storage or runtime. Both experiments remain in the archive.

The two strong-field pairs gave 1.63× and 1.54× faster forward runs and 1.16× and 1.10× faster value-and-gradient runs. Gradient compilation took longer and its peak RSS rose by 12–14 MB. Estimated temporary storage was unchanged. The single mixed-field pair took 5.4% longer after warm-up. Shared-host load varied, so repeat single-pair results on the target hardware.

## Scientific checks

The independent [SciPy solver](anomalous_reference.py) projects dipoles onto the sky and integrates each finite layer with DOP853. At field scale 100 and peak scalar optical depth 6.30, maximum errors across the 258 channels and all rays were below 1.65e−10 of each reference Stokes contrast peak. The directional derivative differed by 1.99e−7 from an independent central difference, within the existing 3e−6 tolerance. The [CN validation](anomalous_cn.py) passed all nine checks, including a separate derivative at zero field. The full spectra used for each before-and-after comparison matched the SHA-256 digests in the timing records. At field scale 100 the baseline and updated spectra agreed within 5.98e−16 of their individual absolute Stokes peaks. Across all three field scales, the largest change occurred in mixed-field Stokes V at 2.32e−14 of its peak.

[Scientific stress tests](scientific_stress.py) compare the profile and derivatives against independent Cauchy integrals of SciPy `wofz` using 64 and 128 nodes. Two extra grids use 9,852 points spanning the line core and wings, and 32,522 samples around the switching radius. The largest relative error of the tangent of the fourth derivative on the second grid increased from 2.25e−8 to 2.34e−8 under the existing 3e−8 criterion. The projected adjoint error there was 1.67e−9. [Cauchy differentiation](https://doi.org/10.1007/s10208-010-9075-z)

## Repeat the calculations

Use the [pinned POLARIS catalogs](https://github.com/polaris-MCRT/POLARIS/tree/03280f5a555952bd5c6c3dcd7c881454ed637c24/input/gas). Run in each checkout with `PYTHONPATH=.` and fresh output directories. For the other cases set `--cats-field-scale` to 1 or 0.1.

```sh
export PYTHONPATH=.
export OPENBLAS_NUM_THREADS=1
export JAX_ENABLE_COMPILATION_CACHE=0
gas=/path/to/POLARIS/input/gas
out=benchmarks/results/local/cn-resolved
mkdir -p "$out"
python benchmarks/anomalous_cn.py --gas "$gas/cn.dat" --zeeman "$gas/cn_zeeman.dat" \
  --cats-field-scale 100 --no-plot --output-dir "$out"
python benchmarks/solver_resources.py --fixture cn-cats --operation both --repeats 8 \
  --cn-gas "$gas/cn.dat" --cn-zeeman "$gas/cn_zeeman.dat" \
  --cats-field-scale 100 --report "$out/resources.json"
```

Use the updated stress driver for both sets of profile kernels. To check the old kernels, run the following from outside both checkouts and set `PYTHONPATH=/path/to/d35a163:/path/to/updated/benchmarks` in place of `PYTHONPATH=.:benchmarks`. The routine mirrors the positive real parts and applies the original tolerances.

```sh
PYTHONPATH=.:benchmarks JAX_ENABLE_X64=1 python - <<'PY'
import numpy as np
import scientific_stress as stress

x = np.r_[np.linspace(0, 6.5, 311), np.geomspace(6.5, 1e5, 101)[1:]]
y = np.array([0, 1e-13, 1e-8, 1e-6, 1.01e-6, 1e-4, 0.01, 0.25, 1, 2, 10, 1e4])
annulus = np.linspace(6.2, 6.8, 101)[:, None] * np.exp(1j * np.linspace(0, np.pi / 2, 161))
for grid in (x[:, None] + 1j * y, annulus):
    result = stress._voigt_moment_stress(first_quadrant=grid)
    print(result)
    assert result["pass"]
PY
```
