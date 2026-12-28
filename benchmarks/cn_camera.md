# Four CN lines through a sheared cloud

[Driver](cn_camera.py) · [Named line inputs](../docs/forward.md) · [Branch normalization](polaris_normalization.md)

The pinned POLARIS CN gas file ends after 874 radiative transitions between
416 levels. The reader finds no collision partners. A molecular radius in the
Zeeman file cannot supply state-to-state rates. That file covers IDs 11–17.
This experiment uses **prescribed** level densities in the complete catalog
order. It tests neither a population solution nor magnetic sublevel alignment.

From the checkout with the prototype dependencies and installed
`jaxpolrt` on PATH, run on Linux with

```sh
data=$(mktemp -d)
rev=03280f5a555952bd5c6c3dcd7c881454ed637c24
for f in cn.dat cn_zeeman.dat; do
  curl -fsSL "https://raw.githubusercontent.com/polaris-MCRT/POLARIS/$rev/input/gas/$f" -o "$data/$f"
done
for x64 in 0 1; do
  PYTHONPATH=. OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=$x64 python benchmarks/cn_camera.py "$data"
done
```

The driver verifies both SHA-256 digests and runs the thick case through the
installed CLI in a temporary directory. Both cases use the Python forward
API with 73 radio channels and blocks of eight. The central ray through
a synthetic 3×2×3 grid crosses six cells in known order. The gas velocity
changes along the ray, with 2.2 km/s microturbulent standard deviation.
Near the maximum of line 14, lines 14 and 15 each contribute at least 2.83
to the same channel's optical depth. Lines 16 and 17 sample more separated
features. Perturbing level 6 changes emission and stimulated absorption
in both 14 and 17. Kinetic temperature affects the thermal width alone.

For each of the four unequal-Landé pairs the reference reconstructs dipoles
from angular momentum projectors and signed shifts from magnetic quantum
numbers. It uses tabulated frequencies, Einstein A and all outgoing decays
of each participating upper level, including ID 18 in the width of ID 16.
It sums complex SciPy Voigt profiles and spontaneous emissivities before
applying ordered 5×5 affine exponentials. Intensities are scaled by
1e−17 W m⁻² Hz⁻¹ sr⁻¹. Removing dispersion in the reference changes
thick U by 0.91% of its contrast peak.

The thin control reduces all populations by 100 and field amplitudes by
10 and removes incident Q and U. Its emergent U peaks at 2.71e−25 in SI.
The controls exercise different regimes and do not isolate one causal factor.
The field tilt parameter adds a world-x component before amplitude scaling,
so both direction and magnitude may change.

## CPU results

Each entry takes the largest error over channels, absolute and direct
contrast spectra, and I, Q, U, V **after** dividing each component by its
own peak contrast or peak directional derivative. The independent derivative
uses fresh centered differences at two steps with Richardson extrapolation.
For each of six directions the adjoint check uses separate random channel
weights per Stokes component and divides the dot-product discrepancy by
the sum of absolute products. These are observed discrepancies including
finite-difference cancellation, especially for weak temperature responses.

| Precision | Peak τ | Forward | JVP vs SciPy FD | Adjoint |
|---|---:|---:|---:|---:|
| FP32, x64 off | 8.714 | 8.88e−6 | 4.38e−4 | 3.87e−5 |
| FP32, x64 off | 0.0872 | 1.28e−6 | 1.97e−6 | 2.26e−7 |
| FP64 | 8.714 | 5.87e−14 | 7.29e−9 | 7.45e−14 |
| FP64 | 0.0872 | 2.87e−10 | 1.21e−6 | 5.57e−16 |

The largest FP32 tangent discrepancy was thick U under field tilt.
The CLI maxima were 8.15e−6 and 5.88e−14 respectively.
On CPU with JAX 0.12.1, compilation dominated this single pixel.
The following triplets are forward / JVP / VJP, with five synchronized
warm calls per median. RSS is the cumulative Python process high-water
mark through the VJP measurement. Temporary storage is an XLA estimate.

| Precision | Lower + compile (s) | First (ms) | Warm (ms) | Temporary (MiB) | RSS (MiB) |
|---|---|---|---|---|---:|
| FP32 | 1.44 / 2.26 / 3.42 | 86.5 / 13.0 / 15.5 | 4.89 / 12.79 / 15.50 | .022 / .093 / .233 | 505 |
| FP64 | 1.53 / 2.35 / 3.42 | 4.05 / 7.59 / 9.15 | 2.65 / 5.95 / 7.46 | .043 / .184 / .462 | 491 |

These timings exclude the CLI subprocess, geometry and reference calculations.
They do not predict throughput on larger images or GPUs.
