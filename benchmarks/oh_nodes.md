# Fixed positive quadrature for finite OH channels

[Python experiment](oh_nodes.py) · [Receiver model and catalogs](oh_receiver.md)

Use the same checkout, prototype dependencies and two pinned POLARIS files
as the receiver experiment. Run each precision in a fresh process.

```sh
for x64 in 0 1; do
  JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 JAX_ENABLE_X64=$x64 python -m benchmarks.oh_nodes build/oh-pair
done
```

## Where to apply the rule

The named-line kernel accepts explicit receding velocities. The public
forward configuration specifies uniformly spaced sample centres and
the receiver assumes piecewise constant bins. Feeding Gauss nodes into
that overlap calculation would give the wrong weights. The checkout
experiment instead passes the nodes to the lower-level line kernel
and retains the native samples separately from the weighted reduction.
There is no change to CLI sampling or saved products.

For a small fixed window the helper returns velocities in m/s and a
matrix of dimensionless averages. The following uses an existing
callable returning native contrast with spectral axis first.

```python
from benchmarks.oh_nodes import rule
from jaxpolrt.instrument import apply_spectral_channels

nodes, weights = rule([-600, -360, -200, 0, 200, 335, 600], 16)
native = render_at_velocities(nodes)
channels = apply_spectral_channels(native, weights)
```

See the driver's `native` function for the two-window implementation
with a leading line axis. Every node uses full ordered line transfer,
including magneto-optical terms. For each interval [a,b] a Legendre
node x maps to a+(b−a)(1+x)/2 and its positive weight maps to w/2.
This includes division by the channel width. No material-dependent
sampling decisions enter differentiation. Prepare nodes outside JIT.
The small dense weight matrix is intended for a handful of channels.

## Matching the science case

Reuse the 6³ oblique CATS ray, both OH LTE windows and the original
six receiver intervals. Apply the following whole-volume perturbations
to test sensitivity to velocity phase, width and optical depth together.
The warm and cold cases are stress controls, with fixed microturbulence.

| Case | Additional receding shift (m/s) | T multiplier | OH abundance multiplier |
|---|---:|---:|---:|
| Edge | 0 | 1 | 1 |
| Warm, thin | 100 | exp(.7) | exp(−3) |
| Cold, thick | 132.5 | exp(−.8) | exp(1.5) |

The SciPy reference uses independent ordered Voigt transfer at 64
nodes per interval. Its 32 to 64 change stays below 4e−10 of each
component peak. Fresh centred differences use 1e−4 steps in log field
strength, velocity in units of 70 m/s, log temperature and log abundance.
Each derivative uses its own peak for normalization. Errors are maxima
over both windows and all four Stokes components. The uniform control
also checks the original public forward API on the edge case.

| FP64 rule | Total nodes | Edge spectrum / worst derivative | Warm spectrum / worst derivative | Cold spectrum / worst derivative |
|---|---:|---:|---:|---:|
| Gauss 4 | 24 | .00538 / .0505 | .000128 / .000726 | .0926 / 12.1 |
| Gauss 8 | 48 | 3.80e−6 / 5.51e−5 | 3.27e−10 / 3.15e−6 | .00100 / .179 |
| Gauss 16 | 96 | 3.31e−10 / 3.97e−6 | 2.71e−10 / 3.15e−6 | 2.55e−7 / .000148 |
| Uniform 6.25 m/s | 192 | .000781 / .00141 | .000254 / .000532 | .000998 / .0667 |

In the cold case Gauss 8 misses the velocity derivative by 17.9%
and abundance derivative by 13.0% even though the spectrum looks
accurate. Gauss 16 keeps both below .015%. With x64 disabled, the
worst Gauss 16 spectral and derivative errors across the cases are
both below .020%. Random cotangent adjoint checks divide the absolute
dot-product discrepancy by the sum of absolute products.

## A fixed order can miss a peak

As an independent sampling control, put a Gaussian of standard deviation
5 m/s at the midpoint of a 200 m/s bin. Compared with the exact normal
CDF integral, orders 8, 16 and 32 recover only 0.69%, 49.70% and 98.95%
respectively. This example tests sampling alone. It makes no claim about
the minimum thermal width of the simulated OH gas. Check a finer rule
and independent resolution against the narrowest expected profiles and
velocity phases, including gradients. Two orders that both miss the line
can agree spuriously. Keep the selected nodes fixed across parameter changes.

## Matched CPU costs

Both paths use the same lower-level renderer with eight-node blocks.
Each row gives forward / JVP / VJP for the edge case. Alternate the two
compiled executables for 12 synchronized calls per method, reversing
their order each round. JAX 0.12.1 on CPU, one oblique pixel.

| Precision and grid | Lower + compile s | Paired warm median ms | XLA temporary MiB |
|---|---|---|---|
| FP32 Gauss 16 | 5.65 / 10.72 / 15.61 | 2.11 / 5.53 / 6.16 | .014 / .076 / .136 |
| FP32 uniform | 5.62 / 10.18 / 16.10 | 4.09 / 11.26 / 10.54 | .017 / .079 / .139 |
| FP64 Gauss 16 | 4.66 / 10.03 / 14.67 | 2.03 / 6.04 / 4.88 | .023 / .148 / .264 |
| FP64 uniform | 5.27 / 12.96 / 13.66 | 3.78 / 10.87 / 9.36 | .044 / .169 / .284 |

Compilation dominates short runs. The warm advantage of 1.71–2.04×
comes with small absolute changes in temporary storage. Process peak RSS
was 944 and 950 MiB across all compiled variants. These measurements
do not establish image-scale throughput or an optimal universal order.
