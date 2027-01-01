# Resolving both OH main lines before receiver averaging

[Driver](oh_receiver.py) · [Working TOML sampling example](../docs/forward.md#resolving-a-finite-receiver-channel)

Install the prototype extra and obtain the two small pinned catalog files
as in [the OH pair experiment](oh_pair.md). From the checkout run

```sh
for x64 in 0 1; do
  JAX_ENABLE_X64=$x64 JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 python -m benchmarks.oh_receiver build/oh-pair
done
```

The experiment uses indices 5:11 on all axes of the included CATS crop,
with its density, velocity structure, magnetic field and cell length.
We subtract the velocity vector of local voxel (2,2,2), putting that
component exactly on a receiver edge at zero. The oblique central ray
looks along (1,2,3). Temperature follows 7 + 5 ρ/ρmax K. The prescribed
OH abundance 2e−5 per H₂ is a stress control for optical depth, with
15 m/s microturbulence. Peak optical depths are 1.80 and 3.24.
We use LTE with natural damping and dispersion, no beam or noise.

The production path computes emergent spectra on a uniform grid in
receding velocity. It averages boundary-subtracted native bins by overlap
with the six receiver intervals, whose widths range from 135 to 265 m/s.
The native bins cover exactly [−600,600] m/s throughout. The receiver
never averages optical depths or propagation coefficients.

For a separate continuous-spectrum comparison, analytic plane crossings
order the cells. The reference shares the checked catalog and reconstructs
LTE opacity and width in NumPy. SciPy complex Voigt profiles, projected
dipoles and ordered DOP853 Stokes integration give the emergent spectrum
at Gauss–Legendre nodes in each receiver interval. Increasing from 16
to 32 nodes changes each component by less than 6e−10 of its own peak.

## CPU results

Maximum absolute differences as percentages of each reference contrast
peak, across receiver bins and taking the worse of the two windows in FP64.

| Native step (m/s) | Samples | I | Q | U | V |
|---:|---:|---:|---:|---:|---:|
| 200 | 6 | 9.22 | 84.05 | 69.77 | 68.59 |
| 25 | 48 | .251 | 1.226 | .969 | .497 |
| 6.25 | 192 | .0154 | .0781 | .0626 | .0379 |

The 192-sample FP32 run with x64 disabled stays below .081% in every
component. Independently integrating the piecewise constant native
contrast from installed CLI NPZ products reproduces the receiver within
2.2e−7 in FP32 and 1.2e−15 in FP64. The large coarse errors are sampling
errors. Native spacing must resolve the emergent spectrum even if the
receiver channels are broad. No universal spacing follows from one ray.

At 192 samples the maximum JVP discrepancies against fresh integrated
SciPy differences were .095% for log field strength, .111% for a
70 m/s receding shift, .118% for log temperature and .142% for log
abundance across both precisions. The random cotangent dot-product
gap divided by the sum of absolute products was below 6.6e−6 in FP32
and 9e−15 in FP64. Fixed-grid FP64 centred differences agree within
1.1e−8. FP32 differencing of the small I response to magnetic amplitude
is sensitive to cancellation. A .005 step gives 6.67% discrepancy.
Extrapolating .05 and .1 steps reduces the worst field discrepancy
to 1.84%. Prefer the double precision reference for this check.

FP64 CPU forward warm medians over four synchronized calls were
.29 / 1.94 / 4.42 ms at 6 / 48 / 192 samples. At 192 samples the
forward, JVP and VJP took 6.09 / 11.78 / 16.02 s to lower and compile,
then 4.42 / 12.84 / 11.31 ms warm with XLA temporary estimates
.058 / .188 / .277 MiB. Process peak RSS reached 819 MiB. These
single-pixel timings include both windows and exclude the CLI.
Some derivative timings shared CPU resources with another run.

[Fixed Gauss nodes for the same receiver and a moving narrow line](oh_nodes.md)
