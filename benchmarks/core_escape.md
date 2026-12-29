# Local OH excitation through a CoreFinder image

[Driver](core_escape.py) · [Input, geometry and instrument](core_joint_camera.md) · [OH data](oh_pair.md)

Use the same pinned inputs and benchmark dependencies as the joint LTE camera.
Start in an empty output directory. The preparation step verifies the three
digests and writes the original view A scene without timing an LTE render.

```sh
export PYTHONPATH=. JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 JAX_ENABLE_X64=1
python benchmarks/core_joint_camera.py OH_DIR core_snap042id001.pickle scene --prepare-only
for n in 16 32; do
    for x in 0 1; do
        JAX_ENABLE_X64=$x python benchmarks/core_escape.py scene "$n" measure
        JAX_ENABLE_X64=$x python benchmarks/core_escape.py scene "$n" cli
    done
    python benchmarks/core_escape.py scene "$n" audit
done
for x in 0 1; do
    JAX_ENABLE_X64=$x python benchmarks/core_escape.py scene 16 controls
    JAX_ENABLE_X64=$x python benchmarks/core_escape.py scene 16 profile
done
python benchmarks/core_escape.py scene 32 replay
```

Use the driver’s `cli` mode to supply the local model and cropped NPZ via
`jaxpolrt forward --config ... --set ...`. Running the template TOML alone
renders the original LTE setup. The CLI refuses to overwrite an existing
output. The two volumes are concentric crops, **not** a resolution ladder.
The pixel pitch stays fixed at 2.625 cells, giving 8² and 16² images with
one subray per pixel. The velocity zero point is the componentwise median
of the larger crop. Positive receding velocity projects onto (1,2,3)/√14,
sky up comes from +z and the camera magnetic z component points toward
the observer.

## Assumptions and checks

Keep all MHD densities (62.6–56,752 H₂ cm⁻³ in the larger crop). Adopt
18 K gas within the tabulated 15–200 K collision range, OH/H₂ 1e−7,
95% para and 5% ortho H₂, Gaussian microturbulent sigma 70 m/s,
and a 2.725 K isotropic bath. Assume a local coherence length of
1.5428387907456838e14 m (0.005 pc, one original cell), independent
of velocity gradients and camera chord lengths. These are controlled
inputs, not inferred chemistry. The 8-level, 14-transition local
escape model has scalar populations, no polarized excitation, intercell
pumping or maser transport. The OH windows use Zeeman dispersion and
natural damping. Keep native IQUV and direct contrast at all 48 nodes
per window, apply the 45×32 arcsec beam to contrast and then integrate
six finite channels by fixed Gauss order eight. The independent 352.697 GHz
dust image uses 12 K, alignment 0.8 and the same density and field. It
does not enter the line excitation.

Both windows converged throughout both volumes. At 32³ the worst relative
balance was 6.62e−7 (FP32, ≤20 iterations) and 1.55e−15 (FP64, ≤37).
The minimum lower fraction times degeneracy ratio minus upper fraction
across all retained transitions was 8.14e−12, positive in both precisions.
Independent density, temperature, abundance and ortho log directions
gave finite full-volume tangents with |sum dp| below 6e−10. The image
probe also shifts velocity by 70 m/s per unit and scales B logarithmically.
Its mixed direction in that order is (.3, −.2, .4, .6, −.5, .7).
The fixed random cotangent normalizes each product and Stokes component
by its own peak within each run. At 32³ the tangent contraction and
reverse projection were 67.54695 and 67.54677 in FP32 and agreed within
2e−13 in FP64. Six separate fresh centered FD checks used h=2e−4 in FP64.

SciPy solves independent rate balances on both density extrema and
every segment of one near-central ray per crop. On the same prepared
geometry it propagates Voigt profiles by ordered augmented 5×5
exponentials. Selected optical depths reach 12.09 across transitions
and only 0.109 for the main lines. Across both crops and lines,
component peak-relative native errors were below 1.4e−5/1.6e−11
(FP32/FP64), mixed JVP errors below 6.3e−6/3.2e−8 against fresh SciPy
FD. The full FP32 versus FP64 comparison over all eleven image products
and tangents stayed below 2.7e−5 by the same metric. This tests fixed
nodes, without a spectral refinement claim.

A separate uniform column at 2e4 H₂ cm⁻³ checks one cell versus two
identical half-length layers at the same physical escape length.
Perturb OH abundance by exp(s) and escape length by exp(−s) together.
At s=0 the fractional tangent vanished while contrast changed. Copying
the fractions into prescribed mode and differentiating number density
alone reproduced that response. The extra unused levels required by
the 24-entry prescribed interface are zero. Peak-relative splitting
errors in contrast and tangent stayed below 2e−5 FP32 and 4e−14 FP64.
In a separate failure control, a negative escape length in only the first
window invalidated its fractions and JVP while the second remained finite.

## CPU costs and replay

JAX 0.12.1 CPU, four-core quota, x64 explicitly off/on in separate
processes. Times are seconds, F/J/V = forward, mixed JVP, projected VJP.
Each measured function was lowered and compiled separately, called once
then timed three more times with synchronization. Temp is the executable's
XLA estimate in MiB. RSS is cumulative process high water in MiB through
the last measurement including earlier volume probes and compiled programs.

| volume, precision | compile F/J/V | first F/J/V | warm median F/J/V | temp F/J/V | RSS |
|---|---|---|---|---|---|
| 16³ FP32 | 6.31/10.52/20.21 | 1.11/3.24/3.83 | 1.08/3.07/3.95 | 2.14/3.65/5.00 | 950 |
| 16³ FP64 | 6.38/11.72/20.09 | .89/1.71/2.51 | .84/2.07/2.36 | 4.34/7.35/10.27 | 907 |
| 32³ FP32 | 6.37/11.73/19.86 | 8.24/23.83/32.03 | 8.20/23.54/32.53 | 5.24/14.01/18.24 | 972 |
| 32³ FP64 | 6.00/10.27/18.74 | 6.52/14.24/20.60 | 6.34/14.06/19.05 | 10.54/31.89/38.35 | 1128 |

At 32³ the volume-only fixed point plus diagnostics and the separate
volume JVP took .755/.831 s FP32 and 2.88/3.22 s FP64. These probes can
discard the camera. They do not isolate individual kernels by subtraction.
FP32 was faster on excitation and slower on the complete image here.

To locate reverse cost, `profile` supplies the saved two fractional volumes
as separate inputs, retaining the density and abundance factors in the
camera graph. It pulls the **same** image cotangent back to the six
parameters and both fraction arrays, then applies those two cotangents to
the local solve. The two parameter contributions must add back to the
original gradient. The experiment patches only the benchmark process
during tracing. At 16³ the camera pullback took 3.47 s FP32 and 1.66 s
FP64, versus .366/.846 s for the population pullback including replay.
A separate full-volume downward collider rate build took 1.4/2.2 ms.
It excludes detailed-balance completion, radiative updates and LU.
Keeping all plane intermediates for the implicit adjoint reduced population
times to .157/.390 s, raising temp from 3.26/6.48 to 13.44/43.82 MiB.
Asking rematerialization to save only while primitives showed no reliable
win (.770 → .740 s FP64 with identical temp in a separate run). This
predicate does not guarantee that a nested custom root is saved.

Finally, `replay` compares complete FP64 image VJPs within a process,
first with production checkpointing and then retaining all plane residuals.

| crop | warm s | compile s | first s | XLA temp MiB | cumulative RSS MiB |
|---|---|---|---|---|---|
| 16³ | 2.39 → 2.26 | 18.12 → 17.05 | 2.34 → 2.43 | 10.27 → 48.63 | 808 → 983 |
| 32³ | 18.84 → 17.29 | 17.88 → 17.66 | 18.08 → 17.61 | 38.35 → 340.56 | 823 → 1266 |

RSS in the second run includes the earlier executable. The 32³ warm
saving of about 8% costs nearly nine times the estimated temporary
memory. Keep the existing plane replay policy. No GPU measurements.

## CPU paired propagation after 57724cb

Run `python benchmarks/core_escape.py scene 16 camera` after measure
(or substitute 32). This replays saved fractions and their JVP as dynamic
inputs and checks the VJP including the pullback to each fraction array.
Use the same saved files and this driver with either installed wheel.

Both precisions use affine transmission plus a source integral for these
windows. At 16³ both executed 24 profile blocks and 792 layer steps with
zero doublings in a separate instrumented run. Neither used LTE Jones
transport. The CPU scan now expresses each four-term dot product as
broadcast products and additions. The original column scaling, Taylor
order, doubling limits, two independent sources and depth order remain.

Warm medians in seconds (forward/JVP/VJP), same CPU setup as above.
Full runs use the preceding measurements as baseline. Camera-only runs
use identical saved arrays and weights before and after.

| crop | precision | scope | prior | CPU products |
|---|---|---|---|---|
|16³|FP32|camera|.95/3.15/3.56|.18/.43/.96|
|16³|FP64|camera|.45/1.42/1.70|.19/.61/1.01|
|32³|FP32|camera|8.56/26.85/33.16|1.96/4.24/8.93|
|16³|FP32|full|1.08/3.07/3.95|.24/.57/1.20|
|16³|FP64|full|.84/2.07/2.36|.52/.95/1.77|
|32³|FP32|full|8.20/23.54/32.53|1.99/4.70/11.01|
|32³|FP64|full|6.34/14.06/19.05|6.50/9.40/19.13|

For 32³ FP32, full compile times rose to 6.98/12.15/25.87 s,
first calls took 2.05/5.33/11.34 s, XLA temps were 5.24/14.01/18.24
MiB and process peak was 1034 MiB. FP64 measured 6.54/16.80/29.22 s,
5.67/10.98/21.32 s, 10.54/31.89/38.35 MiB and 1154 MiB respectively.
No clear full FP64 forward or reverse speedup at 32³. Across both
crops the largest change in full line products or mixed JVPs relative
to each component peak was below 9e−7 FP32 and 2e−15 FP64. Dust
products and fractional volumes were unchanged. No GPU timing.
