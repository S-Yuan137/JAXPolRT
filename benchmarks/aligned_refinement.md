# Where the aligned-star image changes under refinement

The [driver](aligned_refinement.py) uses the [aligned-star regression](../tests/test_aligned_star.py) on a uniform one-metre cube. The camera sees an offset star and a single diffuse ray along photon direction (2,1,3)/√14. Its physical pixel area stays at 1 m². Temperature and incident background are zero. All diffuse light comes from scattering. Positive Q is along (3,0,−2)/√13 and V is −2 Im J₁₂. The three controls are the grain rotation about z in radians, a scale on the complex Jones amplitude (including its quadratic contribution to extinction), and a scale on stellar luminosity. Their nominal values are (0.41, 1, 1).

**The main spatial error here is sampling the illumination of the first scatter at cell centres.** At fixed 590 directions the diffuse I rotation derivative changes from −0.00399638 to −0.00441470 between 8³ and 16³. The once-scattered part alone changes from −0.00311547 to −0.00352212. Integrating this part at the actual positions along the camera ray gives −0.00363696 on both grids. Retaining the original higher scattering orders then gives total derivatives −0.00451787 and −0.00452953. The directly transmitted beam has a different path and stays unchanged.

## Two separable calculations

1. The independent NumPy calculation propagates world coherencies. In this homogeneous convex cube the response between a pair of cells depends only on their index offset. For every positive-weight Lebedev direction, intersect an upstream centre ray with grid planes. Over each chord integrate the operator mapping J to 1.5 A J A†, where A propagates the projected scattering Jones amplitude to the target. The transverse matrix exponential uses the characteristic polynomial on the two-dimensional screen. Sum the weighted operators into a 9×9 convolution kernel. A doubled, zero-padded FFT applies the kernel without periodic wraparound. Starting from the attenuated stellar mean, iterate until the maximum update divided by the maximum absolute stellar entry is below 10⁻¹². The kernel storage alone is 81 × (2N)³ complex doubles. This shortcut requires uniform coefficients along every segment.
2. The optional JAX experiment adds the difference between two first-order integrals to the **native diffuse** output of `render_forward`. At each Gauss point, propagate the unpolarized external star to that point and separately to its cell centre. Include inverse-square dilution in both. Scatter the difference once and propagate to the camera with matrix exponentials. This leaves the volume solution, second and later orders, and unresolved direct image intact. It changes the spatial approximation. It is confined to this benchmark and uses known uniform material, fixed geometry and a star entering through the low-z face. It cannot infer subcell material or handle arbitrary intervening structure.

The NumPy calculation also integrates those first-order terms independently. It uses fresh centred differences for all three controls. The JAX calculation differentiates both the production map and the extra integral. The correction can be evaluated without a second volume solve.

## Separate checks

- **Path integration.** At 8³ and 590 directions changing from five to eight Gauss points per segment changed the uncorrected diffuse values and slopes by at most 2.7×10⁻¹⁴ in absolute units, and the corrected ones by at most 2.1×10⁻¹². The one-cell FFT image agreed within 5×10⁻¹⁵ with the regression's dense matrix exponential and direct solve at orders 3, 5, 7 and 11, with and without rotation, using 12 points.
- **Angular sampling.** At fixed 8³, native diffuse V for 14 and 26 directions was 0.00061592 and 0.00054910. The independent 590-direction centre-sampled value was 0.00054560. The difference relative to that value falls from 12.9% to 0.64%. Rotating all 590 directions by 0.37 radians about x then 0.61 about y changed V by 0.065%. The once-scattered contribution is independent of these diffuse directions. The angular change appears in subsequent scattering orders.
- **Spatial sampling.** At 590 directions the uncorrected I rotation derivative at 24³ was −0.00458635, overshooting the 32³ result of −0.00450159. The relative change of a single pair need not bound the remaining error. On these two grids the corrected values were −0.00453740 and −0.00453639.

## Matched comparison

Use the 32³, 590-direction independent calculation with the first scatter integrated along the ray as a **finite reference**. Its diffuse IQUV was (0.03086884, 0.01138269, 0.00621076, 0.00056278) in W m⁻² Hz⁻¹ sr⁻¹. The smallest absolute component among the three reference derivative vectors was 0.00044972. Each entry below gives maximum absolute discrepancy / maximum componentwise relative discrepancy across IQUV. The maxima may occur on different components. Stellar scale derivatives equal the image by linearity.

| Grid, directions | Camera | Diffuse image | Rotation derivative | Amplitude derivative |
|---|---|---:|---:|---:|
| 8³, 14 | Centres | 4.4e−4 / 9.44% | 6.5e−4 / 6.65% | 4.4e−4 / 42.33% |
| 8³, 14 | Integrated first scatter | 1.0e−4 / 11.61% | 2.2e−4 / 4.85% | 3.0e−4 / 45.41% |
| 8³, 26 | Centres | 4.9e−4 / 7.92% | 5.9e−4 / 11.21% | 5.1e−4 / 28.50% |
| 8³, 26 | Integrated first scatter | 8.0e−5 / 0.48% | 9.8e−5 / 0.50% | 2.6e−4 / 4.77% |
| 12³, 50 | Centres | 8.3e−4 / 5.92% | 5.6e−4 / 4.22% | 6.7e−4 / 7.71% |
| 12³, 50 | Integrated first scatter | 8.4e−6 / 0.14% | 1.8e−5 / 0.40% | 1.7e−5 / 0.96% |

The correction can worsen relative errors with 14 directions. Even at 26 directions the amplitude sensitivity of U remains problematic. Rotating the 50-direction rule at 12³ gives maximum corrected differences of 0.65%, 0.20% and 2.60% respectively in the independent solver. Using the **uncorrected** 32³ calculation as an alternative reference gives 0.58%, 1.17% and 2.40% for the unrotated corrected 12³ case. At 32³ rotating the 590-direction rule changes the corrected amplitude derivative by up to 0.035%. These are sensitivity checks for one line of sight. They do not establish continuum convergence, accuracy in heterogeneous clouds or a new default.

## Cost and verification

Measured on Linux, Python 3.12, JAX 0.12.1 CPU in FP64, NumPy 2.5.5 and SciPy 1.18.1, using the solver at `62fc530`. The JAX runs used two cores with other work on separate cores. Times are seconds for the direct and diffuse images with one JVP. Compilation includes lowering. The first synchronized execution is separate from the median of four warm executions (rotation twice, amplitude, light). The extra integral was compiled and timed separately with the same schedule. These timings exclude host scene preparation. RSS is the Linux process high-water mark across the whole driver including the independent check, not accelerator memory.

| Grid, directions | Compile | First | Warm | Extra compile | Extra first | Extra warm | RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8³, 14 | 23.98 | 1.396 | 1.389 | 2.61 | .0100 | .0090 | 949 |
| 8³, 26 | 20.01 | 3.405 | 3.691 | 2.79 | .0120 | .0088 | 936 |
| 12³, 50 | 22.82 | 37.172 | 27.294 | 2.65 | .0113 | .0099 | 951 |

At matching discretization the largest absolute discrepancy from the independent centred differences was 1.13×10⁻⁹ or less for direct and diffuse JVPs and below 1.81×10⁻¹⁰ for the corrected diffuse JVPs. The production residual was below 3.7×10⁻¹¹. The 32³, 590-direction reference ran only in NumPy on one core, taking 4.23 s for the nominal solution with 1064 MiB peak process RSS across the full finite-difference run. Halving its step from 10⁻⁴ changed the derivatives by less than 8.5×10⁻¹⁰ in absolute units. The FFT method exploits uniformity and its timing cannot predict the cost of general JAX transport.

## Reproduce

From the repository root with the prototype extras installed, use a fresh process per case. SciPy must provide `scipy.integrate.lebedev_rule`. The examples use Linux CPU affinity. Adjust the core IDs on other hosts.

```sh
export PYTHONPATH=. JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1
driver=benchmarks/aligned_refinement.py
taskset -c 0,1 python "$driver" --grid 8 --order 5 --native > n8-a14.json
taskset -c 0,1 python "$driver" --grid 8 --order 7 --native > n8-a26.json
taskset -c 0,1 python "$driver" --grid 12 --order 11 --step 5e-5 --native > n12-a50.json
for n in 8 16 24 32; do
    taskset -c 2 python "$driver" --grid "$n" --order 41 > "n$n-a590.json"
done
python "$driver" --grid 12 --order 11 --rotate > rotated.json
python "$driver" --grid 32 --order 41 --rotate > rotated-fine.json
python "$driver" --grid 32 --order 41 --step 5e-5 > half-step.json
python "$driver" --grid 8 --order 41 --degree 5 > path-check.json
```

`--order` is the Lebedev polynomial order. Only positive weights are accepted. `--rotate` changes just the volume quadrature. Default `--degree` is eight Gauss points per segment and default `--step` is 10⁻⁴. The driver always solves the independent problem, including the six perturbed cases. With `--native` it also checks direct and diffuse images, the extra integral and their JVPs against that reference at the same resolution. Keep this flag off for the costly fine grids.

The five rows of `images` are direct, diffuse, once-scattered at centres, once-scattered along the ray and corrected diffuse. `derivatives` prepends the parameter axis (rotation, amplitude, luminosity). Each last axis is IQUV. For example, to compare actual production derivatives with the finite reference, including and excluding the extra integral, run

```python
import json
from pathlib import Path
import numpy as np

fine = json.loads(Path("n32-a590.json").read_text())
target = np.array(fine["derivatives"])[:, 4]
case = json.loads(Path("n12-a50.json").read_text())["native"]
for estimate in (np.array(case["derivatives"])[:, 1], case["corrected_derivatives"]):
    diff = np.abs(estimate - target)
    print(diff.max(axis=1), (100 * diff / abs(target)).max(axis=1))
```
