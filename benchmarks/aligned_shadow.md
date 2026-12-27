# Two-star transport through an aligned screen

**Keep the first-scatter correction experimental.** It helps with external illumination in this test, but an embedded point source exposes an independent volume error. The camera integral cannot repair the illumination used by subsequent scattering orders. The [driver](aligned_shadow.py) leaves production behavior unchanged.

## Fixed physical scene

Use the one-metre cube, body-frame tensors, camera and first star of the [aligned refinement study](aligned_refinement.md). The 1 THz cloud is cold and the incident bath is dark. A single central ray travels along (2,1,3)/√14 to a unit-area pixel. The positive-Q axis is (3,0,−2)/√13. V is −2 Im J₁₂. Units of the images are W m⁻² Hz⁻¹ sr⁻¹.

The eight parent cells have indices x,y,z in {0,1}. Density in kg m⁻³ is 0.55 + 0.3x + 0.4y + 0.55z except in (0,1,0), a dense screen of 6 kg m⁻³ outside the diffuse camera ray. Rotate the grains first about x by 0.65y − 0.4z + 0.12 radians, then about z by θ + 0.5x − 0.7y + 0.34z. The second star has 45% of the primary spectral luminosity. Place it at (−0.24,0.88,0.36) m outside the pixel or at (0.39,0.63,0.43) m inside the screen and the pixel. Refinement repeats each parent exactly. There is no inferred density or magnetic structure below the parent scale.

## What changes

The public `render_forward` calculation gives direct and diffuse Stokes. At each camera Gauss point the experiment traces finite paths back to both stars, stopping at the star or first box exit. It propagates the attenuated unpolarized light in the ordered anisotropic medium with the full source distance in the inverse-square factor. It subtracts the analogous incident coherency at the original cell centre. Only this difference is scattered locally and propagated to the observer through the remaining foreground. Adding this integral to the diffuse image replaces one scattering order. The direct image and the multiple-scattering volume solution are unchanged. The correction is linear in source powers, vanishes for zero Jones amplitude and requires no extra volume solve.

This implementation prepares one central ray and material-independent path arrays for this cube. It uses the existing Cartesian tracer and the aligned solver's internal direct-beam routine. It rejects an embedded star on the ray, where the point-source integral diverges. The supported fixture avoids stars at cell centres. A production camera would also need bounded path batches across pixels, a treatment for unresolved sources and further checks on heterogeneous scenes.

## Independent comparison

The NumPy/SciPy calculation clips each source and foreground segment against the eight parent boxes, sorts intersections and multiplies transverse Jones propagators. For the six axial, twelve edge and eight corner directions every characteristic passes through successive cell centres. One augmented 13×13 matrix exponential per parent and direction propagates four complex screen entries through a half cell with a constant source determined by nine world coherency entries. Applying the same half step twice gives centre and downstream values. The iteration stops when the maximum update divided by the maximum direct entry is below 10⁻¹¹. This reference is restricted to lattice directions. It does not reuse the JAX paths, solver or derivatives.

Use the 32³ integrated result at the same 26 directions as a finite spatial comparison. For each image or derivative vector the metric is max |difference| / max |reference| across diffuse IQUV. This avoids unstable division by nearly zero components. Derivatives are with respect to θ at 0.41 rad and unit multipliers on the Jones amplitude (including extinction), secondary luminosity and screen density. The direct image is compared separately so it cannot dilute the scattering discrepancy.

| Secondary, grid | Camera | Image | θ | Jones | Light | Screen |
|---|---|---:|---:|---:|---:|---:|
| External 8³ | Centre | 2.80% | 3.10% | 6.57% | 1.95% | 27.76% |
| External 8³ | Integrated | 0.71% | 1.18% | 2.45% | 0.24% | 9.03% |
| External 16³ | Integrated | 0.15% | 0.22% | 0.56% | 0.06% | 1.97% |
| Embedded 4³ | Centre | 18.61% | 29.13% | 57.72% | 22.82% | 125.08% |
| Embedded 4³ | Integrated | 22.75% | 26.69% | 60.45% | 29.24% | 76.24% |
| Embedded 8³ | Integrated | 10.34% | 22.29% | 24.77% | 12.71% | 32.23% |
| Embedded 16³ | Integrated | 3.18% | 6.53% | 9.10% | 3.93% | 13.05% |

The 32³ diffuse IQUV values were (0.024704, 0.005699, 0.007534, 0.005967) externally and (0.103041, 0.022529, 0.044724, 0.035012) internally. The maximum absolute image difference fell from 6.91×10⁻⁴ to 1.76×10⁻⁴ externally at 8³ and rose from 0.01917 to 0.02344 internally at 4³. For the external screen derivative the corresponding change was 7.72×10⁻⁴ to 2.51×10⁻⁴. Integrated 24³ versus 32³ still differed by 3.52% in the embedded rotation derivative.

## Why the embedded case fails

For the embedded star alone compare two estimates of the fraction of its luminosity removed from the direct beam. Integrate tr[(D_abs + D_sca) J_star] over the cube at cell centres, with the angular factor 4π cancelling the chosen unit-source luminosity 4π. Independently subtract the escaping direct luminosity from the emitted luminosity by tracing outward from the star. This second calculation samples no inverse-square singularity. It gives 0.727515, 0.727614 and 0.727654 at Lebedev orders 41, 83 and 131.

| Cells per side | Centre removal | Largest cell contribution | Centre scattering alone |
|---:|---:|---:|---:|
| 4 | 1.6000 | 1.3718 | 0.9408 |
| 8 | 0.5576 | 0.0912 | 0.2803 |
| 16 | 0.6280 | 0.0528 | 0.3228 |
| 24 | 0.6906 | 0.0726 | 0.3617 |
| 32 | 0.7052 | 0.0636 | 0.3631 |

At 4³ the nearest centre is only 0.0572 m from the star. One cell alone represents more removed power than the star emits. This is a quadrature defect of the sampled stellar source. The angular loss identity for each grain still holds. The embedded second and higher orders contribute I = 0.06558 at 4³ versus 0.04214 at 32³, while the integrated first order is 0.06090 on both. A useful next control is conservative stellar deposition over the source cell and its neighbours before solving for multiple scattering. A global rescaling would not restore the directional coherency.

## Angular and numerical controls

Changing **only** the volume angles at 4³ with the embedded source gave integrated I = 0.09892, 0.12648, 0.12011 and 0.12335 with 14, 26, 50 and 110 directions. The last two runs used the native solver only. The Jones-scale derivative of integrated I at 26, 50 and 110 directions was 0.21471, 0.19200 and 0.20715. More angles do not fix the direct power budget. There is no claim of angular or spatial convergence.

On the external 8³ and embedded 4³ cases, eight Gauss points per segment versus four panels of twelve changed the once-scattered Stokes by less than 3.6×10⁻⁸ in absolute units. With just four points the embedded discrepancy reached 3.94×10⁻⁵. Shadow edges and small impact parameters need independent panel checks. The JAX correction gave zero with vanishing Jones amplitude and was linear in secondary luminosity. An on-ray embedded point source was rejected.

The driver compares the actual native direct and diffuse images and the added integral with independent solutions on matching panels. With centred steps of 10⁻⁴ and 5×10⁻⁵ the maximum absolute JVP discrepancies across both cases were below 1.7×10⁻⁹ for native products and 1.6×10⁻¹⁰ for the added integral. A reverse projection checked the correction in both cases and the combined diffuse product in the embedded case. The latter includes the implicit volume derivative. The checks use prescribed material and temperature without a thermal equilibrium solve.

Linux CPU, JAX 0.12.1 FP64, two cores with other work on separate cores, solver at `dff680e`. Times in seconds exclude fixed geometry preparation. Each entry measures the primal and one JVP, with the median of four synchronized warm calls across the four parameter directions. Compilation includes lowering. Peak RSS covers the entire process including reference checks and the requested adjoints, so the memory columns are not incremental costs.

| Case | Native compile / first / warm | Extra compile / first / warm | Peak RSS MiB |
|---|---:|---:|---:|
| External 8³ | 21.54 / 6.53 / 6.65 | 5.45 / .021 / .023 | 963 |
| Embedded 4³ | 26.11 / .826 / .747 | 7.13 / .020 / .009 | 2140 |

The independent 32³ calculations took 115 s externally and 97 s internally on one core each including eight perturbed solves, with about 140 MiB peak RSS. The extra camera work here is for one ray. Explicit paths grow with the number of points, stars and foreground segments. These measurements cannot be extrapolated directly to a large image.

## Reproduce from a checkout

Install the prototype dependencies including SciPy with `lebedev_rule`. Use the repository root and adjust CPU IDs as needed.

```sh
export JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1
taskset -c 0,1 python -m benchmarks.aligned_shadow --grid 8 --native > external.json
taskset -c 0,1 python -m benchmarks.aligned_shadow --grid 4 --inside --native --adjoint > embedded.json
for n in 4 8 16 24 32; do
    python -m benchmarks.aligned_shadow --grid "$n" --budget
    taskset -c 2 python -m benchmarks.aligned_shadow --grid "$n" > "external-$n.json"
    taskset -c 2 python -m benchmarks.aligned_shadow --grid "$n" --inside > "embedded-$n.json"
done
```

Default order 7 means 26 directions. Use order 5 for 14. Reference-only runs use four panels per chord with 12 points each. Native comparisons use a single panel with eight points by default. To check the second difference step without recompiling, use the independent functions below. The row order of `value` is diffuse, centre first order, integrated first order, corrected diffuse, direct. `derivatives` prepends the parameter axis in table order.

```python
import json
from pathlib import Path
import numpy as np
from benchmarks.aligned_shadow import INSIDE, POINT, SECOND, STAR, native, reference

for name, n, second in [("external", 8, SECOND), ("embedded", 4, INSIDE)]:
    data = json.loads(Path(name + ".json").read_text())
    stars = np.array([STAR, second])
    def solve(p):
        return reference(p, n, stars, 7, degree=8, splits=1)[0]
    fd = np.stack([(solve(POINT+h) - solve(POINT-h)) / 1e-4 for h in 5e-5*np.eye(4)])
    print(abs(data["native"]["derivatives"] - fd[:, [4, 0]]).max())
    print(abs(data["correction"]["derivatives"] - (fd[:, 2] - fd[:, 1])).max())

for order in (11, 17):
    base, delta = native(4, np.array([STAR, INSIDE]), order, 8, False)
    print(np.array(base["value"])[1] + delta["value"])
```
