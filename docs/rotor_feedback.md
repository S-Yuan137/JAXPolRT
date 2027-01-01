# Does returning polarized radiation to the CO rates matter?

At fixed local axes in the [moving CATS crop](rotor.md#small-mhd-illustration),
feedback shifts the CO 2→1 line-centre Q fraction by **−5.00 ppm**
and the U fraction by **+1.05 ppm**. These are changes in signed
fractions of the line signal. A controlled slab gives a substantially
larger Q response. Neither establishes a universal correction.

## Reproduce on CPU

Use the [pinned CO table and dependencies](rotor.md#reproduction-on-cpu).
The crop is already in the checkout.

```sh
OPENBLAS_NUM_THREADS=1 python -m benchmarks.rotor_feedback "$ref/lambda/co.dat"
```

The [benchmark](../benchmarks/rotor_feedback.py) compares two calculations
with identical gas, field, angular weights, central chords, frequency
nodes, camera and collision model (J=0…3, 30 K, mixing factor 1).

1. **One pass.** Converge four scalar rotational populations. Retrace the
   directional scalar intensities in NumPy, using the same normalized
   Doppler quadrature and full target-cell averages. For each line let
   N be profile-averaged intensity divided by 2hν₀³/c². At local field
   cosine μ use ⟨1.5(1−μ²)N⟩ for π and ⟨0.75(1+μ²)N⟩ for each σ.
   Solve the 16 signed-state balance equations once with these fixed
   pumps and Wigner strengths. Allow the rotational sums to respond.
   Render the resulting grouped populations without feeding the new
   radiation back into the rates.
2. **Coupled.** Recompute the ordered polarized transfer and local pumps
   at every population iteration. Both iterative solvers use relative
   tolerance 1e−10. Render with the same population camera as above.

The first calculation is an in-code control inspired by the
[PORTAL anisotropic intensity approximation](https://arxiv.org/abs/2003.04331).
We did not run PORTAL or reproduce its full formalism. The difference
includes both the change in intensity from aligned material and the
direct effect of linear polarization on pumping. It does not isolate
a particular term of the radiation tensor.

The retraced angular means agreed with scalar occupations to <1e−14
relative. Replacing the directional field by its mean recovered the
statistical sublevels to 1e−9 relative. The independent signed-state
nonlinear reference in `rotor_co` also checked the coupled static slab
to 2e−9 relative. The moving crop has no independent full polarized
solution here. The earlier 5.34e−13 population check applies to a
different **static** grid.

## Moving crop

Use the same oblique chord, right-handed basis, velocities and 99 nodes
as the [geometry example](rotor.md#small-mhd-illustration). The field
varies by cell in **both** runs. The earlier −27.1 versus −189 ppm
comparison changed the field geometry and used total I at order 32.

There is no dust in these cases. Subtract the unpolarized 2.73 K
background in the crop and use each solution's own ΔI for its Q/ΔI
and U/ΔI. In each line retain only nodes with |ΔI| above 5% of that
line's peak absolute contrast in both runs. This leaves 23, 24 and 23
of the 33 nodes respectively. At order 48 the line-centre results are

| Line | One pass (Q,U)/ΔI, ppm | Coupled (Q,U)/ΔI, ppm | Coupled minus one pass, ppm |
|---|---:|---:|---:|
| 1→0 | −29.996, +2.741 | −32.298, +3.223 | −2.303, +0.482 |
| 2→1 | −24.137, −4.019 | −29.140, −2.965 | −5.003, +1.054 |
| 3→2 | −25.527, −2.215 | −27.919, −1.785 | −2.391, +0.430 |

Absolute 2→1 line-centre intensities in W m⁻² Hz⁻¹ sr⁻¹ are

| Solution | ΔI | Q | U |
|---|---:|---:|---:|
| One pass | 3.852966e−17 | −9.29986e−22 | −1.54849e−22 |
| Coupled | 3.852954e−17 | −1.12274e−21 | −1.14245e−22 |

The largest absolute change of any grouped population fraction was
4.091e−6. The largest relative change was 3.92e−5. For angular order n
use n Gauss polar nodes and 2n azimuths. Differences below are paired
at each order before refinement. The last two columns are maximum
absolute refinement changes over all lines, retained nodes and linear
components, on common masks.

| n | Centre 2→1 Q shift, ppm | U shift, ppm | Paired change, ppm | Individual change, ppm |
|---:|---:|---:|---:|---:|
| 16 | −4.865 | +1.037 | — | — |
| 24 | −5.021 | +1.067 | 0.288 | 8.99 |
| 32 | −4.994 | +1.055 | 0.064 | 2.74 |
| 48 | −5.003 | +1.054 | 0.051 | 1.44 |

From 32 to 48 the absolute Q,U difference changed by at most
8.42e−25 SI across all nodes. The population difference changed by
at most 1.32e−8. Common quadrature errors partly cancel. The paired
effect is resolved in this refinement sequence, while individual weak
signals remain sensitive to angles. These changes are diagnostics,
not error bounds or measurements of detectability.

## Controlled slab

A dark, static plane-parallel cell has H₂ density 2100 cm⁻³ and
CO column 10¹⁹ m⁻² along B = +z. The scalar normal line-centre optical
depths are 0.116, 0.632 and 0.436. Use a 60° viewing angle to B, sky
x parallel or antiparallel to its projection, and σ = 200 m/s.
Symmetry permits quadrature on μ in [0,1]. At order 32 the 2→1
central Q increases from 7.106e−19 to 7.782e−19 SI, U is zero,
and Q/I increases from 1.0440% to 1.1423%. The shift is +983.01 ppm.
Maximum absolute and relative grouped population changes are 1.796e−4
and 0.00285. Refining 8→16→32 changes the paired fractional response
by at most 0.571 then 0.109 ppm across retained nodes.

## Acceptance boundary

The CPU calculation tests a four-level, passive, unresolved, rapid
precession model. It assumes uniform redistribution over signed
collision targets, a prescribed intra-level mixing rate and local
equilibrium. The small crop is rescaled and spatially unconverged.

For GPU acceptance, record the device, driver and JAX versions, verify
that JAX actually selects CUDA with x64 enabled and rerun the same
script and the rotor, varying-field and population-camera tests. Keep
the independent NumPy/SciPy controls on CPU. Require unchanged masks,
passivity, convergence and derivative checks. Compare per-channel
Stokes and populations to a CPU run on the same revision before
accepting the paired shifts. A proposed tolerance for the 2→1
line-centre shifts is 0.01 ppm absolute, below the maximum paired angular
refinement change in each case. No GPU result is asserted here.
