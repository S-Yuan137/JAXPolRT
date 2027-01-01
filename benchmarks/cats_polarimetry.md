# A local magnetic perturbation in two CATS tracers

How does the *same* change to a cloud appear in a continuum map and
a spectral cube? Run the [driver](cats_polarimetry.py) from the checkout
with Python 3.12, the console script on PATH and no source-tree PYTHONPATH.

```sh
python -m pip install .
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 python -m benchmarks.cats_polarimetry
```

The driver verifies the [bundled 16³ CATS Cho-ENO crop and its provenance](../examples/data/README.md#cats-cho-eno-crop),
converts code units using [the example SI scales](../examples/cats_data.py)
and reads the resulting NPZ. It also renders the first view with the installed
`jaxpolrt forward` in a temporary directory and compares both NPZ cubes
against Python. No external data are needed.

## What changes

Use [the reference TOML](../examples/cats_forward.toml) with 18 K dust at
352.697 GHz, alignment 0.8, opacities 0.01 and 0.0015 m²/kg, and a 10 K
normal triplet at the OH 1667.359 MHz frequency with prescribed integrated
opacity 8 × 10⁴ Hz m²/kg, Gaussian sigma 95 m/s and signed coefficient
9.81 × 10⁹ Hz/T. Both windows see a 2.725 K bath. These are illustrative
scales for a dimensionless MHD simulation. The windows share material
fields but have independent transfer. There is no dust opacity in the OH
window, population solve, polarized excitation feedback or telescope response.

In zero-based xyz slices `[7:10, 6:9, 7:10]`, add
`p × (0.4, −0.3, 0.7) × 1.443935 nT` to the original world field. Hold
density, velocity and geometry fixed. Each 11 × 11 view samples central
pencil rays one cell width apart. This tests directional response without
making a pixel-area convergence claim. With prescribed sources, rays
missing the patch cannot respond. Dust has no circular source or conversion
here. The tiny dust I derivative comes from dichroic transfer of linear
polarization back into I.

## CPU observations

For each Stokes component divide the largest absolute JVP minus centred
difference residual over the cube by the largest absolute JVP. The table
gives the worst component at h = 0.001 on JAX 0.12.1, FP64. The driver
also checks h = 0.002. Each difference uses two new primal renders. This
tests differentiation of the same solver, independently of its AD path.

| Receding LOS | Rays through patch / 121 | Dust IQU | OH IQUV | Peak absolute OH V derivative (W m⁻² Hz⁻¹ sr⁻¹ per p) |
|---|---:|---:|---:|---:|
| (1, 2, 3) | 14 | 1.80e-6 | 3.11e-8 | 3.69e-24 |
| (−3, 1, 2) | 14 | 4.05e-6 | 2.99e-8 | 2.57e-25 |
| (2, −3, 1) | 15 | 4.94e-6 | 3.22e-8 | 5.38e-24 |

The second sightline nearly cancels the longitudinal perturbation
(dot product −0.1 before normalization, versus 1.9 and 2.4).
Linear dust polarization still responds. For the last view, differencing
total dust I gave a relative residual of 1.01e-4. Differencing directly
propagated contrast removes the fixed background before subtraction while
retaining the total-radiance JVP.

Reversing B leaves IQU unchanged and reverses V. Rolling the first
camera by 31° multiplies Q+iU by exp(−2i × 31°) on its central pencil.
Other pixels move to different chords. A separate sign control replaces
the magnetic field by a uniform 1 nT away from the observer, retaining
the CATS density and velocity. At each frequency, V must equal half the
difference of zero-field intensities with bulk velocity shifts +Δv and
−Δv, where Δv = c C_Z B / ν₀. This checks the two circular modes through
finite optical depth without relying on a weak-field spectral derivative.
