# Conservative direct illumination of aligned grains

The [two-star screen](aligned_shadow.md) at 04f37c6 removes 1.6000 times
the embedded star's luminosity at 4³ when sampled at cell centres. This
[experiment](aligned_deposition.py) replaces only the second star's direct
volume moment. The primary, observer's direct stellar image, diffuse sweep
and prescribed material stay fixed. The budget covers the secondary's
first interaction only. Scattered power becomes available to the diffuse
field. It is not thermal deposition.

## Discrete balance

Launch N unpolarized unit-I beams on an equal-area golden-angle spiral.
Each carries spectral power L/N including directions missing the box.
For each intersected segment of length d, propagate Stokes with exp(−Kd)
and integrate it with d φ₁(−Kd), where φ₁(z) = (exp(z)−1)/z continued
at zero. Rotate the integrated polarization into world coherency and
sum in each cell with the beam powers to obtain C in W m Hz⁻¹.
The radial volume Jacobian cancels inverse-square dilution. No sampling
at the source, opacity division or power rescaling is needed.

The source moment is C/(4π V_cell). Contracting C with the absorption
and Jones scattering loss tensors separately gives powers in W Hz⁻¹.
These contractions commute with segment summation because the tensors
are constant within each cell. Check the I loss on each segment, moment
positivity and total absorption + scattering + outgoing power including
misses. Geometry is fixed for differentiation.

## Reproduction

Run from the checkout with JAX FP64 and SciPy with Lebedev support.

```sh
export JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1
python -m benchmarks.aligned_deposition --control --adjoint
python -m benchmarks.aligned_deposition --external --coupled
for k in 4096 32768; do
  python -m benchmarks.aligned_deposition --grid 16 --external --rays "$k" --save-loss "$k.npy"
done
python -c 'import numpy as n; a,b=map(n.load,["4096.npy","32768.npy"]); print(abs(a-b).sum()/b.sum())'
```

Omit --external for the embedded star. Vary --grid over 4,8,16,24,32.
The reference rows are diffuse, first order from cell moments, first
order integrated on the camera ray, diffuse with that replacement, and
direct. The replacement retains all subsequent orders. Use --order 5
for 14 diffuse directions instead of 26. Large runs use the independent
lattice iteration after JAX deposition. Reserve --coupled for small grids.

## Observations

At 32768 launch directions the embedded fractions were 0.355492 absorbed,
0.372162 scattered and 0.272346 escaping. Removed power agrees with the
independent order-131 escape calculation to the printed precision.
The external fractions were 0.069050, 0.055215 and 0.875736 respectively.
Maximum absolute segment defect was below 2e−15 for grids 4–16.
The isotropic control compares with mean exp(−distance) at unit extinction
and albedo 0.4 for a cell centre, 1 nm from an internal face and 1 nm
inside the cube boundary, using the same 256 directions.

Relative L1 differences in cell removal at 4096 versus 32768 rays grew
from 0.018% to 0.144% to 0.734% internally and 0.146% to 0.917% to
5.309% externally on 4³, 8³ and 16³. At 16³ the external 4096-ray
launch missed 84 cells despite closing the global budget.

| Embedded grid | Diffuse I | Camera-integrated first order substituted, I Q U V |
|---|---:|---|
| 4³ | .074477 | .090377 .019083 .038263 .029310 |
| 8³ | .098529 | .102041 .022532 .044664 .034586 |
| 16³ | .105631 | .105358 .023696 .045500 .036342 |
| 24³ | .104528 | .104208 .023312 .045076 .035521 |
| 32³ | .103975 | .103882 .023088 .045042 .035378 |

These use 32768 stellar rays and 26 diffuse directions with the original
sky convention and SI spectral radiance. With the same integrated first
order, changing the volume source shifts 4³ I from .126481 to .090377
through higher orders alone. The 32³ integrated U changes to .050728
with 14 diffuse directions. Neither spatial nor angular convergence is
established. At 8³ externally the integrated I is .024557.

At 4³ with 1024 stellar rays the public aligned Cartesian solver and
ray renderer were checked against independently sorted plane crossings,
six-point Gauss Jones integration and the lattice solve. The coupled
comparison uses eight camera nodes per segment on both sides, while
the table uses four panels of twelve. Coupled rows are diffuse,
corrected diffuse, direct and the absolute secondary power budget
(absorption, scattering, escape, emitted). For rotation, Jones scale,
secondary luminosity scale and screen density scale, maximum absolute
diffuse JVP discrepancies across both camera choices versus fresh
centred differences at 1e−4 and 5e−5 were 4.16e−10 and 1.07e−10
internally, 1.15e−10 and 3.04e−11 externally. The embedded adjoint
tests a joint projection including direct light and the budget.

CPU JAX 0.12.1, two cores for the small embedded coupled check, took
31.24 s to lower and compile, .790 s first and .679–.851 s for four
synchronized warm directional runs. Embedded 16³ deposition alone took
3.68 s warm at 32768 rays versus .374 s at 4096. The 32³ cold deposition
including preparation took 9.31 s with process high-water RSS 476 MiB
after the 24³ study on Linux. This includes earlier allocations.
Path storage grows with ray count times grid width. Missing cells,
source-dependent coverage and unresolved camera singularities make
this unsuitable as a general production option yet.
