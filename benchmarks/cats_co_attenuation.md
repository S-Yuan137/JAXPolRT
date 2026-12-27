# Upstream attenuation on grouped CO chords

For the [M23 crop](cats_co_oblique.md#reproduce), a change to the small-depth evaluation reduced the warm coupled solve plus abundance JVP from 63.94 to 58.90 seconds (7.9%, mean of two runs each). This is one CPU comparison against 3f4b316, with no change to quadrature, path order, statistical equilibrium or the differentiation method.

## Choice of calculation

I counted exact (cell index, FP64 length) pairs separately per direction after translating grouped order-two templates with `chord_ray_block_from_template`. Exclude target half chords, padding and zero lengths. At 8³ and 48 directions, 2,033,505 of 3,344,802 active segments were distinct. At 16³ and 16 directions the counts were 9,964,486 of 18,246,990. Storing two FP64 transfer coefficients for the busiest single direction at 16³ would take 940,815 × 65 × 2 × 8 bytes per line, before lookup tables and derivatives. There is no segment cache.

For depth x and beam T = exp(−x), the mean transmission is (1−T)/x. At x below 1/4, use the identity

    (1−T)/x = (1+T)/(x coth(x/2)).

The denominator is analytic and even at zero with limit 2. The expansion in x² halves the polynomial degree and gives the vacuum mean slope −1/2 directly. Both branches share the exponential and the final division. The thick beam retains its exponential derivative. In a decimal reference screen, moving the old switch to 1/32 raised maximum absolute FP32 mean slope error from 7.2e-7 or less in forward mode to 2.3e-5 (rounded up). Direct differentiation of −expm1(−x)/x lost order-one slope accuracy at tiny positive depths despite a correct value. The regression checks both derivative modes, including neighbours of the switch.

## Measurements

JAX 0.12.1, FP64, one pinned CPU on a shared host, six levels, 65 excitation samples, ray cap 64. All rows use 8³ grouped order two. Fixed populations use 10 K LTE. Warm seconds are synchronized medians, alternating implementations.

| Calculation | Directions | Repeats each | Original | Even denominator |
| --- | ---: | ---: | ---: | ---: |
| Fixed forward | 16 | 6 | 2.012 | 1.916 |
| Fixed forward and abundance JVP | 16 | 6 | 4.172 | 3.741 |
| Fixed forward with full covariance | 4 | 10 | 0.529 | 0.486 |
| Fixed forward and velocity plus covariance JVP | 4 | 10 | 1.057 | 0.927 |
| Fixed value and reverse derivative of mean incident contribution | 4 | 4 | 3.935 | 3.469 |

For full covariance use the supplied CATS moments and p = sin(0.16 i) with zero-based flattened cell/component index i. Perturb velocity by 35 s p m/s and transform covariance as D Σ D with D = diag(1 + s p/2), differentiated at zero. The fixed forward and tangent arrays differed by less than 5e-16 of their respective peaks. Reverse compiler temporary estimates changed from 3,861,584 to 3,695,184 bytes.

The 8³ four-direction coupled benchmark used the standard diagonal variance and all three integrated camera views. Lowering plus compilation took 16.02/14.80 s and first calls 70.13/60.46 s. The warm calls in order were new 59.54, old 64.33, old 63.55, new 58.26 s. Compiler temporary estimates rose from 4,709,536 to 4,742,816 bytes. These estimates exclude allocator overhead. All calls converged in 66 updates with balance 3.82e-11 and profile coverage rounding to unity. Integrated maps, populations and both abundance tangents agreed within 3.4e-15 of each array peak.

A separate 4³ four-direction grouped coupled check applied the velocity perturbation and diagonal variance scaling (1 + s p) individually. Fresh centered solves at steps 0.002 and 0.001 gave maximum relative L2 discrepancies over the six integrated maps of 1.61e-7 → 4.03e-8 for velocity and 3.64e-7 → 9.09e-8 for variance. Reverse and forward derivatives of mean −z CO(1–0) agreed within 1e-9 relative. These are discrete checks. No angular or spatial convergence inference follows from the speed comparison. GPU performance is untested.

## Reproduce the standard cases

Run in separate checkouts with the pinned catalog, using the same CPU affinity and separate output directories.

```sh
python -m pytest -q tests/test_nonlocal_attenuation.py  # updated checkout
python -m benchmarks.cats_co_oblique_sweep --size 8 --angles 16 --order 2 --grouped --repeats 6
python -m benchmarks.cats_co_oblique_sweep --size 8 --angles 16 --order 2 --grouped --repeats 6 --jvp
python -m benchmarks.cats_co_oblique --model cats --size 8 --angles 4 --order 2 --compact --grouped --repeats 2
```
