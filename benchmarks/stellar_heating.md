# Stellar absorption before dust equilibrium

The [documented workflow](../docs/forward.md#direct-stellar-heating-in-an-absorbing-cloud)
can converge to a large overestimate of heating near an embedded star.
The point flux itself is evaluated at the requested centre. The error
arises when that value represents the whole cell. This [CPU experiment](stellar_heating.py)
compares two inputs to the same public `solve_dust_equilibrium` and
`render_forward` calls. Production defaults are unchanged.

## Reproduce

From the checkout with JAX, NumPy and SciPy installed, use

```sh
export JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1
for star in near centre edge external; do
  python -m benchmarks.stellar_heating --star "$star" --check
done
python -m benchmarks.stellar_heating --grid 8 --check
for n in 4 8; do
  for k in 1024 16384; do
    python -m benchmarks.stellar_heating --grid "$n" --rays "$k"
  done
done
```

The box side is 2 × 10¹⁴ m. Replicate eight nonuniform density and
magnetic-field parents exactly. Use 0.6, 1.5, 3 THz with widths 0.5,
1, 1.2 THz, absorption opacities 5, 15, 35 m²/kg and stellar spectral
luminosities (0.3, 1, 0.4) × 10¹⁴ W/Hz. The bath is dark. The thermal
solve uses six equal axial directions. Render native 1.5 THz thermal
IQUV along +z (observer setting −z) with polarized opacity 20% of
scalar opacity. V vanishes in this model. Polarization does not feed
back on thermal balance. The image excludes the direct star.

## Direct absorption

Launch 4096 equal-power spiral directions by default. A segment of
length d and depth t contributes to the volume average of 4πJν by

```
(Lν / N) exp(−upstream depth) d [(1 − exp(−t)) / t] / V_cell
```

The bracket tends to one in vacuum. The radial Jacobian cancels
inverse-square dilution. Multiply by opacity and bandwidth to obtain
W/kg. Count misses as escaping rays. Check absorption plus escape per
band within 2 × 10⁻¹². Missing positive-length coverage raises an error
(e.g. 8³ external with 64 rays). Complete coverage alone gives no
accuracy guarantee. Direct light enters the heat term once.

| 4³ source in box units | Centre removal / Lν at 1.5 THz | Volume removal / Lν | Peak T, volume (K) |
|---|---:|---:|---:|
| (.385,.375,.375) | 7.67268 | .358815 | 22.899 |
| (.375,.375,.375) | rejected | .356863 | 22.905 |
| (.500000001,.41,.61) | .37722 | .426765 | 20.616 |
| (−.24,.88,.36) | .07561 | .078269 | 12.984 |

For the near case the three centre fractions are 2.5883, 7.6727,
17.5653. Peak temperature is 101.65 K despite a local relative residual
of 1.08 × 10⁻¹¹. Volume fractions are .140995, .358815, .627947.
The blocked Rayleigh direct mean gives the same centre removal when
given the same total extinction. This diagnostic measures loss from
the direct beam. Scattering loss is **not** deposited heat. No diffuse
Rayleigh solution or scattering thermal equilibrium is inferred here.

## Numerical checks and remaining error

The independent calculation sorts grid plane crossings, deposits
differences in transmitted power, sweeps six axes from the boundary to
each target half cell and solves the energy balance with SciPy in log
temperature. Matrix exponentials then propagate every IQU pixel. Each
finite difference repeats this calculation from a fixed initial guess.
The angular nodes and material are shared. The checks cover every
temperature, native pixel and absorption fraction, with separate
temperature and camera adjoint projections.

Perturb the low-x, low-y column density, opacity with fractional
coefficients (.2,.6,1) and common luminosity. The 4³ near case gives
maximum absolute JVP differences at steps .0002 and .0001 of
4.23 × 10⁻⁸ and 1.05 × 10⁻⁸ K, and 7.37 × 10⁻¹⁰ and 1.89 × 10⁻¹⁰
in image units of 10⁻¹⁵ W m⁻² Hz⁻¹ sr⁻¹. At 8³ the smaller step
gives 1.10 × 10⁻⁸ K and 1.85 × 10⁻¹⁰ image units. The peak absolute
I response to luminosity still changes from .30274 to .32948 across
grids with different native pixels. Mean I changes from .076295 to
.075899. At fixed 8³, 1024 to 16384 stellar rays change peak T from
23.915 to 23.889 K.

Integrating scalar thermal escape over the six outward face directions
gives 1.001553 and 1.000397 times deposited heat on 4³ and 8³ near
grids. The centre-based diffuse equation leaves a finite flux mismatch
even with conserved stellar deposition and local residual below
2 × 10⁻¹¹. This hybrid discretization and the storage of all stellar
segments limit the experiment. There is no continuum accuracy claim.

On CPU JAX 0.12.1 the 8³ near run at 4096 rays took 1.02 / .97 s
cold and 8.94 / 11.56 ms warm for centre / volume. These are single
synchronized calls including thermal solve and camera, excluding static
geometry, the separate Rayleigh diagnostic and independent checks.
