# OH far-infrared pumping and HCN overlap

Run the [shared spectrum setup](shared_spectrum.md#reproduce-on-cpu)
to install dependencies and obtain both OH files. From the repository root:

```sh
OPENBLAS_NUM_THREADS=1 python -m benchmarks.oh_fir /tmp/oh.dat /tmp/split.dat
curl -fsSL https://home.strw.leidenuniv.nl/~moldata/datafiles/hcn@hfs.dat -o /tmp/hcn.dat
python -m benchmarks.hcn_overlap /tmp/hcn.dat
```

The scripts check SHA-256 hashes before use. The [OH scene](../benchmarks/oh_fir.py)
is also a Python example. With JAX x64 enabled, `gas, solve = model(path, cells=4, order=6)`
prepares centre paths and all 95 radiative transitions. Call
`r = solve(1e16, 0.06, 0., 0.)` with OH column in m⁻², incident greybody
dilution, mixed dust optical depth at 160 μm and total velocity shear in m/s.
Check `r.converged` before using `observe(gas, None, r.fractions, 1e16, 0.06, 0.)`.
The array axes are line, increasing frequency channel and Stokes component.
The observer looks along the outgoing +z photon direction. Scalar spectra
cover all four lines. Pass the two pinned POLARIS main-line patterns to
obtain IQUV for IDs 2 and 3. Only this camera includes Zeeman splitting.

For arbitrary observing frequencies use the [population camera](population_camera.md).
In the original slab benchmark, pass the same `sigma` in m/s to `model`
and `observe` when changing the default width of 1000 m/s.

## Illumination and signed contrasts

The plane-parallel cloud has length 10¹⁵ m, T = 20 K, para-H₂ density
10⁹ m⁻³ (OPR zero), Gaussian sigma 1 km/s and a 2.73 K background.
Interpolate LAMDA partner 2 linearly between 15 and 50 K. Each angular
order counts Gauss–Legendre cosines per hemisphere. The transverse size
ensures every sampled ray crosses the slab faces. Each +z camera bin
averages five 100 m/s samples, with continuum-only emission subtracted.
Values are Rayleigh–Jeans temperatures. Positive means emission.

At OH column 10¹⁶ m⁻², four layers, order six and 300 m/s excitation
spacing, the two experiments give these signed centre channels in mK.

| Input | 1612 | 1665 | 1667 | 1720 |
| --- | ---: | ---: | ---: | ---: |
| Incident greybody | 0.11914 | 0.62234 | 1.12185 | 0.13001 |
| Mixed dust | 0.13491 | 0.67398 | 1.07211 | 0.11904 |

The incident case adds $0.06(ν/ν_{160})^2 B_ν(15 K)$ on both faces.
The mixed case instead has total absorption depth $0.06(ν/ν_{160})^2$
and local source function $B_ν(15 K)$. The two fields differ even at fixed
nominal dilution. At (1,2,4) nT the peak absolute 1667 MHz Stokes V
changes from 4.753 to 4.542 μK. The zero-field check recovers scalar I.

The first eight levels include the 119 μm groups. Increasing to 12, 16
and 24 adds the 79, 53 and 35 μm routes. The incident 1667 MHz centre
changes from 1.133 to 1.122 mK between 8 and 24 levels. The benchmark
compares **all** receiver channels while independently varying layer
count (2,4,8), angle order (3,6,12,24,48), frequency spacing
(600,300,150 m/s), and level count (8,12,16,20,24). These checks apply
only to this low-column scene. The six-angle values above are illustrative.
For mixed dust, refining order 6 to 48 changes a channel by up to
1.64 μK. The 24 to 48 difference stays below 0.05 μK. At order 6,
refining four to eight layers gives a 0.072 μK maximum change and
halving the 300 m/s spacing changes the spectra by less than 10⁻¹³ K.

## Cold high-column failure test

[Ebisawa et al. 2019, Eq. 3 and Figs. 11–15](https://arxiv.org/pdf/1901.10157)
motivates the 20 × 0.003 greybody and the short-wave cutoffs. Their
fiducial scaled DustEM spectrum has different short-wave power.
Here only external greybody photons below the cutoff are removed.
All lines, cascades and CMB photons remain. Two identical halves and
six positive cosines allow an independent dense full-chord SciPy solve
by reflection symmetry. It solves log inflow/outflow balance and
normalization to residual below 10⁻⁹ using bounded log fractions.
The JAX solver tests undamped changes at 10⁻¹⁰ and final balance
at 5×10⁻¹⁰. Both identify the following inverted LAMDA transition IDs.

| OH column (m⁻²) | 60 μm | 50 μm | 30 μm |
| --- | --- | --- | --- |
| 10¹⁶ | 78,79,88,89 | none | none |
| 3×10¹⁹ | 44,79,88,89 | 36,78 | 36 |

The valid 50→30 μm change at low column is only +0.14, +0.70,
+1.25 and +0.14 nK in quartet order. The passive calculation rejects
every high-column case, including when only an excited transition
inverts. No 1720 MHz absorption or maser prediction follows. Against
the CMB alone, an isolated positive-opacity 1720.530 MHz slab has
zero contrast at $x_u g_l/(x_l g_u)=\exp[-hν/(k\,2.73\,K)]\simeq0.97021$.
Inversion starts above unity. The high-column diagnostic is separate
from the spatial refinement study.

## HCN

The [HCN script](../benchmarks/hcn_overlap.py) follows the
[pythonradex overlap example](https://pythonradex.readthedocs.io/en/latest/examples/overlapping_lines.html).
It uses 25 levels, 45 transitions, 25 K, H₂ density 10⁵ cm⁻³,
column 5×10¹⁴ cm⁻², FWHM 2.5 km/s, a homogeneous static slab and
zero dust/background. JAXPolRT uses 48 positive cosines and reflection
symmetry. With overlap on, Tex for catalog IDs 5 and 7 is 9.36606 and
9.78314 K versus 9.36599 and 9.78317 K in pythonradex 3.0.3.
The largest relative difference over all 45 Tex values is 5.57×10⁻⁴.
With overlap off, pythonradex uses line-centre escape and obtains
5.98548 and 11.85994 K. Independent JAXPolRT windows still integrate
the profiles and yield 4.98105 and 8.78267 K with iteration relaxation
0.5. Only the overlap-on comparison tests agreement of like closures.
