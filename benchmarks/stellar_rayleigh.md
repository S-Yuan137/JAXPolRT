# Where a conservative stellar source stops closing the Rayleigh budget

Run the [FP64 CPU experiment](stellar_rayleigh.py) from a checkout with SciPy and JAX 0.12.1.

```sh
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 python -m benchmarks.stellar_rayleigh
```

The [aligned screen](aligned_deposition.md) motivated a scalar-extinction test.
One tempting shortcut is to use the [scalar volume flux](stellar_heating.md)
and assign each voxel a single direction from the star to its centre.
Holding the trace of every direct coherency fixed and doing just that
changes peak-normalized I,Q,U by 0.077, **5.18**, 0.048 in the thick 4³
case. This shortcut conserves the first-interaction power exactly.
It loses the angular distribution across the source voxel.

## Experiment

The unit metre cube has eight constant density octants inherited from the
stellar heating benchmark, scaled to 0.667–1.4 kg/m³. The star emits 1 W/Hz.
The thick case uses position (0.385,0.375,0.375) m near a 4³ cell centre
and absorption/scattering opacities 2 and 6 m²/kg. The weak case uses
(0.96,0.32,0.54) m and opacities 0.0625 and 0.1875 m²/kg. Both grids
represent the same material interfaces and physical positions.
The star is fixed during differentiation. Each move rebuilds the rays.
The benchmark rejects exterior or face positions, invalid launch counts
and incomplete positive-length coverage. Log parameters enforce positive
physical values. Invalid input can give NaNs under JIT.

For each direction d, deposit the integrated attenuated path length times
L (Id − ddᵀ)/(8π N V) in each crossed voxel of volume V. This is the
unpolarized transverse coherency averaged over solid angle. Multiplying
its trace by 4π V and either interaction rate gives absorbed or scattered
power. Sum the outgoing beam transmissions separately. No normalization
uses a computed power total.

Pass this tensor D once as direct_moments to solve_rayleigh_cartesian.
With zero thermal emission and vacuum boundaries the returned M includes
D. The camera integrates 1.5 s P M P with P the outgoing transverse
projector and s the scattering rate per metre. Rendering D alone isolates
the first scattering. Subtracting that image isolates higher orders.
Neither image includes the unresolved star. The 32-direction diffuse
quadrature integrates ddᵀ to 4π Id/3, so the Rayleigh phase projects
exactly the scattered power. The +z camera uses one ray per pixel, +Q
along x. V and its derivatives vanish by the real symmetric model.

## Power per unit luminosity

| Grid and case | Direct absorption | First scattering | Direct escape | Diffuse absorption | Diffuse escape | Total excess |
|---|---:|---:|---:|---:|---:|---:|
| 4³ thick | .239588 | .718764 | .041648 | .504132 | .228905 | +.014274 |
| 8³ thick | .239588 | .718764 | .041648 | .520307 | .190991 | −.007466 |
| 4³ weak | .027240 | .081720 | .891040 | .002761 | .079490 | +.000531 |
| 8³ weak | .027240 | .081720 | .891040 | .002582 | .079246 | +.000108 |

The first three columns sum to one within 2e−12 before rounding.
First scattering is an internal transfer. Total excess equals diffuse
absorption plus diffuse escape minus first scattering. The absorption
estimate uses 4π times the cell-centre trace of M−D times absorption
rate and voxel volume. Escape integrates the converged piecewise constant
emissivity times transmission to the boundary over launch positions
and the same diffuse angles. Increasing tensor Gauss order from four
to six per coordinate changes escape by less than 0.000042 L.

For that fixed emissivity, integrated extinction of diffuse light equals
total diffuse emission minus escape. The excess above therefore measures
centre-sampled diffuse extinction minus its volume integral, up to escape
quadrature error. This discrepancy changes sign under spatial refinement.
A small linear residual alone cannot certify global conservation.

## Accuracy and cost

Independent sorted plane intersections, transmission differences, sparse
source iteration with full 3×3 matrices and a layer recurrence agree with
the production diffuse solve and camera to 1.82e−10 of each I,Q,U peak
on matching rays. Fresh centred differences at ±1e−4 in log luminosity
and each log opacity agree with JVPs to 5.48e−9 of the corresponding
derivative peaks. Random image cotangents give adjoint discrepancies below
5.56e−11 relative to the sum of absolute products.

Rotating the spiral by 0.47 radians and quadrupling 8192 and 32768 launches
changes images by at most 0.025% of the corresponding 72-angle peak across
these cases. At those refined launch counts, moving from 32 to 72 diffuse
angles changes thick U by 29.7% and 12.2% respectively. Even 72 to 128
changes U by 4.58% and 5.98%. These are refinement differences. They do
not establish a converged continuum image. Higher scattering orders account
for a peak change of 60% of total I in the thick 8³ image.

| Grid | Geometry ms / MiB | Lower + compile s | First ms | Warm median ms | XLA temporary MiB |
|---|---|---|---|---|---|
| 4³ | 23 / 1.66 | 1.61 / 1.64 / 2.27 | 7.8 / 20.6 / 21.4 | 3.3 / 7.1 / 10.6 | 6.6 / 12.7 / 15.8 |
| 8³ | 94 / 13.13 | 1.42 / 1.64 / 2.43 | 166 / 161 / 182 | 113 / 161 / 153 | 53.9 / 106.5 / 129.3 |

Triplets give forward / JVP / VJP for the thick case with four synchronized
warm calls. Geometry storage counts stellar arrays and diffuse chords.
The forward includes diagnostics and both images. Derivatives target the
total image. Process peak RSS reached 669 MiB through the second VJP timing.

This remains a benchmark. A production option needs evidence of diffuse
volume balance and angular convergence at its intended resolution.
No aligned grains, thermal balance, CLI mode or source-position derivative
is implied.

[Follow-up with volume chords and a reciprocity check](rayleigh_chords.md)
