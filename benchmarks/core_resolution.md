# Fixed-volume CoreFinder resolution checks

Use [the pinned scene and dependencies](core_escape.md). Run each case
in a fresh CPU process. Arguments after the scene are cells per side,
midpoints per pixel side, Gauss order per channel and local excitation
flag (0 LTE, 1 scalar escape). The audit needs all twelve saved outputs.

```sh
set -e
export PYTHONPATH=. JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 JAX_ENABLE_X64=1
python benchmarks/core_joint_camera.py OH_DIR core_snap042id001.pickle scene --prepare-only
for x in 1 0; do
  for n in 32 64 16; do
    JAX_ENABLE_X64=$x python benchmarks/core_resolution.py scene "$n" 1 8 0
  done
done
for s in 2 3; do python benchmarks/core_resolution.py scene 32 "$s" 8 0; done
for q in 4 16; do python benchmarks/core_resolution.py scene 32 1 "$q" 0; done
for n in 32 16; do python benchmarks/core_resolution.py scene "$n" 1 8 1; done
python benchmarks/core_resolution.py scene audit
```

The same 0.16 pc cube fills part of a fixed 0.21 pc field. Use 8² pixels
(5.25 original cells across), view A, the same sky axes, 45×32 arcsec
beam, receiver edges and 18 K gas as the local study. Pixel pitch is
about 39 arcsec, deliberately coarse relative to the minor beam axis.
Both OH windows and independent dust retain native images. Beam acts
on contrast before spectral integration. A common scalar perturbation
x scales density, temperature, B and OH abundance by exp(cx), with
c = 0.3, −0.2, 0.7 and 0.4 respectively, and adds −35x m/s receding
velocity. Collider mix stays fixed. For single-ray GL8 cases the driver
checks a random full-image adjoint against the JVP and, in FP64, fresh
centered FD. Across resolutions compare the JVP arrays directly since
the adjoint probe normalization depends on the image.

**Subdivision control.** Replicate each LTE cell eight times, halve
the spacing and copy all perturbations. For a homogeneous affine
generator, multiplying consecutive segment propagators recovers the
original path response. This also holds after differentiation. Across
all native, beam, receiver and tangent products the maximum change
relative to the corresponding component peak was below 4e−15 FP64
and 1.6e−6 FP32. Eight pixel centres missed the box. Independent
grid-plane intersections check the ordered IDs and lengths for every
ray (ignore segments below 1e−11 parent widths in this geometry check
only). Direct SciPy convolution and explicit Gauss sums check images
and tangents for the parent LTE and local cameras and 3×3 LTE subrays.

**Coarsening.** Average density and B by volume and velocity by mass
over 2³ blocks. This preserves total mass and momentum. It discards
subcell velocity dispersion and magnetic cancellation structure.
Keep micro width at 70 m/s, refit no abundance, and solve the eight
levels afresh at fixed 0.005 pc escape length on both grids. All cells
must converge. Neither grid is a continuum reference.

Receiver differences below are maximum absolute errors divided by
the comparison image's peak absolute value separately per Stokes
component, taking the worse OH window. Last column uses the tangent's
own peak. Units are percent.

| comparison | I | Q | U | V | JVP I/Q/U/V |
|---|---:|---:|---:|---:|---|
| 16 vs 32 LTE | 6.15 | 10.84 | 16.92 | 39.80 | 9.23/16.54/24.33/48.03 |
| 16 vs 32 local | 6.46 | 13.18 | 16.82 | 40.08 | 8.30/18.67/24.19/47.12 |
| 1 vs 9 rays LTE | 13.54 | 72.01 | 69.10 | 48.75 | 15.00/81.00/58.17/57.74 |
| 4 vs 9 rays LTE | 2.98 | 10.14 | 13.12 | 7.21 | 3.08/12.54/19.21/12.07 |

Local native contrast changes reached 41.3% in V. Dust Q/U changed by
up to 15.8% across native and beam products. At fixed parent LTE pixel
centres, GL4 versus GL16 differed by up to 0.024% in receiver images
and 0.033% in tangents. GL8 versus GL16 stayed below 7e−9 in fractional
units for both. The 3×3 midpoint rule and GL16 are finite comparisons.

For this field, refine spatial sampling before spending more on
frequency nodes. For example, a 5% target on U derivatives fails even
the 4 versus 9 ray comparison. Check pixel pitch independently of
subrays when resolving the beam, then repeat spectral refinement for
the actual narrowest line and its velocity shifts. This study does
not establish angular convergence, a universal Gauss order, or a
64³ non-LTE result.
